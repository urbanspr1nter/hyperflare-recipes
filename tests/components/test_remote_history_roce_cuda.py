# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Replay the exchanges of a sparse-attention layer across RoCE hosts from one compiled forward.

One captured graph gathers record and index history in gated chunks, E4M3 query heads, padded head
packs, weighted head sums and routed-expert column pairs through one RoCEnante runtime, as Kimi K3.1
prepares them across hosts.
Replays change the visible history, including an empty one, and every rank checks every byte it
receives against the contents every rank derives from a shared seed.

Run on every assigned host with FLARE_RUN_ROCE_TESTS=1, FLARE_TEST_RANK set to that host's rank,
FLARE_TEST_WORLD set to the rank count (2, 4, 8 or 16; default 2), and the same
FLARE_TEST_RENDEZVOUS=tcp://ADDRESS:PORT. The rank count must divide 64, the records of one index page.
"""

from datetime import timedelta
import os
from pathlib import Path
import socket
from urllib.parse import urlsplit

import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.collectives import PreparedAllGather
from hyperflare_recipes.components.column_pair_gather import PreparedColumnPairGather
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter, pack_width, remote_exchange
from hyperflare_recipes.components.planar_index_history import PAGE_BYTES
from hyperflare_recipes.components.remote_history import PreparedRemoteHistory, PreparedRemoteIndexHistory
from ignition.preparation.aot import ForwardCache
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_ranks import _use_interface
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_ROCE_TESTS") != "1",
                               reason="requires assigned RoCE hosts")

# A request of 32 model pages a rank: its record history takes several gated chunks at every rank count.
RECORD, PAGE, PAGES, COLUMNS = 576, 128, 37, 32
ROWS, DIM, QUERY = 6, 512, 576
DOWN, ROUTER = 24, 4
FP8 = torch.float8_e4m3fn


def rank_contents(rank, iteration, world):
    """What `rank` holds for one replay: every rank derives every rank's contents from this seed."""
    generator = torch.Generator().manual_seed(1000 * iteration + rank)

    def integers(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)

    heads = world
    return dict(
        records=integers(PAGES, PAGE, RECORD), index=integers(2 * PAGES, PAGE_BYTES),
        queries=integers(ROWS, QUERY), partial=torch.randn((ROWS, heads, DIM), generator=generator).bfloat16(),
        lse=torch.randn((ROWS, heads), generator=generator) * 4,
        down=torch.randn((ROWS, DOWN), generator=generator).bfloat16(),
        router=torch.randn((ROWS, ROUTER), generator=generator))


class ExchangeForward:
    """Issue the exchanges in one rank-serial order and keep every result in explicit storage."""

    def __init__(self, operations, rank, world, device):
        self.history, self.index_history, self.heads, self.combine, self.sums, self.pair = operations
        capacity = COLUMNS * PAGE
        self.table = torch.zeros(COLUMNS, dtype=torch.int32, device=device)
        self.end = torch.zeros(1, dtype=torch.int64, device=device)
        self.queries = torch.zeros((ROWS, QUERY), dtype=FP8, device=device)
        self.partial = torch.zeros((ROWS, world, DIM), dtype=torch.bfloat16, device=device)
        self.lse = torch.zeros((ROWS, world), dtype=torch.float32, device=device)
        self.down = torch.zeros((ROWS, DOWN), dtype=torch.bfloat16, device=device)
        self.router = torch.zeros((ROWS, ROUTER), dtype=torch.float32, device=device)
        self.records = torch.zeros((capacity * world, RECORD), dtype=FP8, device=device)
        self.index = torch.zeros((capacity * world // 64, PAGE_BYTES), dtype=torch.uint8, device=device)
        self.gathered = torch.zeros((ROWS, QUERY * world), dtype=FP8, device=device)
        self.attended = torch.zeros((ROWS, 1, DIM), dtype=torch.bfloat16, device=device)
        self.summed = torch.zeros((ROWS, 1, DIM), dtype=torch.bfloat16, device=device)
        self.latent = torch.zeros((ROWS, DOWN * world), dtype=torch.bfloat16, device=device)
        self.logits = torch.zeros((ROWS, ROUTER * world), dtype=torch.float32, device=device)

    def __call__(self):
        self.index.copy_(self.index_history(self.table, self.end))
        self.records.copy_(self.history(self.table, self.end))
        self.gathered.copy_(self.heads(self.queries))
        self.attended.copy_(self.combine(self.partial, self.lse))
        self.summed.copy_(self.sums(self.partial, self.lse))
        latent, logits = self.pair(self.down, self.router)
        self.latent.copy_(latent)
        self.logits.copy_(logits)


@torch.no_grad()
def test_shared_compiled_exchanges_deliver_every_ranks_bytes(tmp_path):
    rank = int(os.environ["FLARE_TEST_RANK"])
    world = int(os.environ.get("FLARE_TEST_WORLD", "2"))
    rendezvous = os.environ["FLARE_TEST_RENDEZVOUS"]
    address = urlsplit(rendezvous)
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
        route.connect((address.hostname, address.port))
        _use_interface(route.getsockname()[0])
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(minutes=5))
    runtime = None
    graphs = []
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        assert coordinator.spans_hosts
        capacity = COLUMNS * PAGE
        width = pack_width(world, world, DIM)
        # One head per rank: its pack of the other ranks' shards needs padding to whole transport packs.
        assert width * 2 % 16 == 0 and width != (world - 1) * (DIM + 2)
        # The pipelined capacity holds every rank's weighted FP32 partials of one head each.
        runtime = create_roce_runtime(dist.group.WORLD, device, max_tokens=ROWS, pipe_tokens=2 * ROWS * world,
            hidden_size=DIM, gather_bytes=max(2 << 20, ROWS * width * 2))
        arena = ScratchArena(device)
        own = torch.tensor([rank], dtype=torch.int64, device=device)
        records_cache = torch.zeros((PAGES, PAGE, RECORD), dtype=FP8, device=device)
        index_cache = torch.zeros((2 * PAGES, PAGE_BYTES), dtype=torch.uint8, device=device)
        with RecordedPreparationSession(device=device, checkpoint="remote-history",
                workload_schema="sparse-layer-exchanges-v1", numerical_policy="exact-bytes",
                coordinator=coordinator, compile_workers=1) as session:
            session.register_scratch(arena)
            forward = ExchangeForward((None,) * 6, rank, world, device)
            history = PreparedRemoteHistory(records_cache, forward.table, forward.end, own,
                torch.zeros((capacity, RECORD), dtype=torch.uint8, device=device), forward.records,
                runtime=runtime, session=session, coordinator=coordinator, name="records").functional()
            index_history = PreparedRemoteIndexHistory(index_cache, forward.table, forward.end, own,
                torch.zeros((capacity // 64, PAGE_BYTES), dtype=torch.uint8, device=device),
                forward.index.view(capacity // 64, world * PAGE_BYTES), forward.index,
                runtime=runtime, session=session, coordinator=coordinator, name="index").functional()
            heads = PreparedAllGather(forward.queries, forward.gathered, runtime=runtime, session=session,
                coordinator=coordinator, name="heads").functional(session=session)
            combine = PreparedLseReduceScatter(forward.partial, forward.lse, forward.attended, runtime=runtime,
                session=session, coordinator=coordinator, name="combine", rank=own, staging=(
                    torch.zeros((ROWS, width), dtype=torch.bfloat16, device=device),
                    torch.zeros((ROWS, width * world), dtype=torch.bfloat16, device=device))).functional(
                session=session)
            exchange = remote_exchange(runtime, own, ROWS, world, DIM,
                lambda name, shape, dtype: torch.zeros(shape, dtype=dtype, device=device))
            assert "sums" in exchange
            sums = PreparedLseReduceScatter(forward.partial, forward.lse, forward.summed, runtime=runtime,
                session=session, coordinator=coordinator, name="sums", **exchange).functional(session=session)
            pair = PreparedColumnPairGather(forward.down, forward.router, forward.latent, forward.logits,
                runtime=runtime, session=session, coordinator=coordinator, name="pair",
                buffers={}).functional(session=session)
            forward.history, forward.index_history, forward.heads = history, index_history, heads
            forward.combine, forward.sums, forward.pair = combine, sums, pair
            # The record history takes several chunks at every rank count, the index history at eight or more.
            record_step = history.gather.bounds[0][1]
            assert history.gather.launches and len(history.gather.bounds) > 1
            assert index_history.gather.launches == (len(index_history.gather.bounds) > 1)
            session.tune(show_progress=False)
            arena.release_preparation()
            roots = [str(tmp_path) if rank == 0 else None]
            dist.broadcast_object_list(roots, src=0)
            cache = ForwardCache(namespace={"test": "remote-history"}, device=device,
                                 root=Path(roots[0]), compile_workers=1)
            signatures = {"exchanges": GraphSignature("prefill", 1, 1)}
            bound = cache.prepare_many({"exchanges": forward}, signatures,
                coordinator=coordinator, materialize=lambda: None)["exchanges"]
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            dist.barrier()
            graph = torch.cuda.CUDAGraph()
            with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                bound()
            graphs.append((graph, bound, forward))

            context = capacity * world
            ends = (context, 0, 1, world + 1, record_step * world, record_step * world + 3,
                    2 * record_step * world - 1, 5 * PAGE * world + 77, context, 3)
            for iteration, end in enumerate(ends):
                generator = torch.Generator().manual_seed(iteration)
                table = torch.randperm(PAGES, generator=generator)[:COLUMNS].to(torch.int32)
                contents = [rank_contents(peer, iteration, world) for peer in range(world)]
                mine = contents[rank]
                records_cache.copy_(mine["records"].view(FP8))
                index_cache.copy_(mine["index"])
                forward.table.copy_(table)
                forward.end.fill_(end)
                forward.queries.copy_(mine["queries"].view(FP8))
                forward.partial.copy_(mine["partial"])
                forward.lse.copy_(mine["lse"])
                forward.down.copy_(mine["down"])
                forward.router.copy_(mine["router"])
                torch.cuda.synchronize(device)
                dist.barrier()
                before = torch.cuda.memory_stats(device)
                graph.replay()
                torch.cuda.synchronize(device)
                after = torch.cuda.memory_stats(device)
                runtime.check_health()
                for counter in ("allocation.all.allocated", "allocation.all.freed",
                                "segment.all.allocated", "segment.all.freed"):
                    assert before[counter] == after[counter]

                positions = torch.arange(end)
                local, owner = positions // world, positions % world
                slots = table[local // PAGE].long() * PAGE + local % PAGE
                expected = torch.stack([c["records"].view(-1, RECORD) for c in contents])[owner, slots]
                received = forward.records.view(torch.uint8).cpu()[:end]
                assert torch.equal(received, expected), f"records at end {end}"

                source = torch.stack([c["index"] for c in contents])[
                    owner, 2 * table[local // 128].long() + local % 128 // 64]
                merged = forward.index.cpu()[positions // 64]

                def record(pages, offsets, begin, width_, count):
                    planes = pages[:, begin:begin + 64 * width_].view(count, 64, width_)
                    return planes.gather(1, offsets[:, None, None].expand(count, 1, width_))[:, 0]

                for begin, size in ((0, 128), (64 * 128, 4)):
                    assert torch.equal(record(merged, positions % 64, begin, size, end),
                                       record(source, local % 64, begin, size, end)), f"index at end {end}"

                queries = torch.cat([c["queries"] for c in contents], dim=1)
                assert torch.equal(forward.gathered.view(torch.uint8).cpu(), queries)
                assert torch.equal(forward.latent.cpu(), torch.cat([c["down"] for c in contents], dim=1))
                assert torch.equal(forward.logits.cpu(), torch.cat([c["router"] for c in contents], dim=1))

                lses = torch.stack([c["lse"] for c in contents])
                partials = torch.stack([c["partial"].float() for c in contents])
                weights = torch.softmax(lses, dim=0)
                combined = (weights[..., None] * partials).sum(0)[:, rank:rank + 1]
                torch.testing.assert_close(forward.attended.float().cpu(), combined, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(forward.summed.float().cpu(), combined, rtol=1e-2, atol=1e-2)
                # Weighted sums and pack merges add the same FP32 terms in different orders.
                scale = partials.abs().amax(0)[:, rank:rank + 1]
                difference = (forward.summed.float().cpu() - forward.attended.float().cpu()).abs() / scale
                assert float(difference.max()) < 2 ** -7, f"weighted sums at end {end}"
    finally:
        for graph, _, _ in graphs:
            graph.reset()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()
