# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compare the two head exchanges across RoCE hosts at decode sizes and report their replay time.

Each rank combines 96 heads of 512 values for one, eight and thirty-two rows through head packs and
through weighted sums, each in its own captured graph. Both results match the log-sum-exp merge of
the contents every rank derives from a shared seed, and each other to the last place of nearly every
value. The time of one replay is printed for each exchange and row count (run pytest with -s to see
it).

Run on every assigned host with FLARE_RUN_ROCE_TESTS=1, FLARE_TEST_RANK set to that host's rank,
FLARE_TEST_WORLD set to the rank count (2, 4, 8 or 16; default 2), and the same
FLARE_TEST_RENDEZVOUS=tcp://ADDRESS:PORT.
"""

from datetime import timedelta
import os
from pathlib import Path
import socket
import time
from urllib.parse import urlsplit

import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.head_exchange import (
    PreparedLseReduceScatter, pack_width, remote_exchange, shares, weigh,
)
from ignition.preparation.aot import ForwardCache
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_ranks import _use_interface
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_ROCE_TESTS") != "1",
                               reason="requires assigned RoCE hosts")

HEADS, DIM = 96, 512
# FLARE_TEST_HEAD_ROWS selects other row counts, to locate where an exchange changes its cost.
ROWS = tuple(int(rows) for rows in os.environ.get("FLARE_TEST_HEAD_ROWS", "1,8,32").split(","))
REPLAYS = 40


def rank_contents(rank, rows, iteration):
    """What `rank` attends for one replay: every rank derives every rank's contents from this seed."""
    generator = torch.Generator().manual_seed(100000 * rows + 1000 * iteration + rank)
    lse = torch.randn((rows, HEADS), generator=generator) * 4
    lse[torch.rand((rows, HEADS), generator=generator) < 0.1] = -torch.inf
    return torch.randn((rows, HEADS, DIM), generator=generator).bfloat16(), lse


class Combine:
    """One head exchange with its operands and result in explicit storage."""

    def __init__(self, rows, world, device):
        self.partial = torch.zeros((rows, HEADS, DIM), dtype=torch.bfloat16, device=device)
        self.lse = torch.zeros((rows, HEADS), dtype=torch.float32, device=device)
        self.attended = torch.zeros((rows, HEADS // world, DIM), dtype=torch.bfloat16, device=device)
        self.exchange = None

    def __call__(self):
        self.attended.copy_(self.exchange(self.partial, self.lse))


@torch.no_grad()
def test_weighted_sums_match_head_packs_and_report_replay_time(tmp_path):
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
                            timeout=timedelta(minutes=10))
    runtime = None
    graphs = []
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        assert coordinator.spans_hosts and HEADS % world == 0
        width = pack_width(world, HEADS, DIM)
        # The pipelined capacity holds every rank's weighted partials at the largest row count.
        runtime = create_roce_runtime(dist.group.WORLD, device, max_tokens=max(ROWS),
            pipe_tokens=max(ROWS) * HEADS, hidden_size=DIM, gather_bytes=max(2 << 20, max(ROWS) * width * 2),
            varlen_bytes=0)
        arena = ScratchArena(device)
        own = torch.tensor([rank], dtype=torch.int64, device=device)
        forwards = {}
        with RecordedPreparationSession(device=device, checkpoint="head-exchange",
                workload_schema="head-exchanges-v1", numerical_policy="bf16-rounding",
                coordinator=coordinator, compile_workers=1) as session:
            session.register_scratch(arena)
            for rows in ROWS:
                packs, sums = Combine(rows, world, device), Combine(rows, world, device)
                packs.exchange = PreparedLseReduceScatter(packs.partial, packs.lse, packs.attended,
                    runtime=runtime, session=session, coordinator=coordinator, name=f"packs{rows}", rank=own,
                    staging=(torch.zeros((rows, width), dtype=torch.bfloat16, device=device),
                             torch.zeros((rows, width * world), dtype=torch.bfloat16, device=device))).functional(
                    session=session)
                exchange = remote_exchange(runtime, own, rows, HEADS, DIM,
                    lambda name, shape, dtype: torch.zeros(shape, dtype=dtype, device=device))
                assert "sums" in exchange
                sums.exchange = PreparedLseReduceScatter(sums.partial, sums.lse, sums.attended, runtime=runtime,
                    session=session, coordinator=coordinator, name=f"sums{rows}", **exchange).functional(
                    session=session)
                forwards[f"packs{rows}"], forwards[f"sums{rows}"] = packs, sums
            session.tune(show_progress=False)
            arena.release_preparation()
            roots = [str(tmp_path) if rank == 0 else None]
            dist.broadcast_object_list(roots, src=0)
            cache = ForwardCache(namespace={"test": "head-exchange"}, device=device,
                                 root=Path(roots[0]), compile_workers=1)
            signatures = {name: GraphSignature("decode", forward.partial.shape[0], 1)
                          for name, forward in forwards.items()}
            bound = cache.prepare_many(forwards, signatures, coordinator=coordinator, materialize=lambda: None)
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            for name in forwards:
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                    bound[name]()
                graphs.append((name, graph, bound[name]))

            report, exactness = [], {}
            for rows in ROWS:
                results = {}
                for kind in ("packs", "sums"):
                    forward = forwards[f"{kind}{rows}"]
                    graph = next(graph for name, graph, _ in graphs if name == f"{kind}{rows}")
                    for iteration in range(3):
                        contents = [rank_contents(peer, rows, iteration) for peer in range(world)]
                        forward.partial.copy_(contents[rank][0])
                        forward.lse.copy_(contents[rank][1])
                        torch.cuda.synchronize(device)
                        dist.barrier()
                        graph.replay()
                        torch.cuda.synchronize(device)
                        runtime.check_health()
                        lses = torch.stack([lse for _, lse in contents])
                        partials = torch.stack([partial.float() for partial, _ in contents])
                        weights = torch.softmax(lses, dim=0).nan_to_num(0.0)
                        local = HEADS // world
                        expected = (weights[..., None] * partials).sum(0)[:, rank * local:(rank + 1) * local]
                        torch.testing.assert_close(forward.attended.float().cpu(), expected, rtol=2e-2, atol=2e-2)
                        results[kind, iteration] = forward.attended.float().cpu()
                        if kind == "sums":
                            # How the transport accumulates: every rank's weighted partials, rounded to
                            # BF16 as sent, summed in FP32 with one rounding, or rounded after each rank.
                            every = lses.permute(1, 0, 2).contiguous()
                            terms = torch.stack([weigh(partial, shares(lse, every)).float().view(HEADS, rows, DIM)
                                                 for partial, lse in contents])[:, rank * local:(rank + 1) * local]
                            once = terms.sum(0).bfloat16().float().transpose(0, 1)
                            stepwise = torch.zeros_like(terms[0])
                            for term in terms:
                                stepwise = (stepwise + term).bfloat16().float()
                            got = results[kind, iteration]
                            exactness[rows, iteration] = (float((got == once).float().mean()),
                                                          float((got == stepwise.transpose(0, 1)).float().mean()),
                                                          float((got == expected.bfloat16().float()).float().mean()))
                    dist.barrier()
                    started = time.perf_counter()
                    for _ in range(REPLAYS):
                        graph.replay()
                    torch.cuda.synchronize(device)
                    report.append((kind, rows, (time.perf_counter() - started) / REPLAYS * 1e3))
                for iteration in range(3):
                    scale = torch.stack([rank_contents(peer, rows, iteration)[0].float().abs()
                                         for peer in range(world)]).amax(0)[:, rank * local:(rank + 1) * local]
                    difference = (results["sums", iteration] - results["packs", iteration]).abs() / scale
                    assert float(difference.max()) < 2 ** -7
                    assert float((results["sums", iteration] == results["packs", iteration]).float().mean()) > 0.99
            for (rows, iteration), (once, stepwise, merged) in exactness.items():
                print(f"HEAD SUMS rank {rank} rows {rows} replay {iteration}: bit-equal to one FP32 rounding"
                      f" {once:.4f}, to rounding after each rank {stepwise:.4f}, to the exact merge {merged:.4f}", flush=True)
            for kind, rows, milliseconds in report:
                print(f"HEAD EXCHANGE rank {rank} world {world}: {kind:5} {rows:3} rows"
                      f" {milliseconds:8.3f} ms per replay", flush=True)
    finally:
        for _, graph, _ in graphs:
            graph.reset()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()
