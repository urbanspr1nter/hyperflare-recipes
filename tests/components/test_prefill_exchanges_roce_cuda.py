# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Time the exchanges of Kimi K3.1 across RoCE hosts, each in its own captured graph.

A prefill chunk of 4096 rows reduces hidden states (7168 BF16 columns) after attention and after the
routed experts, reduces the experts' latent output (3584 columns), gathers latent-down and router
shards as one packed row, gathers column shards and selected positions, and gathers the visible
history in gated chunks. This file replays each of those exchanges alone, as one operation and as the
chunked components prepare it across hosts, prints the time of one replay (run pytest with -s), and
checks that the chunked form returns the bits of the single operation. It also times the reduction
of one to sixty-four decode rows as one operation, which the runtime runs one-shot or two-shot by
its threshold.

Run on every assigned host with FLARE_RUN_ROCE_TESTS=1, FLARE_TEST_RANK set to that host's rank,
FLARE_TEST_WORLD set to the rank count (2, 4, 8 or 16; default 2), and the same
FLARE_TEST_RENDEZVOUS=tcp://ADDRESS:PORT. FLARE_TEST_ROCE_OPTIONS holds a JSON object of RoCEnante
constructor arguments, such as {"pipe_chunk_bytes": 262144}, to measure their effect, and
FLARE_TEST_ONE_SHOT_BYTES sets the one-shot capacity, from which the chunked components size their parts.
FLARE_TEST_HISTORY_SCALE sets the rows of a history chunk in chunks of least cost, and FLARE_TEST_RAIL
restricts the transport to the one device of that index among those the host offers.
FLARE_TEST_PIPE_THRESHOLD sets the size from which an all-reduce takes the two-shot path; the
reductions of decode rows at the end of the report show what it changes.
"""

from datetime import timedelta
import hashlib
import json
import os
import socket
import time
from urllib.parse import urlsplit

import pytest
import torch
import torch.distributed as dist

from hyperflare_recipes.components.collectives import (
    PreparedAllGather,
    PreparedAllReduce,
    PreparedChunkedAllGather,
    PreparedChunkedAllReduce,
)
from hyperflare_recipes.components.column_pair_gather import PreparedColumnPairGather
from hyperflare_recipes.components.remote_history import CHUNK_SCALE
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.host_ranks import _use_interface
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession


pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_ROCE_TESTS") != "1",
                               reason="requires assigned RoCE hosts")

ROWS, HIDDEN, LATENT, EXPERTS = 4096, 7168, 3584, 896
DECODE_ROWS = 128
DECODE_REDUCTIONS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 64)
# Replays of one measurement of a decode reduction, which takes a fraction of a millisecond.
DECODE_REPLAYS = 200
# One rank's records of a history of HISTORY_ROWS positions per rank, RECORD bytes each.
HISTORY_ROWS, RECORD = 16384, 576
FP8 = torch.float8_e4m3fn
REPLAYS = 8


def runtime_for(group, device, world):
    """RoCEnante with the capacities Kimi K3.1 prepares across hosts, plus any options under test."""
    import flare_heliopause
    from b12x.comm import roce

    devices = flare_heliopause.roce_devices()
    options = dict(max_size=max(DECODE_ROWS * HIDDEN * 2, 2 << 20),
                   max_gather_bytes=max(ROWS * (HIDDEN // world) * 2, ROWS // world * 4096 * 2),
                   pipe_bytes=ROWS * HIDDEN * 2)
    options.update(json.loads(os.environ.get("FLARE_TEST_ROCE_OPTIONS", "{}")))
    if "FLARE_TEST_ONE_SHOT_BYTES" in os.environ:
        options["max_size"] = int(os.environ["FLARE_TEST_ONE_SHOT_BYTES"])
    if "FLARE_TEST_PIPE_THRESHOLD" in os.environ:
        options["pipe_threshold"] = int(os.environ["FLARE_TEST_PIPE_THRESHOLD"])
    if "FLARE_TEST_RAIL" in os.environ:
        devices = devices[int(os.environ["FLARE_TEST_RAIL"]):][:1]
    # Ranks below FLARE_TEST_ONE_DEVICE_RANKS offer only their last device, as hosts whose other device
    # holds no address do; the transport then routes one rail a peer over the narrowest common subnet.
    if int(os.environ["FLARE_TEST_RANK"]) < int(os.environ.get("FLARE_TEST_ONE_DEVICE_RANKS", "0")):
        devices = devices[-1:]
    return roce.AllReduce(exchange_group=group, device=device, hca_names=[name for name, _ in devices],
                          gid_indices=[gid for _, gid in devices], **options)


def contribution(rank, shape, seed):
    generator = torch.Generator().manual_seed(1000 * seed + rank)
    return torch.randn(shape, generator=generator).bfloat16()


class Exchange:
    """One exchange with its operands and results in explicit storage."""

    def __init__(self, run, **tensors):
        self.run = run
        for name, tensor in tensors.items():
            setattr(self, name, tensor)

    def __call__(self):
        self.run(self)


@torch.no_grad()
def test_prefill_exchanges_report_replay_time():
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
                            timeout=timedelta(minutes=20))
    runtime = None
    graphs = {}
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        assert coordinator.spans_hosts and ROWS % world == 0 and HIDDEN % world == 0
        runtime = runtime_for(dist.group.WORLD, device, world)
        arena = ScratchArena(device)

        def zeros(*shape, dtype=torch.bfloat16):
            return torch.zeros(shape, dtype=dtype, device=device)

        hidden, addend, latent = zeros(ROWS, HIDDEN), zeros(ROWS, HIDDEN), zeros(ROWS, LATENT)
        # Exchanges of one shape share their result storage, which keeps the benchmark small enough to
        # run beside a serving rank; each result is compared with its reference when it is measured.
        hidden_total, latent_total = zeros(ROWS, HIDDEN), zeros(ROWS, LATENT)
        forwards = {}
        with RecordedPreparationSession(device=device, checkpoint="prefill-exchanges",
                workload_schema="prefill-exchanges-v1", numerical_policy="reduction-bits",
                coordinator=coordinator, compile_workers=1) as session:
            session.register_scratch(arena)
            common = dict(runtime=runtime, session=session, coordinator=coordinator)

            # Each exchange as one operation, then as the chunked component prepares it across hosts.
            def reduction(label, source, total, **options):
                single = PreparedAllReduce(source, total, name=f"{label}.single", **options, **common).functional(
                    session=session)
                chunked = PreparedChunkedAllReduce(source, total, name=f"{label}.chunked", **options, **common)
                assert chunked.sharded and len(chunked.bounds) > 1
                chunked.functional(session=session)
                return single, chunked, len(chunked.bounds)

            single, chunked, count = reduction("hidden", hidden, hidden_total)
            forwards["hidden reduction, pipelined"] = Exchange(
                lambda e, op=single: op(e.source, e.total), source=hidden, total=hidden_total)
            forwards[f"hidden reduction, {count} sharded parts"] = Exchange(
                lambda e, op=chunked: op(e.source, e.total), source=hidden, total=hidden_total)

            single, chunked, count = reduction("addend", hidden, hidden_total, has_addend=True)
            assert single.fused_addend and chunked.fused_addend
            forwards["hidden reduction with addend, pipelined"] = Exchange(
                lambda e, op=single: op(e.source, e.total, addend=e.addend), source=hidden, addend=addend,
                total=hidden_total)
            forwards[f"hidden reduction with addend, {count} sharded parts"] = Exchange(
                lambda e, op=chunked: op(e.source, e.total, addend=e.addend), source=hidden, addend=addend,
                total=hidden_total)

            single, chunked, count = reduction("latent", latent, latent_total)
            forwards["latent reduction, pipelined"] = Exchange(
                lambda e, op=single: op(e.source, e.total), source=latent, total=latent_total)
            forwards[f"latent reduction, {count} sharded parts"] = Exchange(
                lambda e, op=chunked: op(e.source, e.total), source=latent, total=latent_total)

            def gathering(label, source, joined):
                single = PreparedAllGather(source, joined, name=f"{label}.single", **common).functional(session=session)
                chunked = PreparedChunkedAllGather(source, joined, name=f"{label}.chunked", **common)
                assert chunked.launches
                return single, chunked.functional(session=session), len(chunked.bounds)

            columns, joined = zeros(ROWS, HIDDEN // world), zeros(ROWS, HIDDEN)
            single, chunked, count = gathering("columns", columns, joined)
            forwards["column gather of hidden shards"] = Exchange(
                lambda e, op=single: op(e.columns, e.joined), columns=columns, joined=joined)
            forwards[f"column gather of hidden shards, {count} parts"] = Exchange(
                lambda e, op=chunked: op(e.columns, e.joined), columns=columns, joined=joined)

            # Query-sharded selection gathers each rank's 2048 selected positions of its share of the rows.
            selected, positions = zeros(ROWS // world, 4096), zeros(ROWS // world, 4096 * world)
            single, chunked, count = gathering("selected", selected, positions)
            forwards["selected positions gather"] = Exchange(
                lambda e, op=single: op(e.columns, e.joined), columns=selected, joined=positions)
            forwards[f"selected positions gather, {count} parts"] = Exchange(
                lambda e, op=chunked: op(e.columns, e.joined), columns=selected, joined=positions)

            down, router = zeros(ROWS, LATENT // world), zeros(ROWS, EXPERTS // world, dtype=torch.float32)
            gathered, logits = zeros(ROWS, LATENT), zeros(ROWS, EXPERTS, dtype=torch.float32)
            pair = PreparedColumnPairGather(down, router, gathered, logits, name="pair", buffers={}, **common)
            pair_parts = len(pair.parts[0].bounds)
            assert len(pair.parts) == 1 and pair_parts > 1
            pair.functional(session=session)

            def paired(e, op=pair):
                first, second = op(e.down, e.router)
                e.gathered.copy_(first)
                e.logits.copy_(second)

            forwards[f"latent-down and router pair gather, {pair_parts} parts"] = Exchange(
                paired, down=down, router=router, gathered=gathered, logits=logits)

            # Decode rows reduce as one operation: one-shot below the two-shot threshold, where every rank
            # sends its rows to every peer, and two-shot from it.
            for rows in DECODE_REDUCTIONS:
                source, total = zeros(rows, HIDDEN), zeros(rows, HIDDEN)
                op = PreparedAllReduce(source, total, name=f"decode{rows}", **common).functional(session=session)
                path = "two-shot" if runtime._uses_pipe(source.numel() * 2) else "one-shot"
                forwards[f"decode reduction of {rows} hidden rows, {path}"] = Exchange(
                    lambda e, op=op: op(e.source, e.result), source=source, result=total)

            # Each rank's packed records gather as columns in chunks; a gate per chunk skips the chunks
            # past the visible history.
            packed, records = zeros(HISTORY_ROWS, RECORD, dtype=FP8), zeros(HISTORY_ROWS, RECORD * world, dtype=FP8)
            history = PreparedChunkedAllGather(packed, records, name="history", has_gate=True,
                scale=int(os.environ.get("FLARE_TEST_HISTORY_SCALE", CHUNK_SCALE)), **common)
            assert history.launches
            chunks = len(history.bounds)
            gates = torch.zeros(chunks, dtype=torch.int32, device=device)
            history.functional(session=session)
            forwards["history gather"] = Exchange(
                lambda e, op=history: op(e.packed, e.records, gates=e.gates), packed=packed, records=records,
                gates=gates)

            session.tune(show_progress=False)
            arena.release_preparation()
            # The exchanges are captured as they run: no forward is compiled, so the benchmark needs no
            # compiler worker and fits beside a serving rank.
            # A first run outside capture loads every kernel the exchange launches.
            for forward in forwards.values():
                dist.barrier()
                forward()
                torch.cuda.synchronize(device)
            runtime.check_health()
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
            for name, forward in forwards.items():
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with runtime.capture(stream=stream), session.capture(), torch.cuda.graph(graph, stream=stream):
                    forward()
                graphs[name] = graph

            hidden.copy_(contribution(rank, (ROWS, HIDDEN), 1))
            for name, forward in forwards.items():
                if name.startswith("decode reduction"):
                    forward.source.copy_(contribution(rank, tuple(forward.source.shape), 9))
            addend.copy_(contribution(rank, (ROWS, HIDDEN), 2))
            latent.copy_(contribution(rank, (ROWS, LATENT), 3))
            down.copy_(contribution(rank, (ROWS, LATENT // world), 4))
            columns.copy_(contribution(rank, (ROWS, HIDDEN // world), 5))
            selected.copy_(contribution(rank, (ROWS // world, 4096), 6))
            router.copy_(contribution(rank, (ROWS, EXPERTS // world), 7).float())

            def history_bytes(peer):
                generator = torch.Generator().manual_seed(8000 + peer)
                return torch.randint(0, 256, (HISTORY_ROWS, RECORD), dtype=torch.uint8, generator=generator)

            packed.view(torch.uint8).copy_(history_bytes(rank))
            report, references = [], {}

            def measure(name, label=None):
                graph = graphs[name]
                for _ in range(2):
                    dist.barrier()
                    graph.replay()
                    torch.cuda.synchronize(device)
                runtime.check_health()
                # The first exchange of each kind is the reference its variants must reproduce bit for bit.
                kind = name.split(",")[0]
                result = getattr(forwards[name], "total", None)
                if result is None:
                    result = getattr(forwards[name], "joined", None)
                if result is not None:
                    result = result.cpu()
                    if kind in references:
                        assert torch.equal(result, references[kind]), name
                    else:
                        references[kind] = result
                replays = DECODE_REPLAYS if name.startswith("decode") else REPLAYS
                dist.barrier()
                started = time.perf_counter()
                for _ in range(replays):
                    graph.replay()
                torch.cuda.synchronize(device)
                report.append((label or name, (time.perf_counter() - started) / replays * 1e3))

            # Twice, in opposite orders, to expose any effect of what ran before.
            for order in (list(forwards), list(reversed(forwards))):
                for name in order:
                    if name == "history gather":
                        for visible in (0, 1, chunks // 4, chunks):
                            gates.zero_()
                            gates[:visible] = 1
                            records.zero_()
                            megabytes = history.bounds[visible - 1][1] * RECORD / 1e6 if visible else 0
                            measure(name, f"history gather, {visible} of {chunks} chunks visible"
                                          f" ({megabytes:.1f} MB a rank)")
                            # Open chunks hold every rank's rows; closed chunks are not written.
                            rows = history.bounds[visible - 1][1] if visible else 0
                            received = records.view(torch.uint8).cpu()
                            assert torch.equal(received[:rows], torch.cat(
                                [history_bytes(peer)[:rows] for peer in range(world)], dim=1)), name
                            assert not received[rows:].any(), name
                    else:
                        measure(name)

            for name, forward in forwards.items():
                if name.startswith("decode reduction"):
                    shape = tuple(forward.source.shape)
                    partials = torch.stack([contribution(peer, shape, 9).float() for peer in range(world)])
                    summed = partials.sum(0)
                    result = forward.result.cpu()
                    torch.testing.assert_close(result.float(), summed, rtol=2e-2, atol=2e-2)
                    # The sum of the partials in rank order, in FP32, rounded to BF16 once.
                    ordered = torch.zeros(shape, dtype=torch.float32)
                    for partial in partials:
                        ordered += partial
                    exact = float((result == ordered.bfloat16()).float().mean())
                    digest = hashlib.sha256(result.view(torch.int16).numpy().tobytes()).hexdigest()[:12]
                    print(f"DECODE REDUCTION rank {rank} world {world}: {name}: {digest},"
                          f" {100 * exact:.2f}% equal to the rank-ordered FP32 sum rounded once", flush=True)
            expected = torch.stack([contribution(peer, (ROWS, HIDDEN), 1).float() for peer in range(world)]).sum(0)
            torch.testing.assert_close(references["hidden reduction"].float(), expected, rtol=2e-2, atol=2e-2)
            assert torch.equal(gathered.cpu(), torch.cat(
                [contribution(peer, (ROWS, LATENT // world), 4) for peer in range(world)], dim=1))
            assert torch.equal(logits.cpu(), torch.cat(
                [contribution(peer, (ROWS, EXPERTS // world), 7).float() for peer in range(world)], dim=1))
            half = len(report) // 2
            again = dict(report[half:])
            print(f"PREFILL EXCHANGE rank {rank} world {world}: one-shot capacity {runtime.max_size} bytes,"
                  f" pinned region {runtime.region_numel} bytes, {runtime.rail_count} rails on"
                  f" {','.join(runtime.hca_names)}", flush=True)
            for name, milliseconds in report[:half]:
                print(f"PREFILL EXCHANGE rank {rank} world {world}: {milliseconds:9.3f} ms and"
                      f" {again[name]:9.3f} ms  {name}", flush=True)
    finally:
        for graph in graphs.values():
            graph.reset()
        if runtime is not None:
            runtime.close()
        dist.destroy_process_group()
