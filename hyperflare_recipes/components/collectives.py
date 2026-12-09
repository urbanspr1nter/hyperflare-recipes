# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared b12x reductions and gathers embedded in compiled CUDA graphs.

Ranks on one host communicate through b12x PCIe runtimes; ranks on separate
DGX Sparks through RoCEnante (b12x.comm.roce), whose one-shot all-reduce and
all-gather are captured in the same graphs. A component given no runtime serves
one rank: the reduction or gather is the rank's own values, copied into the
output its consumers read.
"""

import inspect
import itertools
from math import prod
import os
import weakref
from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from b12x.preparation import CollectiveRequirement, PreparedCall

from ignition.preparation.tuning import declare, register_finalizer

_OWNERS = weakref.WeakValueDictionary()
_HANDLES = itertools.count()


# Staging bank of one single-host variable-length gather (PreparedVarlenGather), in bytes.
VARLEN_BANK_BYTES = 4 << 20


def create_all_reduce_runtime(
    group,
    device,
    *,
    max_tokens,
    hidden_size,
    ipc=None,
    element_bytes=2,
    algorithm_override=None,
    hierarchical_deferred_consumption=None,
    hierarchical_threads=None,
):
    """Allocate one b12x IPC channel for the largest hidden activation.

    Every rank supplies identical capacities before preparing graph variants.
    The bootstrap retains the runtime until every native rank worker drains.
    """
    from b12x.comm.pcie import AllReduce

    if any(type(value) is not int or value <= 0 for value in (max_tokens, hidden_size)):
        raise ValueError("all-reduce capacities must be positive integers")
    if element_bytes not in (2, 4):
        raise ValueError("all-reduce storage must use two- or four-byte elements")
    nbytes = max_tokens * hidden_size * element_bytes
    if nbytes % 16:
        raise ValueError("all-reduce capacity must occupy complete 16-byte packs")
    return AllReduce.from_exchange_group(
        exchange_group=group,
        device=device,
        single_channel=True,
        max_size=nbytes,
        eager_buffer_bytes=nbytes,
        ipc=ipc,
        algorithm_override=algorithm_override,
        hierarchical_deferred_consumption=hierarchical_deferred_consumption,
        hierarchical_threads=hierarchical_threads,
    )


def create_all_gather_runtime(
    group, device, *, max_rows, columns, ipc=None, threads=None, block_limit=None
):
    """Allocate b12x staging for serial BF16 column gathers in prepared graphs."""
    import torch.distributed as dist
    from b12x.comm.pcie import DcpAllToAll

    world_size = dist.get_world_size(group)
    if (world_size < 2 or type(max_rows) is not int or max_rows <= 0
            or type(columns) is not int or columns <= 0 or columns % (world_size * 64)):
        raise ValueError("column gathers require positive rows and 64-column-aligned rank partitions")
    return DcpAllToAll.from_exchange_group(
        exchange_group=group,
        device=device,
        max_batch_size=max_rows,
        total_heads=columns // 64,
        head_dim=64,
        stream_affine=False,
        ipc=ipc,
        threads=threads,
        block_limit=block_limit,
    )


def create_varlen_gather_runtime(group, device, *, ipc=None):
    """Allocate b12x staging for PreparedVarlenGather on one host: a single row of VARLEN_BANK_BYTES."""
    return create_all_gather_runtime(group, device, max_rows=1, columns=VARLEN_BANK_BYTES // 2, ipc=ipc)


def create_result_broadcast_runtime(group, device, *, layouts, ipc=None):
    """Allocate one local PCIe channel covering every declared result payload.

    Layouts describe captured operation fields, independently of request-slot storage.
    RoCE callers retain their existing variable-payload transport.
    """
    import torch.distributed as dist

    sizes = [packed_broadcast_layout(layout.values())[1] for layout in layouts]
    if not sizes or min(sizes) <= 0:
        raise ValueError("result broadcasts require nonempty payload layouts")
    # Gather warps copy 512-byte segments. Use one segment per rank per row
    # so short results transfer fewer rows while large results keep every
    # copying lane active. All payload sizes share the same channel storage.
    max_rows = (max(sizes) + 511) // 512
    return create_all_gather_runtime(group, device, max_rows=max_rows,
        columns=256 * dist.get_world_size(group), ipc=ipc)


def create_dma_all_reduce_runtime(group, device, *, max_tokens, hidden_size, ipc=None, element_bytes=2):
    """Allocate a b12x copy-engine ring for prefill reductions in caller-owned shared storage."""
    from b12x.comm.pcie import DmaAllReduce

    if any(type(value) is not int or value <= 0 for value in (max_tokens, hidden_size)):
        raise ValueError("all-reduce capacities must be positive integers")
    if element_bytes not in (2, 4):
        raise ValueError("all-reduce storage must use two- or four-byte elements")
    return DmaAllReduce(exchange_group=group, device=device, max_bytes=max_tokens * hidden_size * element_bytes, ipc=ipc)


def packed_broadcast_layout(fields):
    """Return byte offsets and extent for eight-byte-aligned typed fields."""
    offsets, size = [], 0
    for shape, dtype in fields:
        if any(type(dimension) is not int or dimension < 0 for dimension in shape):
            raise ValueError("broadcast field dimensions must be nonnegative integers")
        size = (size + 7) // 8 * 8
        offsets.append(size)
        size += prod(shape) * dtype.itemsize
    return tuple(offsets), size


def _roce(runtime):
    """True for a RoCEnante runtime joining ranks on separate hosts."""
    from b12x.comm import roce

    return isinstance(runtime, roce.AllReduce)


def _roce_reserve_sms(runtime) -> int:
    """SM count to reserve for concurrent RoCE pipelined kernels (gridX=pipe_blocks, default 4)."""
    pipe_blocks = getattr(runtime, "pipe_blocks", None)
    if pipe_blocks is None:
        pipe_blocks = getattr(runtime, "_pipe_blocks", None)
    if pipe_blocks is None:
        return 4
    if isinstance(pipe_blocks, bool) or not isinstance(pipe_blocks, int) or pipe_blocks <= 0:
        raise ValueError(f"RoCE runtime pipe_blocks must be a positive integer, got {pipe_blocks!r}")
    return pipe_blocks


def _collective_reserve_sms(runtime) -> int:
    """Minimum SMs cooperative kernels must leave free alongside a concurrent collective."""
    return _roce_reserve_sms(runtime) if _roce(runtime) else 2


def _accepts_keyword(fn, name: str) -> bool:
    """True when ``fn`` declares an explicit parameter named ``name``."""
    if not callable(fn):
        return False
    try:
        param = inspect.signature(fn).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


# Zero addends that stand in for the residual while RoCE reductions are prepared, by device and shape.
_ZERO_ADDENDS = {}


def _zero_addend(source):
    """The zero addend that prepared reductions of `source`'s shape share.

    Preparation only reads it, and a traced forward passes its own addend. One reduction per layer
    and prefill capacity would otherwise each hold a full activation of zeros.
    """
    key = (source.device, tuple(source.shape), source.dtype)
    value = _ZERO_ADDENDS.get(key)
    if value is None:
        value = _ZERO_ADDENDS[key] = torch.zeros_like(source)
    return value


# Row shards that prepared sharded reductions scatter into and gather from while they are prepared, by
# device and shape. Preparation runs one exchange at a time, and a traced forward allocates its own.
_SHARD_EXAMPLES = {}


def _shard_example(source, rows):
    """Declaration storage for `rows` reduced rows of `source`'s row shape, shared by every reduction."""
    key = (source.device, (rows, *source.shape[1:]), source.dtype)
    value = _SHARD_EXAMPLES.get(key)
    if value is None:
        value = _SHARD_EXAMPLES[key] = torch.zeros(key[1], dtype=source.dtype, device=source.device)
    return value


def _roce_pipelined(runtime, tensor) -> bool:
    """True when a RoCE reduction of `tensor` takes the pipelined two-shot path."""
    uses_pipe = getattr(runtime, "_uses_pipe", None)
    return callable(uses_pipe) and bool(uses_pipe(tensor.numel() * tensor.element_size()))


# More rows than any operand holds: the part size of a gather that nothing bounds.
_UNBOUNDED_ROWS = 1 << 62


def _roce_part_rows(runtime, row_bytes, *, gathered=False):
    """Rows of `row_bytes` that one part of a chunked RoCE exchange carries at its lowest cost.

    Measured on sixteen DGX Sparks, 100 GbE, one rail a peer with each rank's peers spread over its two
    PCIe links: a reduce-scatter with its shard gather, and a column gather, cost least a row when the
    part's rows over all ranks fit half of the one-shot capacity, about a megabyte. A reduction in parts
    of half that size takes a tenth longer with twice the launches; parts half again as large take two
    to three times as long, and one exchange of a whole 4096-row chunk five to fourteen times. A
    reduction's part is a whole number of rows per rank. A runtime that declares no one-shot capacity
    bounds no gather and shards no reduction.
    """
    capacity, world = getattr(runtime, "max_size", 0), runtime.world_size
    rows = capacity // 2 // (row_bytes * world)
    if gathered:
        return max(1, rows) if capacity else _UNBOUNDED_ROWS
    return rows * world


def _roce_supports_addend(runtime, source) -> bool:
    """True when this RoCE runtime fuses ``addend`` in-kernel for ``source``."""
    if not _accepts_keyword(getattr(runtime, "all_reduce", None), "addend"):
        return False
    if getattr(runtime, "supports_all_peer_auxiliary", False):
        return True
    predicate = getattr(runtime, "should_allreduce_addend", None)
    if callable(predicate):
        return bool(predicate(source))
    uses_ring2 = getattr(runtime, "_uses_ring2", None)
    if callable(uses_ring2):
        return bool(uses_ring2(source.dtype, source.numel() * source.element_size()))
    uses_pipe = getattr(runtime, "_uses_pipe", None)
    if callable(uses_pipe) and uses_pipe(source.numel() * source.element_size()):
        launch_twoshot = getattr(runtime, "_launch_twoshot", None)
        if callable(launch_twoshot) and not _accepts_keyword(launch_twoshot, "addend"):
            return False
    return True


def _roce_plan(runtime, coordinator, surface, dtype=torch.bfloat16):
    """One fixed RoCEnante plan; every operation's geometry is validated by the runtime at launch."""
    import torch.distributed as dist
    from b12x.comm import roce

    hosts = coordinator.hosts
    group = getattr(runtime, "group", None)
    if group is not None and dist.is_initialized():
        group_ranks = tuple(dist.get_process_group_ranks(group))
        if len(group_ranks) != len(hosts):
            hosts = tuple(hosts[coordinator.ranks.index(r)] for r in group_ranks)
    query = roce.query_from_runtime(runtime, surface=surface, call={"dtypes": (str(dtype).removeprefix("torch."),)},
                                    topology="roce_rdma", peer_hosts=hosts)
    return roce.plan(query, runtime=runtime)


@torch.library.custom_op("flare::pcie_all_reduce", mutates_args=("output",))
def _all_reduce(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.all_reduce(source, out=output, plan=owner.plan)


@_all_reduce.register_fake
def _fake_all_reduce(source, output, handle):
    pass


@torch.library.custom_op("flare::pcie_all_reduce_addend", mutates_args=("output",))
def _all_reduce_addend(source: torch.Tensor, addend: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.all_reduce(source, out=output, addend=addend, plan=owner.plan)


@_all_reduce_addend.register_fake
def _fake_all_reduce_addend(source, addend, output, handle):
    pass


@torch.library.custom_op("flare::pcie_all_reduce_dep", mutates_args=("output",))
def _all_reduce_dep(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor], handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.all_reduce(source, out=output, plan=owner.plan)


@_all_reduce_dep.register_fake
def _fake_all_reduce_dep(source, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::pcie_all_reduce_addend_dep", mutates_args=("output",))
def _all_reduce_addend_dep(source: torch.Tensor, addend: torch.Tensor, output: torch.Tensor,
                           dependencies: list[torch.Tensor], handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.all_reduce(source, out=output, addend=addend, plan=owner.plan)


@_all_reduce_addend_dep.register_fake
def _fake_all_reduce_addend_dep(source, addend, output, dependencies, handle):
    pass


def _launch_auxiliary(source: torch.Tensor, output: torch.Tensor, handle: int, stream: int, execute) -> None:
    # A compiled forward may reuse the input's storage on its main stream as
    # soon as start returns. Copy into the persistent send buffer before
    # recording the auxiliary wait unless the caller already wrote into it.
    owner = _OWNERS[handle]
    if owner.concurrent_input is not None:
        send = owner.concurrent_input
        if send.data_ptr() != source.data_ptr():
            send.copy_(source)
    else:
        send = source
    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    with torch.cuda.stream(auxiliary):
        execute(owner, send, output)


@torch.library.custom_op("flare::start_all_reduce", mutates_args=("output",))
def _start_all_reduce(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                      handle: int, stream: int) -> None:
    _launch_auxiliary(
        source, output, handle, stream,
        lambda owner, send, out: owner.runtime.all_reduce(send, out=out, plan=owner.plan),
    )


@_start_all_reduce.register_fake
def _fake_start_all_reduce(source, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_all_reduce", mutates_args=("output",))
def _join_all_reduce(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                     dependency: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_all_reduce.register_fake
def _fake_join_all_reduce(source, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingAllReduce:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


class ConcurrentAllReduce:
    """Overlap a prepared PCIe all-reduce with local compute on an auxiliary stream."""

    def __init__(self, reduce, *, workspace, session, parallel_plans, send_buffer=None):
        from ignition.preparation.scratch import ScratchArena

        plans = tuple(parallel_plans)
        if reduce.single:
            raise ValueError("concurrent all-reduce requires a prepared multi-rank channel")
        if not isinstance(workspace, ScratchArena) or not workspace.overlap or not plans:
            raise ValueError("concurrent all-reduce requires an overlap arena and local plans")
        self.reduce = reduce
        self.reduce.concurrent_input = send_buffer
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        required_sms = _collective_reserve_sms(reduce.runtime)
        for plan in plans:
            workspace.register_parallel(reduce.plan, plan, reserve_sms=required_sms)
        register_finalizer(session, self.validate_scratch)

    def validate_scratch(self):
        if self.reduce.plan.memory_requirements().scratch_nbytes:
            raise ValueError("concurrent all-reduce requires a plan without caller scratch")

    def functional(self, *, session):
        self.reduce.functional(session=session)
        return self

    def start(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.reduce.output
        if output is None:
            shape, stride, dtype = self.reduce.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        send = source.clone() if self.reduce.concurrent_input is None else source
        deps = list(dependencies)
        _start_all_reduce(send, output, deps, self.reduce.handle, self.stream_handle)
        return PendingAllReduce(send, output, deps)

    def finish(self, pending, dependency):
        _join_all_reduce(pending.source, pending.output, pending.dependencies, dependency, self.stream_handle)
        return pending.output


class ConcurrentChunkedAllReduce:
    """Overlap a contiguous range of PCIe all-reduce chunks with local compute on an auxiliary stream."""

    def __init__(self, parts, bounds, *, workspace, session, parallel_plans, send_buffer=None):
        if not parts or len(parts) != len(bounds):
            raise ValueError("concurrent chunked all-reduce requires matching non-empty parts and bounds")
        if any(begin >= end for begin, end in bounds) or any(
            bounds[i][1] != bounds[i + 1][0] for i in range(len(bounds) - 1)
        ):
            raise ValueError("concurrent chunked all-reduce requires non-empty contiguous bounds")
        base = bounds[0][0]
        self.bounds = tuple((b - base, e - base) for b, e in bounds)
        self.rows = self.bounds[-1][1]
        if send_buffer is not None and send_buffer.shape[0] < self.rows:
            raise ValueError("send_buffer must cover all rows of the chunked reduction")
        self.parts = tuple(
            ConcurrentAllReduce(
                part,
                workspace=workspace,
                session=session,
                parallel_plans=parallel_plans,
                send_buffer=None if send_buffer is None else send_buffer[lo:hi],
            )
            for part, (lo, hi) in zip(parts, self.bounds, strict=True)
        )
        self.has_send_buffer = send_buffer is not None
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        self.output_layout = None

    def validate_scratch(self):
        for part in self.parts:
            part.validate_scratch()

    def functional(self, *, session):
        for part in self.parts:
            part.functional(session=session)
        shape, stride, dtype = self.parts[0].reduce.output_layout
        self.output_layout = ((self.rows, *shape[1:]), stride, dtype)
        return self

    def start(self, source, output=None, *, dependencies=()):
        if source.shape[0] != self.rows:
            raise ValueError(f"source has {source.shape[0]} rows, expected {self.rows}")
        if output is None:
            if self.output_layout is not None:
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
            else:
                output = torch.empty_like(source)
        send = source if self.has_send_buffer else source.clone()
        deps = list(dependencies)
        prev = None
        for part, (begin, end) in zip(self.parts, self.bounds, strict=True):
            chunk_deps = deps if prev is None else [*deps, prev]
            _start_all_reduce(send[begin:end], output[begin:end], chunk_deps, part.reduce.handle, part.stream_handle)
            prev = output[begin:end]
        join_deps = deps if prev is None else [*deps, prev]
        return PendingAllReduce(send, output, join_deps)

    def finish(self, pending, dependency):
        _join_all_reduce(pending.source, pending.output, pending.dependencies, dependency, self.stream_handle)
        return pending.output


class PreparedAllReduce:
    """One fixed-shape reduction through an established b12x PCIe runtime.

    The bootstrap owns a single-channel runtime, exchange group, and coordinator.
    Every participating rank must declare the same operation name and enter
    preparation together. Graph ownership must retain this component and its
    runtime until every rank has drained native replay.
    """

    def __init__(self, source, output, *, runtime, session, coordinator, name, has_addend=False):
        import torch.distributed as dist
        from b12x.comm import pcie

        self.runtime, self.output = runtime, output
        self.fused_addend = False
        self.concurrent_input = None
        # Traced forwards test this flag, never the runtime: compile workers see a runtime that
        # owns RDMA or IPC resources only as a placeholder.
        self.single = runtime is None
        if runtime is None:
            if source.shape != output.shape or source.dtype != output.dtype:
                raise ValueError("a single-rank reduction copies its source into a matching output")
            self.handle = next(_HANDLES)
            _OWNERS[self.handle] = self
            return
        if _roce(runtime):
            if (source.shape != output.shape or source.dtype != torch.bfloat16 or output.dtype != source.dtype
                    or not source.is_contiguous() or not output.is_contiguous()
                    or not 0 < source.numel() * 2 <= max(runtime.max_size, runtime.pipe_bytes)
                    or source.numel() * 2 % 16):
                raise ValueError("RoCE reductions require contiguous BF16 16-byte packs within the runtime's capacity")
            self.fused_addend = bool(has_addend and _roce_supports_addend(runtime, source))
            self.plan = _roce_plan(runtime, coordinator, "AllReduce.all_reduce")
            group = runtime.group
            zero_addend = _zero_addend(source) if self.fused_addend else None

            def prepare(state):
                if zero_addend is not None and _accepts_keyword(getattr(state, "all_reduce", None), "addend"):
                    return PreparedCall(
                        run=lambda: state.all_reduce(source, out=output, addend=zero_addend),
                        output=output,
                        owners=(runtime, zero_addend),
                    )
                return PreparedCall(run=lambda: state.all_reduce(source, out=output), output=output,
                                    owners=(runtime,))
        elif isinstance(runtime, pcie.DmaAllReduce):
            # Copy-engine ring for prefill-sized activations.
            self.plan = pcie.plan(
                pcie.dma_query_from_metadata(runtime, shape=tuple(source.shape), dtype=source.dtype),
                runtime=runtime,
            )
            group = runtime.group

            def prepare(state):
                return PreparedCall(run=lambda: state.run(source, out=output), output=output,
                                    owners=(runtime,))
        elif runtime.algorithm == "hierarchical":
            self.plan = runtime.plan(source, out=output)
            group = runtime.for_stream().group

            def prepare(state):
                return pcie.owner_prepared_call(state, inp=source, out=output)
        else:
            if (runtime.world_size < 2 or runtime.algorithm != "oneshot"
                    or not runtime.single_channel):
                raise ValueError("prepared PCIe reductions require single-channel b12x direct all-reduce")
            channel = runtime.for_stream()
            plan_options = {}
            if (has_addend and source.dtype == torch.bfloat16
                    and pcie.channel_has_eager_ptrs(channel)):
                plan_options["has_addend"] = True
                self.fused_addend = True
            self.plan = runtime.plan(source, out=output, **plan_options)
            group = runtime.exchange_group
            zero_addend = torch.zeros_like(source) if self.fused_addend else None

            def prepare(state):
                if state.query.surface == "PCIeTwoShotBF16.all_reduce":
                    if zero_addend is not None:
                        call = pcie.twoshot_prepared_call(
                            state, payload=source, out=output, addend=zero_addend
                        )
                        return PreparedCall(
                            run=call.run,
                            output=call.output,
                            capture_safe=call.capture_safe,
                            owners=(*call.owners, runtime, zero_addend),
                        )
                    return pcie.twoshot_prepared_call(state, payload=source, out=output)
                state.bind_input(source)
                return PreparedCall(
                    run=((lambda: state.run_plain(source, output, addend=zero_addend))
                         if zero_addend is not None else (lambda: state.run_plain(source, output))),
                    output=output,
                    owners=(runtime,) if zero_addend is None else (runtime, zero_addend),
                )

        ranks = tuple(dist.get_process_group_ranks(group))
        request = self.plan.request(name=name, prepare_call=prepare,
            collective=CollectiveRequirement(key=name, ranks=ranks))
        declare(session, (request,), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        """Allocate the reduction destination inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None, *, dependencies=(), addend=None):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            if addend is not None:
                torch.add(source, addend, out=output)
            else:
                output.copy_(source)
        elif addend is not None and self.fused_addend:
            if dependencies:
                _all_reduce_addend_dep(source, addend, output, list(dependencies), self.handle)
            else:
                _all_reduce_addend(source, addend, output, self.handle)
        else:
            if addend is not None:
                source = source + addend
            if dependencies:
                _all_reduce_dep(source, output, list(dependencies), self.handle)
            else:
                _all_reduce(source, output, self.handle)
        return output


def _dma(runtime):
    """True for a PCIe Copy-Engine ring runtime joining ranks on one host."""
    from b12x.comm import pcie

    return isinstance(runtime, pcie.DmaAllReduce)


def _island_row_shard(runtime):
    """True for a TP16 PCIe island runtime exposing row-shard surfaces."""
    from b12x.comm import pcie

    return (
        isinstance(runtime, pcie.AllReduce)
        and runtime.supports_island_rs_row_shard
        and hasattr(runtime, "should_reduce_scatter")
        and hasattr(runtime, "should_all_gather")
    )


def _row_shard_capacity_bytes(runtime):
    """Maximum contiguous message payload supported by one row-shard collective call."""
    if _dma(runtime):
        return runtime.max_bytes
    if _island_row_shard(runtime):
        return runtime.island_rs_max_bytes
    return runtime.pipe_bytes


def row_shard_surfaces(runtime):
    """True for a RoCE (ABI >= 11), PCIe DMA, or TP16 PCIe island runtime exposing row-shard surfaces."""
    if _dma(runtime):
        return hasattr(runtime, "should_reduce_scatter") and hasattr(runtime, "should_all_gather")
    if _island_row_shard(runtime):
        return True
    if not _roce(runtime):
        return False
    from b12x.comm.roce import PROXY_ABI_VERSION

    return (PROXY_ABI_VERSION >= 11
            and hasattr(runtime, "should_reduce_scatter") and hasattr(runtime, "should_gather_shards"))


@torch.library.custom_op("flare::roce_reduce_scatter", mutates_args=("output",))
def _reduce_scatter(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.reduce_scatter(source, out=output, plan=owner.plan)


@_reduce_scatter.register_fake
def _fake_reduce_scatter(source, output, handle):
    pass


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collective.
@torch.library.custom_op("flare::roce_reduce_scatter_dep", mutates_args=("output",))
def _reduce_scatter_dep(source: torch.Tensor, output: torch.Tensor,
                        dependencies: list[torch.Tensor], handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.reduce_scatter(source, out=output, plan=owner.plan)


@_reduce_scatter_dep.register_fake
def _fake_reduce_scatter_dep(source, output, dependencies, handle):
    pass


def _dma_reduce_scatter_exec(owner, source, output):
    owner.runtime.reduce_scatter(source, out=output, plan=owner.plan)


@torch.library.custom_op("flare::pcie_reduce_scatter", mutates_args=("output",))
def _pcie_reduce_scatter(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    _dma_reduce_scatter_exec(_OWNERS[handle], source, output)


@_pcie_reduce_scatter.register_fake
def _fake_pcie_reduce_scatter(source, output, handle):
    pass


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collective.
@torch.library.custom_op("flare::pcie_reduce_scatter_dep", mutates_args=("output",))
def _pcie_reduce_scatter_dep(source: torch.Tensor, output: torch.Tensor,
                             dependencies: list[torch.Tensor], handle: int) -> None:
    _dma_reduce_scatter_exec(_OWNERS[handle], source, output)


@_pcie_reduce_scatter_dep.register_fake
def _fake_pcie_reduce_scatter_dep(source, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::start_reduce_scatter", mutates_args=("output",))
def _start_reduce_scatter(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                          handle: int, stream: int) -> None:
    _launch_auxiliary(source, output, handle, stream, _dma_reduce_scatter_exec)


@_start_reduce_scatter.register_fake
def _fake_start_reduce_scatter(source, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_reduce_scatter", mutates_args=("output",))
def _join_reduce_scatter(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                         dependency: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_reduce_scatter.register_fake
def _fake_join_reduce_scatter(source, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingReduceScatter:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


class ConcurrentReduceScatter:
    """Overlap a prepared PCIe DMA or RoCE row-shard reduce-scatter with local compute on an auxiliary stream."""

    def __init__(self, reduce_scatter, *, workspace, session, parallel_plans, send_buffer=None):
        from ignition.preparation.scratch import ScratchArena

        plans = tuple(parallel_plans)
        if reduce_scatter.single or (not reduce_scatter.pcie and not row_shard_surfaces(reduce_scatter.runtime)):
            raise ValueError("concurrent reduce-scatter requires a prepared PCIe DMA or RoCE row-shard channel")
        if not isinstance(workspace, ScratchArena) or not workspace.overlap or not plans:
            raise ValueError("concurrent reduce-scatter requires an overlap arena and local plans")
        self.reduce = reduce_scatter
        self.reduce.concurrent_input = send_buffer
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        required_sms = _collective_reserve_sms(reduce_scatter.runtime)
        for plan in plans:
            workspace.register_parallel(reduce_scatter.plan, plan, reserve_sms=required_sms)
        register_finalizer(session, self.validate_scratch)

    def validate_scratch(self):
        if self.reduce.plan.memory_requirements().scratch_nbytes:
            raise ValueError("concurrent reduce-scatter requires a plan without caller scratch")

    def functional(self, *, session):
        self.reduce.functional(session=session)
        return self

    def start(self, source, output=None, *, dependencies=(), clone=True):
        if output is None:
            output = self.reduce.output
        if output is None:
            shape, stride, dtype = self.reduce.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        send = source.clone() if (clone and self.reduce.concurrent_input is None) else source
        deps = list(dependencies)
        _start_reduce_scatter(send, output, deps, self.reduce.handle, self.stream_handle)
        return PendingReduceScatter(send, output, deps)

    def finish(self, pending, dependency):
        _join_reduce_scatter(pending.source, pending.output, pending.dependencies, dependency, self.stream_handle)
        return pending.output


class PreparedReduceScatter:
    """One fixed-shape reduction into this rank's contiguous row shard through RoCE or PCIe DMA.

    The reduced rows split into `world_size` equal shards and each rank keeps its own. The
    bootstrap owns the runtime, exchange group and coordinator; every participating rank declares
    the same operation name and enters preparation together. RoCE also reduces FP32 rows, and with
    `has_addend` its plan also serves launches that add an addend to the sum inside the reduction
    (`fused_addend`), as the sharded chunks of PreparedChunkedAllReduce do.
    """

    def __init__(self, source, output, *, runtime, session, coordinator, name, concurrent=False, has_addend=False):
        import torch.distributed as dist

        self.runtime, self.output = runtime, output
        self.dma = False
        self.pcie = False
        self.fused_addend = False
        self.concurrent_input = None
        # Traced forwards test this flag, never the runtime: compile workers see a runtime that
        # owns RDMA or IPC resources only as a placeholder.
        self.single = runtime is None
        if runtime is None:
            if source.shape != output.shape or source.dtype != output.dtype:
                raise ValueError("a single-rank reduction copies its source into a matching output")
            self.handle = next(_HANDLES)
            _OWNERS[self.handle] = self
            return
        if not self.fits(runtime, source, output, fp32=True):
            raise ValueError("row reductions require contiguous BF16 16-byte packs, or FP32 across RoCE,"
                             " dividing into this rank's shard within the runtime's capacity")
        self.dma = _dma(runtime)
        island = _island_row_shard(runtime)
        self.pcie = self.dma or island
        if self.dma:
            from b12x.comm import pcie

            self.plan = pcie.plan(
                pcie.dma_query_from_metadata(runtime, shape=tuple(source.shape), dtype=source.dtype),
                runtime=runtime,
            )
            ranks = tuple(dist.get_process_group_ranks(runtime.group))

            def prepare(state):
                return PreparedCall(run=lambda: state.run_reduce_scatter(source, out=output), output=output,
                                    owners=(runtime,))
        elif island:
            from b12x.comm import pcie

            plan_kwargs = {"transport": "ce_local"} if concurrent else {}
            self.plan = runtime.plan(source, operation="reduce_scatter", out=output, **plan_kwargs)
            ranks = tuple(dist.get_process_group_ranks(runtime.island_rs.group))

            def prepare(state):
                return pcie.owner_prepared_call(state, inp=source, out=output)
        else:
            self.fused_addend = bool(has_addend and _accepts_keyword(getattr(runtime, "reduce_scatter", None), "addend"))
            self.plan = (_roce_plan(runtime, coordinator, "AllReduce.reduce_scatter")
                         if source.dtype is torch.bfloat16
                         else _roce_plan(runtime, coordinator, "AllReduce.reduce_scatter", dtype=source.dtype))
            ranks = tuple(dist.get_process_group_ranks(runtime.group))
            zero_addend = _zero_addend(source) if self.fused_addend else None

            def prepare(state):
                if zero_addend is not None:
                    return PreparedCall(run=lambda: state.reduce_scatter(source, out=output, addend=zero_addend),
                                        output=output, owners=(runtime, source, output, zero_addend))
                return PreparedCall(run=lambda: state.reduce_scatter(source, out=output), output=output,
                                    owners=(runtime, source, output))
        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    @staticmethod
    def fits(runtime, source, output, *, fp32=False):
        """True when this runtime can split `source`'s rows into the shard `output` holds.

        `fp32` also admits FP32 rows, which RoCE reduces.
        """
        if runtime is None or not row_shard_surfaces(runtime) or source.ndim < 1:
            return False
        rows, world = source.shape[0], runtime.world_size
        row_bytes = source.numel() // max(rows, 1) * source.element_size()
        return (rows % world == 0
                and tuple(output.shape) == (rows // world, *source.shape[1:])
                and (source.dtype is torch.bfloat16 or fp32 and source.dtype is torch.float32 and _roce(runtime))
                and output.dtype is source.dtype
                and source.is_contiguous() and output.is_contiguous()
                and row_bytes % 16 == 0
                and 0 < source.numel() * source.element_size() <= _row_shard_capacity_bytes(runtime)
                and runtime.should_reduce_scatter(source))

    def functional(self, *, session):
        """Allocate this rank's shard destination inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            output.copy_(source)
        elif self.pcie:
            if dependencies:
                _pcie_reduce_scatter_dep(source, output, list(dependencies), self.handle)
            else:
                _pcie_reduce_scatter(source, output, self.handle)
        else:
            if dependencies:
                _reduce_scatter_dep(source, output, list(dependencies), self.handle)
            else:
                _reduce_scatter(source, output, self.handle)
        return output


@torch.library.custom_op("flare::roce_gather_shards", mutates_args=("output",))
def _gather_shards(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.gather_shards(source, out=output, plan=owner.plan)


@_gather_shards.register_fake
def _fake_gather_shards(source, output, handle):
    pass


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collective.
@torch.library.custom_op("flare::roce_gather_shards_dep", mutates_args=("output",))
def _gather_shards_dep(source: torch.Tensor, output: torch.Tensor,
                       dependencies: list[torch.Tensor], handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.gather_shards(source, out=output, plan=owner.plan)


@_gather_shards_dep.register_fake
def _fake_gather_shards_dep(source, output, dependencies, handle):
    pass


def _dma_gather_shards_exec(owner, source, output):
    owner.runtime.all_gather(
        source, out=output.view(owner.runtime.world_size, *source.shape), plan=owner.plan
    )


@torch.library.custom_op("flare::pcie_gather_shards", mutates_args=("output",))
def _pcie_gather_shards(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    _dma_gather_shards_exec(_OWNERS[handle], source, output)


@_pcie_gather_shards.register_fake
def _fake_pcie_gather_shards(source, output, handle):
    pass


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collective.
@torch.library.custom_op("flare::pcie_gather_shards_dep", mutates_args=("output",))
def _pcie_gather_shards_dep(source: torch.Tensor, output: torch.Tensor,
                            dependencies: list[torch.Tensor], handle: int) -> None:
    _dma_gather_shards_exec(_OWNERS[handle], source, output)


@_pcie_gather_shards_dep.register_fake
def _fake_pcie_gather_shards_dep(source, output, dependencies, handle):
    pass


def _gather_shards_exec(owner, source, output):
    if owner.pcie:
        _dma_gather_shards_exec(owner, source, output)
    else:
        owner.runtime.gather_shards(source, out=output, plan=owner.plan)


@torch.library.custom_op("flare::start_gather_shards", mutates_args=("output",))
def _start_gather_shards(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                         handle: int, stream: int) -> None:
    _launch_auxiliary(source, output, handle, stream, _gather_shards_exec)


@_start_gather_shards.register_fake
def _fake_start_gather_shards(source, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_gather_shards", mutates_args=("output",))
def _join_gather_shards(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                        dependency: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_gather_shards.register_fake
def _fake_join_gather_shards(source, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingGatherShards:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


class ConcurrentGatherShards:
    """Overlap a prepared PCIe DMA or RoCE row-shard gather with local compute on an auxiliary stream."""

    def __init__(self, gather, *, workspace, session, parallel_plans, send_buffer=None):
        from ignition.preparation.scratch import ScratchArena

        plans = tuple(parallel_plans)
        if gather.single or (not gather.pcie and not row_shard_surfaces(gather.runtime)):
            raise ValueError("concurrent shard gather requires a prepared PCIe DMA or RoCE row-shard channel")
        if not isinstance(workspace, ScratchArena) or not workspace.overlap or not plans:
            raise ValueError("concurrent shard gather requires an overlap arena and local plans")
        self.gather = gather
        self.gather.concurrent_input = send_buffer
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        required_sms = _collective_reserve_sms(gather.runtime)
        for plan in plans:
            workspace.register_parallel(gather.plan, plan, reserve_sms=required_sms)
        register_finalizer(session, self.validate_scratch)

    def validate_scratch(self):
        if self.gather.plan.memory_requirements().scratch_nbytes:
            raise ValueError("concurrent shard gather requires a plan without caller scratch")

    def functional(self, *, session):
        self.gather.functional(session=session)
        return self

    def start(self, source, output=None, *, dependencies=(), clone=True):
        if output is None:
            output = self.gather.output
        if output is None:
            shape, stride, dtype = self.gather.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        send = source.clone() if (clone and self.gather.concurrent_input is None) else source
        deps = list(dependencies)
        _start_gather_shards(send, output, deps, self.gather.handle, self.stream_handle)
        return PendingGatherShards(send, output, deps)

    def finish(self, pending, dependency, *, dependencies=()):
        deps = pending.dependencies if not dependencies else [*pending.dependencies, *dependencies]
        _join_gather_shards(pending.source, pending.output, deps, dependency, self.stream_handle)
        return pending.output


class PreparedGatherShards:
    """One fixed-shape gather of every rank's row shard into all rows through RoCE or PCIe DMA.

    Rank zero's shard comes first in the output rows, then rank one's, and so on, copied without
    arithmetic. The bootstrap owns the runtime, exchange group and coordinator; every
    participating rank declares the same operation name and enters preparation together.
    """

    def __init__(self, source, output, *, runtime, session, coordinator, name, concurrent=False):
        import torch.distributed as dist

        self.runtime, self.output = runtime, output
        self.dma = False
        self.pcie = False
        self.roce = False
        self.concurrent_input = None
        # Traced forwards test this flag, never the runtime: compile workers see a runtime that
        # owns RDMA or IPC resources only as a placeholder.
        self.single = runtime is None
        if runtime is None:
            if source.shape != output.shape or source.dtype != output.dtype:
                raise ValueError("a single-rank gather copies its shard into a matching output")
            self.handle = next(_HANDLES)
            _OWNERS[self.handle] = self
            return
        if not self.fits(runtime, source, output):
            raise ValueError("shard gathers require contiguous BF16 16-byte packs gathering into"
                             " the runtime's capacity")
        self.dma = _dma(runtime)
        island = _island_row_shard(runtime)
        self.pcie = self.dma or island
        self.roce = _roce(runtime)
        if self.dma:
            from b12x.comm import pcie

            self.plan = pcie.plan(
                pcie.dma_query_from_metadata(runtime, shape=(runtime.world_size, *source.shape), dtype=source.dtype),
                runtime=runtime,
            )
            ranks = tuple(dist.get_process_group_ranks(runtime.group))

            def prepare(state):
                return PreparedCall(
                    run=lambda: state.run_all_gather(source, out=output.view(runtime.world_size, *source.shape)),
                    output=output, owners=(runtime,),
                )
        elif island:
            from b12x.comm import pcie

            out_view = output.view(runtime.world_size, *source.shape)
            plan_kwargs = {"transport": "ce_local"} if concurrent else {}
            self.plan = runtime.plan(source, operation="all_gather", out=out_view, **plan_kwargs)
            ranks = tuple(dist.get_process_group_ranks(runtime.island_rs.group))

            def prepare(state):
                call = pcie.owner_prepared_call(state, inp=source, out=out_view)
                return PreparedCall(
                    run=call.run,
                    output=output,
                    capture_safe=call.capture_safe,
                    owners=call.owners,
                )
        else:
            self.plan = _roce_plan(runtime, coordinator, "AllReduce.gather_shards")
            ranks = tuple(dist.get_process_group_ranks(runtime.group))

            def prepare(state):
                return PreparedCall(run=lambda: state.gather_shards(source, out=output), output=output,
                                    owners=(runtime, source, output))
        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    @staticmethod
    def fits(runtime, source, output):
        """True when this runtime gathers `source`'s shard rows into every rank's `output`."""
        if runtime is None or not row_shard_surfaces(runtime) or source.ndim < 1:
            return False
        rows, world = source.shape[0], runtime.world_size
        row_bytes = source.numel() // max(rows, 1) * source.element_size()
        accepts = (runtime.should_all_gather(source) if (_dma(runtime) or _island_row_shard(runtime))
                   else runtime.should_gather_shards(source))
        return (tuple(output.shape) == (rows * world, *source.shape[1:])
                and source.dtype is torch.bfloat16 and output.dtype is source.dtype
                and source.is_contiguous() and output.is_contiguous()
                and row_bytes % 16 == 0
                and 0 < output.numel() * output.element_size() <= _row_shard_capacity_bytes(runtime)
                and accepts)

    def functional(self, *, session):
        """Allocate every rank's gathered rows inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            output.copy_(source)
        elif self.pcie:
            if dependencies:
                _pcie_gather_shards_dep(source, output, list(dependencies), self.handle)
            else:
                _pcie_gather_shards(source, output, self.handle)
        else:
            if dependencies:
                _gather_shards_dep(source, output, list(dependencies), self.handle)
            else:
                _gather_shards(source, output, self.handle)
        return output


class PreparedChunkedGatherShards:
    """Shard gathers larger than the runtime's row-shard capacity, gathered in shard-row chunks.

    Each chunk gathers ``world_size`` slices of `step` shard rows into a contiguous message, which is
    copied into the matching rows of every rank's full-size output. When all shard rows fit in one
    collective message, the gather writes directly into `output` without intermediate staging.
    """

    def __init__(self, source, output, *, runtime, session, coordinator, name, examples=None):
        from ignition.preparation.examples import declaration_tensor

        rows, world = source.shape[0], 1 if runtime is None else runtime.world_size
        step = rows
        if runtime is not None:
            # Each rank contributes one shard of the gathered message.
            row_bytes = source.numel() // max(rows, 1) * source.element_size()
            step = max(1, min(rows, _row_shard_capacity_bytes(runtime) // (row_bytes * world)))
        self.bounds = [(start, min(start + step, rows)) for start in range(0, rows, step)]
        if len(self.bounds) == 1:
            self.parts = [PreparedGatherShards(source, output, runtime=runtime,
                                               session=session, coordinator=coordinator, name=name)]
            self.staging_layout = None
        else:
            staging = declaration_tensor(examples, "chunked_gather_shards.staging",
                                         (world * step, *source.shape[1:]), source.dtype, source.device)
            self.parts = [PreparedGatherShards(source[begin:end], staging[:world * (end - begin)], runtime=runtime,
                                               session=session, coordinator=coordinator,
                                               name=f"{name}.{index}")
                          for index, (begin, end) in enumerate(self.bounds)]
            self.staging_layout = (tuple(staging.shape), staging.stride())
        self.output, self.world = output, world

    @staticmethod
    def fits(runtime, source, output):
        """True when this runtime gathers `source`'s shards into `output` in whole shard-row chunks."""
        if runtime is None or not row_shard_surfaces(runtime) or source.ndim < 1 or not source.shape[0]:
            return False
        world = runtime.world_size
        # One shard row per rank is the smallest chunk, so its eligibility covers every larger chunk.
        return (tuple(output.shape) == (source.shape[0] * world, *source.shape[1:])
                and PreparedGatherShards.fits(runtime, source[:1], output[:world]))

    def functional(self, *, session):
        """Allocate the gathered rows and any multi-chunk staging inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            for part in self.parts:
                part.functional(session=session)
        return self

    def __call__(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.staging_layout is None:
            return self.parts[0](source, output, dependencies=dependencies)
        shape, stride = self.staging_layout
        staging = torch.empty_strided(shape, stride, dtype=source.dtype, device=source.device)
        window = output.view(self.world, source.shape[0], *output.shape[1:])
        deps = dependencies
        for (begin, end), part in zip(self.bounds, self.parts, strict=True):
            chunk = staging[:self.world * (end - begin)]
            part(source[begin:end], chunk, dependencies=deps)
            window[:, begin:end].copy_(chunk.view(self.world, end - begin, *window.shape[2:]))
            if part.pcie or part.roce:
                deps = (output,)
        return output


def _dma_all_to_all_exec(owner, source, output):
    owner.runtime.all_to_all(source, out=output, plan=owner.plan)


@torch.library.custom_op("flare::pcie_all_to_all", mutates_args=("output",))
def _pcie_all_to_all(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    _dma_all_to_all_exec(_OWNERS[handle], source, output)


@_pcie_all_to_all.register_fake
def _fake_pcie_all_to_all(source, output, handle):
    pass


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collective.
@torch.library.custom_op("flare::pcie_all_to_all_dep", mutates_args=("output",))
def _pcie_all_to_all_dep(source: torch.Tensor, output: torch.Tensor,
                         dependencies: list[torch.Tensor], handle: int) -> None:
    _dma_all_to_all_exec(_OWNERS[handle], source, output)


@_pcie_all_to_all_dep.register_fake
def _fake_pcie_all_to_all_dep(source, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::start_all_to_all", mutates_args=("output",))
def _start_all_to_all(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                      handle: int, stream: int) -> None:
    _launch_auxiliary(source, output, handle, stream, _dma_all_to_all_exec)


@_start_all_to_all.register_fake
def _fake_start_all_to_all(source, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_all_to_all", mutates_args=("output",))
def _join_all_to_all(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                     dependency: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_all_to_all.register_fake
def _fake_join_all_to_all(source, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingAllToAll:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


def _pcie_row_to_col_all_to_all_exec(owner, source, output):
    owner.runtime.row_to_col_all_to_all(source, out=output, plan=owner.plan)


@torch.library.custom_op("flare::pcie_row_to_col_all_to_all", mutates_args=("output",))
def _pcie_row_to_col_all_to_all(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    _pcie_row_to_col_all_to_all_exec(_OWNERS[handle], source, output)


@_pcie_row_to_col_all_to_all.register_fake
def _fake_pcie_row_to_col_all_to_all(source, output, handle):
    pass


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collective.
@torch.library.custom_op("flare::pcie_row_to_col_all_to_all_dep", mutates_args=("output",))
def _pcie_row_to_col_all_to_all_dep(source: torch.Tensor, output: torch.Tensor,
                                    dependencies: list[torch.Tensor], handle: int) -> None:
    _pcie_row_to_col_all_to_all_exec(_OWNERS[handle], source, output)


@_pcie_row_to_col_all_to_all_dep.register_fake
def _fake_pcie_row_to_col_all_to_all_dep(source, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::start_row_to_col_all_to_all", mutates_args=("output",))
def _start_row_to_col_all_to_all(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                                 handle: int, stream: int) -> None:
    _launch_auxiliary(source, output, handle, stream, _pcie_row_to_col_all_to_all_exec)


@_start_row_to_col_all_to_all.register_fake
def _fake_start_row_to_col_all_to_all(source, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_row_to_col_all_to_all", mutates_args=("output",))
def _join_row_to_col_all_to_all(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                                dependency: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_row_to_col_all_to_all.register_fake
def _fake_join_row_to_col_all_to_all(source, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingRowToColAllToAll:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


class _ConcurrentAllToAll:
    """Shared overlap wrapper for PCIe all-to-all collectives on an auxiliary stream."""

    _channel_attr: str
    _label: str
    _pending_cls: type

    def __init__(self, all_to_all, *, workspace, session, parallel_plans, send_buffer=None):
        from ignition.preparation.scratch import ScratchArena

        plans = tuple(parallel_plans)
        if all_to_all.single or not getattr(all_to_all, self._channel_attr, False):
            raise ValueError(f"{self._label} requires a prepared PCIe DMA channel")
        if not isinstance(workspace, ScratchArena) or not workspace.overlap or not plans:
            raise ValueError(f"{self._label} requires an overlap arena and local plans")
        self.all_to_all = all_to_all
        self.all_to_all.concurrent_input = send_buffer
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        required_sms = _collective_reserve_sms(all_to_all.runtime)
        for plan in plans:
            workspace.register_parallel(all_to_all.plan, plan, reserve_sms=required_sms)
        register_finalizer(session, self.validate_scratch)

    def validate_scratch(self):
        if self.all_to_all.plan.memory_requirements().scratch_nbytes:
            raise ValueError(f"{self._label} requires a plan without caller scratch")

    def functional(self, *, session):
        self.all_to_all.functional(session=session)
        return self

    def start(self, source, output=None, *, dependencies=(), clone=True):
        if output is None:
            output = self.all_to_all.output
        if output is None:
            shape, stride, dtype = self.all_to_all.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        send = source.clone() if (clone and self.all_to_all.concurrent_input is None) else source
        deps = list(dependencies)
        self._launch_start(send, output, deps)
        return self._pending_cls(send, output, deps)

    def finish(self, pending, dependency):
        self._launch_join(pending.source, pending.output, pending.dependencies, dependency)
        return pending.output


class ConcurrentAllToAll(_ConcurrentAllToAll):
    """Overlap a prepared PCIe DMA all-to-all with local compute on an auxiliary stream."""

    _channel_attr = "dma"
    _label = "concurrent all-to-all"
    _pending_cls = PendingAllToAll

    def _launch_start(self, send, output, deps):
        _start_all_to_all(send, output, deps, self.all_to_all.handle, self.stream_handle)

    def _launch_join(self, source, output, deps, dependency):
        _join_all_to_all(source, output, deps, dependency, self.stream_handle)


class PreparedAllToAll:
    """One fixed-shape peer-targeted exchange `[world_size, *slice] -> [world_size, *slice]` via PCIe DMA.

    Each rank sends `source[peer]` to `peer` and receives `peer`'s slice for this rank in
    `output[peer]` without arithmetic. The bootstrap owns the runtime, exchange group, and
    coordinator; every participating rank declares the same operation name and enters
    preparation together.
    """

    def __init__(self, source, output, *, runtime, session, coordinator, name):
        import torch.distributed as dist
        from b12x.comm import pcie

        self.runtime, self.output = runtime, output
        self.dma = False
        self.concurrent_input = None
        # Traced forwards test this flag, never the runtime: compile workers see a runtime that
        # owns RDMA or IPC resources only as a placeholder.
        self.single = runtime is None
        if runtime is None:
            if source.shape != output.shape or source.dtype != output.dtype:
                raise ValueError("a single-rank all-to-all copies its source into a matching output")
            return
        if not self.fits(runtime, source, output):
            raise ValueError("PCIe DMA all-to-all requires contiguous 16-byte-aligned "
                             "[world_size, *slice] tensors within runtime capacity")
        self.dma = True
        if (source.dtype in (torch.bfloat16, torch.float16, torch.float32)
                and source.numel() % (runtime.world_size * 8) == 0):
            meta_shape, meta_dtype = tuple(source.shape), source.dtype
        else:
            # All-to-all transfers raw 16-byte-aligned bytes; express the byte footprint in BF16
            # for the DMA metadata query without changing the executed tensor dtype.
            slice_bytes = source.numel() * source.element_size() // runtime.world_size
            meta_shape, meta_dtype = (runtime.world_size, slice_bytes // 2), torch.bfloat16
        self.plan = pcie.plan(
            pcie.dma_query_from_metadata(runtime, shape=meta_shape, dtype=meta_dtype),
            runtime=runtime,
        )
        ranks = tuple(dist.get_process_group_ranks(runtime.group))

        def prepare(state):
            return PreparedCall(run=lambda: state.run_all_to_all(source, out=output), output=output,
                                owners=(runtime,))

        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    @staticmethod
    def fits(runtime, source, output):
        """True when this PCIe DMA runtime can exchange `source[peer]` into `output[src]`."""
        if runtime is None or not _dma(runtime) or not hasattr(runtime, "should_all_to_all"):
            return False
        if source.ndim < 2 or source.shape[0] != runtime.world_size:
            return False
        slice_bytes = source.numel() // runtime.world_size * source.element_size()
        return (tuple(output.shape) == tuple(source.shape)
                and output.dtype is source.dtype
                and output.device == source.device
                and source.is_contiguous() and output.is_contiguous()
                and slice_bytes > 0 and slice_bytes % 16 == 0
                and source.numel() * source.element_size() <= runtime.max_bytes
                and runtime.should_all_to_all(source))

    def functional(self, *, session):
        """Allocate this rank's all-to-all destination inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            if output is not source:
                output.copy_(source)
        elif dependencies:
            _pcie_all_to_all_dep(source, output, list(dependencies), self.handle)
        else:
            _pcie_all_to_all(source, output, self.handle)
        return output


class ConcurrentRowToColAllToAll(_ConcurrentAllToAll):
    """Overlap a prepared PCIe row-to-column all-to-all with local compute on an auxiliary stream."""

    _channel_attr = "pcie"
    _label = "concurrent row-to-column all-to-all"
    _pending_cls = PendingRowToColAllToAll

    def _launch_start(self, send, output, deps):
        _start_row_to_col_all_to_all(send, output, deps, self.all_to_all.handle, self.stream_handle)

    def _launch_join(self, source, output, deps, dependency):
        _join_row_to_col_all_to_all(source, output, deps, dependency, self.stream_handle)


@torch.library.custom_op("flare::roce_row_to_col_all_to_all", mutates_args=("output",))
def _roce_row_to_col_all_to_all(source: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.row_to_col_all_to_all(source, out=output, plan=owner.plan)


@_roce_row_to_col_all_to_all.register_fake
def _fake_roce_row_to_col_all_to_all(source, output, handle):
    pass


@torch.library.custom_op("flare::roce_row_to_col_all_to_all_dep", mutates_args=("output",))
def _roce_row_to_col_all_to_all_dep(source: torch.Tensor, output: torch.Tensor,
                                    dependencies: list[torch.Tensor], handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.row_to_col_all_to_all(source, out=output, plan=owner.plan)


@_roce_row_to_col_all_to_all_dep.register_fake
def _fake_roce_row_to_col_all_to_all_dep(source, output, dependencies, handle):
    pass


class PreparedRowToColAllToAll:
    """Repartition BF16 row shards [st, world * c] into column shards [world * st, c]."""

    def __init__(self, source, output, *, runtime, session, coordinator, name):
        import torch.distributed as dist

        self.runtime, self.output = runtime, output
        self.pcie = False
        self.roce = False
        self.concurrent_input = None
        self.single = runtime is None
        if runtime is None:
            if source.shape != output.shape or source.dtype != output.dtype:
                raise ValueError("a single-rank all-to-all copies its source into a matching output")
            return
        if not self.fits(runtime, source, output):
            raise ValueError("row-to-column all-to-all requires contiguous BF16 matrices within capacity")
        if _island_row_shard(runtime):
            from b12x.comm import pcie

            self.pcie = True
            self.plan = runtime.plan(source, operation="row_to_col_all_to_all", out=output)
            ranks = tuple(dist.get_process_group_ranks(runtime.island_rs.group))

            def prepare(state):
                return pcie.owner_prepared_call(state, inp=source, out=output)
        else:
            self.roce = True
            self.plan = _roce_plan(runtime, coordinator, "AllReduce.row_to_col_all_to_all")
            ranks = tuple(dist.get_process_group_ranks(runtime.group))

            def prepare(state):
                return PreparedCall(run=lambda: state.row_to_col_all_to_all(source, out=output),
                                    output=output, owners=(runtime, source, output))

        declare(session, (self.plan.request(name=name, prepare_call=prepare,
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    @staticmethod
    def fits(runtime, source, output):
        """True when this runtime repartitions `source` [st, world * c] into `output` [world * st, c]."""
        if (runtime is None or (not _island_row_shard(runtime) and not _roce(runtime))
                or not hasattr(runtime, "should_row_to_col_all_to_all") or source.ndim != 2):
            return False
        st, full_c = source.shape
        world = runtime.world_size
        return (st > 0 and full_c > 0 and full_c % world == 0
                and tuple(output.shape) == (st * world, full_c // world)
                and source.dtype is torch.bfloat16 and output.dtype is source.dtype
                and source.is_contiguous() and output.is_contiguous()
                and runtime.should_row_to_col_all_to_all(source))

    def functional(self, *, session):
        """Allocate this rank's column-shard destination inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        return self

    def __call__(self, source, output=None, *, dependencies=()):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            output.copy_(source)
        elif self.pcie:
            if dependencies:
                _pcie_row_to_col_all_to_all_dep(source, output, list(dependencies), self.handle)
            else:
                _pcie_row_to_col_all_to_all(source, output, self.handle)
        else:
            if dependencies:
                _roce_row_to_col_all_to_all_dep(source, output, list(dependencies), self.handle)
            else:
                _roce_row_to_col_all_to_all(source, output, self.handle)
        return output


@torch.library.custom_op("flare::roce_chunked_all_gather", mutates_args=("output",))
def _chunked_all_gather(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                        handle: int) -> None:
    owner = _OWNERS[handle]
    # One prepared gather supplies the plan; every chunk launches it over its own rows.
    for begin, end in owner.bounds:
        _gather_columns(source[begin:end], output[begin:end], owner.parts[0].handle)


@_chunked_all_gather.register_fake
def _fake_chunked_all_gather(source, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::roce_chunked_all_gather_gated", mutates_args=("output",))
def _chunked_all_gather_gated(source: torch.Tensor, gates: torch.Tensor, output: torch.Tensor,
                              dependencies: list[torch.Tensor], handle: int) -> None:
    owner = _OWNERS[handle]
    # Each chunk reads its own gate: every rank skips the chunks whose gate is zero.
    for index, (begin, end) in enumerate(owner.bounds):
        _gather_columns(source[begin:end], output[begin:end], owner.parts[0].handle, gate=gates[index:index + 1])


@_chunked_all_gather_gated.register_fake
def _fake_chunked_all_gather_gated(source, gates, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::start_chunked_all_gather_gated", mutates_args=("output",))
def _start_chunked_all_gather_gated(source: torch.Tensor, gates: torch.Tensor, output: torch.Tensor,
                                    dependencies: list[torch.Tensor], handle: int, stream: int) -> None:
    auxiliary = torch.cuda.ExternalStream(stream, device=source.device)
    auxiliary.wait_stream(torch.cuda.current_stream(source.device))
    owner = _OWNERS[handle]
    with torch.cuda.stream(auxiliary):
        if owner.launches:
            for index, (begin, end) in enumerate(owner.bounds):
                _gather_columns(source[begin:end], output[begin:end], owner.parts[0].handle,
                                gate=gates[index:index + 1])
        else:
            for index, ((begin, end), part) in enumerate(zip(owner.bounds, owner.parts, strict=True)):
                _gather_columns(source[begin:end], output[begin:end], part.handle,
                                gate=gates[index:index + 1])


@_start_chunked_all_gather_gated.register_fake
def _fake_start_chunked_all_gather_gated(source, gates, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_chunked_all_gather_gated", mutates_args=("output",))
def _join_chunked_all_gather_gated(source: torch.Tensor, gates: torch.Tensor, output: torch.Tensor,
                                   dependencies: list[torch.Tensor], dependency: torch.Tensor,
                                   stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_chunked_all_gather_gated.register_fake
def _fake_join_chunked_all_gather_gated(source, gates, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingChunkedGatedAllGather:
    source: torch.Tensor
    gates: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


class ConcurrentChunkedGatedAllGather:
    """Overlap a prepared gated chunked column gather with local compute on an auxiliary stream."""

    def __init__(self, gather, *, workspace, session, parallel_plans):
        from ignition.preparation.scratch import ScratchArena

        plans = tuple(parallel_plans)
        if not gather.parts or gather.parts[0].single:
            raise ValueError("concurrent gated chunked gather requires a prepared multi-rank channel")
        if not isinstance(workspace, ScratchArena) or not workspace.overlap or not plans:
            raise ValueError("concurrent gated chunked gather requires an overlap arena and local plans")
        self.gather = gather
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        required_sms = _collective_reserve_sms(gather.parts[0].runtime)
        for part in gather.parts:
            for plan in plans:
                workspace.register_parallel(part.plan, plan, reserve_sms=required_sms)
        register_finalizer(session, self.validate_scratch)

    def validate_scratch(self):
        for part in self.gather.parts:
            if part.plan.memory_requirements().scratch_nbytes:
                raise ValueError("concurrent gated chunked gather requires plans without caller scratch")

    def start(self, source, gates, output=None, *, dependencies=()):
        if output is None:
            output = self.gather.output
        if output is None:
            shape, stride, dtype = self.gather.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        deps = [*self.gather.dependencies, *dependencies]
        _start_chunked_all_gather_gated(source, gates, output, deps, self.gather.handle, self.stream_handle)
        return PendingChunkedGatedAllGather(source, gates, output, deps)

    def finish(self, pending, dependency):
        _join_chunked_all_gather_gated(
            pending.source, pending.gates, pending.output, pending.dependencies, dependency, self.stream_handle
        )
        return pending.output


class PreparedChunkedAllGather:
    """Column gathers of more rows than the channel's batch capacity, gathered in row chunks it accepts.

    Each chunk is a PreparedAllGather over contiguous row views of the source and output, so a channel sized
    for decode can also gather prefill activations; the chunks run in order on one stream.

    Across RoCE hosts, gated gathers chunk rows so closed chunks skip unused history (`_roce_part_rows`
    scaled by `scale`). Ungated gathers fit in one paced RoCE exchange whenever the channel capacity allows
    (override with FLARE_ROCE_LEGACY_CHUNK=1 to force legacy small parts).
    """

    launches = False

    def __init__(self, source, output, *, runtime, session, coordinator, name, dependencies=(), has_gate=False,
                 scale=1):
        rows = source.shape[0]
        roce = runtime is not None and _roce(runtime)
        if runtime is None:
            step = rows
        elif roce:
            row_bytes = source[0].numel() * source.element_size()
            if has_gate or os.environ.get("FLARE_ROCE_LEGACY_CHUNK") == "1":
                step = min(rows, scale * _roce_part_rows(runtime, row_bytes, gathered=True))
            else:
                cap = max(runtime.max_gather_bytes, runtime.pipe_bytes // runtime.world_size)
                step = max(1, min(rows, cap // row_bytes))
        else:
            step = max(1, min(rows, runtime.max_batch_size))
        self.bounds = [(start, min(start + step, rows)) for start in range(0, rows, step)]
        self.launches = roce and len(self.bounds) > 1
        declared = self.bounds[:1] if self.launches else self.bounds
        self.parts = [PreparedAllGather(source[begin:end], output[begin:end], runtime=runtime, session=session,
                                        coordinator=coordinator, name=name if len(declared) == 1 else f"{name}.{index}",
                                        dependencies=() if self.launches else dependencies, has_gate=has_gate)
                      for index, (begin, end) in enumerate(declared)]
        if has_gate and not all(part.gated for part in self.parts):
            raise ValueError("gated chunks require a runtime whose gather reads a device gate")
        self.dependencies = list(dependencies) if self.launches else []
        self.output = output
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        """Allocate one destination shared by the ordered row chunks."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            for part in self.parts:
                part.functional(session=session)
        self.dependencies = []
        return self

    def __call__(self, source, output=None, *, dependencies=(), gates=None):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.launches and gates is not None:
            _chunked_all_gather_gated(source, gates, output, [*self.dependencies, *dependencies], self.handle)
        elif self.launches:
            _chunked_all_gather(source, output, [*self.dependencies, *dependencies], self.handle)
        else:
            for index, ((begin, end), part) in enumerate(zip(self.bounds, self.parts, strict=True)):
                options = {"dependencies": dependencies} if dependencies else {}
                if gates is not None:
                    options["gate"] = gates[index:index + 1]
                part(source[begin:end], output[begin:end], **options)
        return output

    def run_eager(self, source):
        """Gather on the current stream from inside another eager operation."""
        output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        parts = self.parts * len(self.bounds) if self.launches else self.parts
        for (begin, end), part in zip(self.bounds, parts, strict=True):
            part.run_eager(source[begin:end], output[begin:end])
        return output


def _sharded_all_reduce_exec(owner, source, addend, output, shard):
    # One prepared reduce-scatter and one prepared shard gather supply the plans every chunk launches.
    runtime, world = owner.parts[0].runtime, owner.world
    scatter, gather = owner.parts[0].plan, owner.gather.plan
    for begin, end in owner.bounds:
        # A shard gather returns the shards of the reduce-scatter it follows.
        piece = shard[begin // world:end // world]
        if addend is None:
            runtime.reduce_scatter(source[begin:end], out=piece, plan=scatter)
        else:
            runtime.reduce_scatter(source[begin:end], out=piece, addend=addend[begin:end], plan=scatter)
        runtime.gather_shards(piece, out=output[begin:end], plan=gather)


# `dependencies` is an unread graph-ordering operand that orders preceding writes before the collectives.
@torch.library.custom_op("flare::roce_sharded_all_reduce", mutates_args=("output", "shard"))
def _sharded_all_reduce(source: torch.Tensor, output: torch.Tensor, shard: torch.Tensor,
                        dependencies: list[torch.Tensor], handle: int) -> None:
    _sharded_all_reduce_exec(_OWNERS[handle], source, None, output, shard)


@_sharded_all_reduce.register_fake
def _fake_sharded_all_reduce(source, output, shard, dependencies, handle):
    pass


@torch.library.custom_op("flare::roce_sharded_all_reduce_addend", mutates_args=("output", "shard"))
def _sharded_all_reduce_addend(source: torch.Tensor, addend: torch.Tensor, output: torch.Tensor, shard: torch.Tensor,
                               dependencies: list[torch.Tensor], handle: int) -> None:
    _sharded_all_reduce_exec(_OWNERS[handle], source, addend, output, shard)


@_sharded_all_reduce_addend.register_fake
def _fake_sharded_all_reduce_addend(source, addend, output, shard, dependencies, handle):
    pass


class PreparedChunkedAllReduce:
    """A row-major reduction larger than its PCIe runtime's capacity, reduced in row chunks the runtime accepts.

    Each chunk is a PreparedAllReduce over contiguous row views of the source and output, so a channel sized
    for decode can also reduce prefill activations; the chunks run in order on one stream.

    Across RoCE hosts, a reduction that would be one pipelined two-shot exchange and whose rows divide
    among the ranks reduces instead in sharded chunks (`sharded`): each chunk reduce-scatters into row
    shards and gathers the shards back, within half of the one-shot capacity (`_roce_part_rows`).
    The pipelined path is the same reduce-scatter and gather over the whole operand and returns the same
    bits. The chunks are launches of one prepared reduce-scatter and one prepared shard gather inside
    one operation of the traced forward, which keeps a prefill forward's operation count independent of
    its row count; each launch is still a node of every captured graph, so an operand of several
    pipelined exchanges keeps them.
    """

    sharded = False

    def __init__(self, source, output, *, runtime, session, coordinator, name, has_addend=False,
                 max_chunk_rows=None):
        rows = source.shape[0]
        step = rows
        if runtime is not None and _roce(runtime):
            row_bytes = source[0].numel() * source.element_size()
            step = min(rows, max(runtime.max_size, runtime.pipe_bytes) // row_bytes)
            if max_chunk_rows is not None:
                step = min(step, max_chunk_rows)
            if step < 1:
                raise ValueError("one reduction row exceeds the RoCE channel capacity")
            if os.environ.get("FLARE_ROCE_SHARDED_REDUCE") == "1":
                world = runtime.world_size
                part = min(rows, _roce_part_rows(runtime, row_bytes))
                if (part and rows == step and rows % world == 0 and _roce_pipelined(runtime, source)
                        and source.dtype is torch.bfloat16 and row_shard_surfaces(runtime)):
                    self.sharded, self.world, step = True, world, part
        elif runtime is not None:
            from b12x.comm import pcie

            if isinstance(runtime, pcie.DmaAllReduce):
                row_bytes = source[0].numel() * source.element_size()
                step = min(rows, runtime.max_bytes // row_bytes)
                while step > 1 and not runtime.should_allreduce(source[:step]):
                    step -= 1
            else:
                # One-shot pools answer through their stream channel; hierarchical runtimes directly.
                accepts = (runtime.for_stream().should_allreduce
                           if runtime.algorithm == "oneshot"
                           else runtime.should_allreduce)
                while step > 1 and not accepts(source[:step]):
                    step = (step + 1) // 2
            if max_chunk_rows is not None:
                step = min(step, max_chunk_rows)
        self.bounds = [(start, min(start + step, rows)) for start in range(0, rows, step)]
        if self.sharded:
            begin, end = self.bounds[0]
            shard = _shard_example(source, rows // world)
            common = dict(runtime=runtime, session=session, coordinator=coordinator)
            self.parts = [PreparedReduceScatter(source[begin:end], shard[begin // world:end // world],
                                                name=f"{name}.scatter", has_addend=has_addend, **common)]
            self.gather = PreparedGatherShards(shard[begin // world:end // world], output[begin:end],
                                               name=f"{name}.gather", **common)
            self.handle = next(_HANDLES)
            _OWNERS[self.handle] = self
        else:
            self.parts = [PreparedAllReduce(source[begin:end], output[begin:end], runtime=runtime, session=session,
                                            coordinator=coordinator,
                                            name=name if len(self.bounds) == 1 else f"{name}.{index}",
                                            has_addend=has_addend)
                          for index, (begin, end) in enumerate(self.bounds)]
        self.fused_addend = all(part.fused_addend for part in self.parts)
        self.output = output

    def functional(self, *, session):
        """Allocate one destination shared by the ordered row chunks."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
            for part in (*self.parts, *((self.gather,) if self.sharded else ())):
                part.functional(session=session)
        return self

    def __call__(self, source, output=None, *, parts=None, dependencies=(), addend=None):
        if self.sharded:
            if parts is not None:
                raise ValueError("a sharded reduction runs every chunk in one operation")
            start_part, end_part = 0, len(self.bounds)
        elif parts is None:
            start_part, end_part = 0, len(self.parts)
        else:
            start_part, end_part = parts
            if not (0 <= start_part < end_part <= len(self.parts)):
                raise ValueError(f"chunk range {parts!r} out of bounds for {len(self.parts)} parts")
        base = self.bounds[start_part][0]
        rows = self.bounds[end_part - 1][1] - base
        if source.shape[0] != rows:
            raise ValueError(f"source has {source.shape[0]} rows, expected {rows} for parts {(start_part, end_part)}")
        if output is None:
            if parts is None and self.output is not None:
                output = self.output
            elif self.output is not None:
                output = self.output[base:base + rows]
            else:
                shape, stride, dtype = self.output_layout
                output = torch.empty_strided((rows, *shape[1:]), stride, dtype=dtype, device=source.device)
        if self.sharded:
            if addend is not None and not self.fused_addend:
                source, addend = source + addend, None
            shard = torch.empty((rows // self.world, *source.shape[1:]), dtype=source.dtype, device=source.device)
            if addend is None:
                _sharded_all_reduce(source, output, shard, list(dependencies), self.handle)
            else:
                _sharded_all_reduce_addend(source, addend, output, shard, list(dependencies), self.handle)
            return output
        prev = None
        for idx in range(start_part, end_part):
            begin, end = self.bounds[idx]
            lo, hi = begin - base, end - base
            deps = dependencies if prev is None else (*dependencies, prev)
            part_addend = None if addend is None else addend[lo:hi]
            if deps and part_addend is not None:
                self.parts[idx](source[lo:hi], output[lo:hi], dependencies=deps, addend=part_addend)
            elif deps:
                self.parts[idx](source[lo:hi], output[lo:hi], dependencies=deps)
            elif part_addend is not None:
                self.parts[idx](source[lo:hi], output[lo:hi], addend=part_addend)
            else:
                self.parts[idx](source[lo:hi], output[lo:hi])
            prev = output[lo:hi]
        return output


@dataclass(frozen=True)
class WeightedGroupSource:
    """Ordered weighted groups with physical [rows, groups, hidden] storage.

    Weights are FP32 [rows, groups]; IDs are int32/int64 with the same shape.
    IDs outside [0, id_limit) supply zero values before multiplication.
    """

    values: torch.Tensor
    weights: torch.Tensor
    ids: torch.Tensor
    id_limit: int

    def arguments(self):
        return dict(group_weights=self.weights, group_ids=self.ids, group_id_limit=self.id_limit)


@torch.library.custom_op("flare::pcie_all_reduce_rmsnorm", mutates_args=("residual", "output"))
def _all_reduce_rmsnorm(source: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                       output: torch.Tensor, handle: int, input_addend: torch.Tensor | None = None,
                       group_weights: torch.Tensor | None = None, group_ids: torch.Tensor | None = None) -> None:
    owner = _OWNERS[handle]
    owner.runtime.all_reduce_fused_add_rms_norm(source, residual, weight, owner.eps, plan=owner.plan,
        out=output, residual_out=residual, zero_centered=owner.zero_centered, reduction_dtype=owner.reduction_dtype,
        input_addend=input_addend, group_weights=group_weights, group_ids=group_ids,
        group_id_limit=owner.group_id_limit)


@_all_reduce_rmsnorm.register_fake
def _fake_all_reduce_rmsnorm(source, residual, weight, output, handle, input_addend=None,
                             group_weights=None, group_ids=None):
    pass


class PreparedAllReduceRMSNorm:
    """Reduce an optional rounded source sum, update the residual, and normalize.

    Weighted groups reduce in group order with separate FP32 multiplies and
    adds, then round to source precision. An input addend shares the logical
    [rows, hidden] geometry and dtype; its FP32 addition rounds to source
    precision before tensor-parallel reduction.
    """

    @staticmethod
    def fits(runtime, source):
        from b12x.comm import pcie

        if isinstance(source, WeightedGroupSource):
            if not isinstance(runtime, pcie.AllReduce) or runtime.algorithm != "oneshot" or not runtime.single_channel:
                return False
            channel = runtime.prepared_channel_for_stream(None, None)
            if not pcie.oneshot_has_eager_tables(channel):
                return False
            source, *_ = pcie.oneshot_grouped_inputs(source.values, **source.arguments())
        return (isinstance(runtime, pcie.AllReduce) and runtime.algorithm == "oneshot"
                and runtime.single_channel and source.ndim == 2 and source.shape[0] > 0
                and source.is_contiguous() and source.dtype in (torch.float16, torch.bfloat16, torch.float32)
                and source.shape[1] * source.element_size() % 16 == 0
                and 0 < source.numel() * source.element_size() <= runtime.max_size)

    def __init__(self, source, residual, weight, output, *, eps, runtime, session, coordinator, name,
                 zero_centered=False, reduction_dtype=None, input_addend=None):
        import torch.distributed as dist
        from b12x.comm.pcie import oneshot_prepare_fused_call as _prepare_fused_call

        if not self.fits(runtime, source):
            raise ValueError("fused all-reduce RMSNorm requires a single-channel one-shot runtime within its capacity")
        self.runtime, self.residual, self.weight, self.output = runtime, residual, weight, output
        self.input_addend = input_addend
        grouped = source if isinstance(source, WeightedGroupSource) else None
        group_arguments = {} if grouped is None else grouped.arguments()
        self.group_weights = None if grouped is None else grouped.weights
        self.group_ids = None if grouped is None else grouped.ids
        self.group_id_limit = 0 if grouped is None else grouped.id_limit
        source = source if grouped is None else grouped.values
        self.eps, self.zero_centered, self.reduction_dtype = eps, zero_centered, reduction_dtype
        self.plan = runtime.plan(source, operation="all_reduce_fused_add_rms_norm", residual=residual,
            weight=weight, out=output, residual_out=residual, zero_centered=zero_centered, reduction_dtype=reduction_dtype,
            input_addend=input_addend, **group_arguments)
        ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: _prepare_fused_call(state, inp=source, residual=residual, weight=weight,
                out=output, residual_out=residual, epsilon=eps, input_addend=input_addend, **group_arguments,
                owners=(runtime, source, residual, weight, output, input_addend, self.group_weights, self.group_ids)),
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
        self.output = self.residual = self.input_addend = self.group_weights = self.group_ids = None
        return self

    def __call__(self, source, residual, *, input_addend=None, group_weights=None, group_ids=None):
        output = self.output
        if output is None:
            output = torch.empty_strided(self.output_layout[0], self.output_layout[1], dtype=self.output_layout[2], device=source.device)
        else:
            input_addend, group_weights, group_ids = self.input_addend, self.group_weights, self.group_ids
        _all_reduce_rmsnorm(source, residual, self.weight, output, self.handle, input_addend,
                           group_weights, group_ids)
        return output


@torch.library.custom_op("flare::pcie_all_reduce_add", mutates_args=("residual",))
def _all_reduce_add(source: torch.Tensor, residual: torch.Tensor, handle: int,
                    input_addend: torch.Tensor | None = None,
                    group_weights: torch.Tensor | None = None,
                    group_ids: torch.Tensor | None = None) -> None:
    owner = _OWNERS[handle]
    owner.runtime.all_reduce_fused_add(source, residual, plan=owner.plan,
        input_addend=input_addend, group_weights=group_weights,
        group_ids=group_ids, group_id_limit=owner.group_id_limit)


@_all_reduce_add.register_fake
def _fake_all_reduce_add(source, residual, handle, input_addend=None, group_weights=None, group_ids=None):
    pass


class PreparedAllReduceAdd:
    """Reduce weighted contributions and update every residual row in place."""

    fits = staticmethod(PreparedAllReduceRMSNorm.fits)

    def __init__(self, source, residual, *, runtime, session, coordinator, name,
                 reduction_dtype=None, input_addend=None):
        import torch.distributed as dist
        from b12x.comm.pcie import oneshot_prepare_fused_call as _prepare_fused_call

        if not self.fits(runtime, source):
            raise ValueError("residual reduction requires a single-channel one-shot runtime within capacity")
        self.runtime, self.input_addend = runtime, input_addend
        grouped = source if isinstance(source, WeightedGroupSource) else None
        arguments = {} if grouped is None else grouped.arguments()
        self.group_weights = None if grouped is None else grouped.weights
        self.group_ids = None if grouped is None else grouped.ids
        self.group_id_limit = 0 if grouped is None else grouped.id_limit
        source = source if grouped is None else grouped.values
        self.plan = runtime.plan(source, operation="all_reduce_fused_add", residual=residual,
            residual_out=residual, reduction_dtype=reduction_dtype, input_addend=input_addend, **arguments)
        ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: _prepare_fused_call(state, inp=source, residual=residual,
                weight=None, out=None, residual_out=residual, epsilon=0.0,
                input_addend=input_addend, **arguments,
                owners=(runtime, source, residual, input_addend, self.group_weights, self.group_ids)),
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        self.input_addend = self.group_weights = self.group_ids = None
        return self

    def __call__(self, source, residual, *, input_addend=None, group_weights=None, group_ids=None):
        _all_reduce_add(source, residual, self.handle,
                        self.input_addend if input_addend is None else input_addend,
                        self.group_weights if group_weights is None else group_weights,
                        self.group_ids if group_ids is None else group_ids)
        return residual


def _gather_transport_view(tensor, *, roce=False):
    # Two BF16 transport lanes preserve every FP32 bit without conversion. RoCE carries BF16 only, so
    # E4M3 columns cross hosts as byte pairs.
    if tensor.dtype == torch.float32:
        return tensor.view(torch.bfloat16)
    if roce and tensor.dtype == torch.float8_e4m3fn:
        return tensor.view(torch.uint8).view(torch.bfloat16)
    return tensor


def _gather_columns(source, output, handle, gate=None):
    owner = _OWNERS[handle]
    runtime = owner.runtime
    if owner.dma:
        runtime.all_gather(source, out=output, plan=owner.plan)
        return
    source = _gather_transport_view(source, roce=owner.roce)
    output = _gather_transport_view(output, roce=owner.roce)
    kwargs = {} if gate is None else {"gate": gate}
    if owner.roce:
        if getattr(owner, "roce_pipelined_col", False) and gate is None:
            row_bytes = source.shape[1] * source.element_size()
            runtime.gather_shards(source, out=output, plan=owner.plan, col_row_bytes=row_bytes)
        else:
            runtime.all_gather(source, dim=-1, out=output, plan=owner.plan, **kwargs)
        return
    runtime.all_gather_heads(
        source.view(source.shape[0], runtime.heads_per_rank, runtime.query_head_dim),
        out=output.view(output.shape[0], runtime.total_heads, runtime.query_head_dim),
        plan=owner.plan, **kwargs)


@torch.library.custom_op("flare::pcie_all_gather", mutates_args=("output",))
def _all_gather(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor], handle: int) -> None:
    _gather_columns(source, output, handle)


@_all_gather.register_fake
def _fake_all_gather(source, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::pcie_all_gather_gated", mutates_args=("output",))
def _all_gather_gated(source: torch.Tensor, gate: torch.Tensor, output: torch.Tensor,
                      dependencies: list[torch.Tensor], handle: int) -> None:
    _gather_columns(source, output, handle, gate=gate)


@_all_gather_gated.register_fake
def _fake_all_gather_gated(source, gate, output, dependencies, handle):
    pass


@torch.library.custom_op("flare::start_all_gather", mutates_args=("output",))
def _start_all_gather(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                      handle: int, stream: int) -> None:
    _launch_auxiliary(
        source, output, handle, stream,
        lambda _owner, send, out: _gather_columns(send, out, handle),
    )


@_start_all_gather.register_fake
def _fake_start_all_gather(source, output, dependencies, handle, stream):
    pass


@torch.library.custom_op("flare::join_all_gather", mutates_args=("output",))
def _join_all_gather(source: torch.Tensor, output: torch.Tensor, dependencies: list[torch.Tensor],
                     dependency: torch.Tensor, stream: int) -> None:
    torch.cuda.current_stream(source.device).wait_stream(torch.cuda.ExternalStream(stream, device=source.device))


@_join_all_gather.register_fake
def _fake_join_all_gather(source, output, dependencies, dependency, stream):
    pass


@dataclass(frozen=True)
class PendingAllGather:
    source: torch.Tensor
    output: torch.Tensor
    dependencies: list[torch.Tensor]


class ConcurrentAllGather:
    """Overlap a prepared PCIe gather with local work, joining before channel reuse.

    The join retains the source through its asynchronous read and follows a local
    output dependency. A subsequent collective must read the joined output as a
    dependency, keeping communication serialized through compilation.
    """

    def __init__(self, gather, *, workspace, session, parallel_plans, send_buffer=None):
        from ignition.preparation.scratch import ScratchArena

        plans = tuple(parallel_plans)
        if gather.single:
            raise ValueError("concurrent column gather requires a prepared multi-rank channel")
        if not isinstance(workspace, ScratchArena) or not workspace.overlap or not plans:
            raise ValueError("concurrent column gather requires an overlap arena and local plans")
        self.gather = gather
        # The channel retains the send buffer for all captured replays.
        # Operations sharing it join before the next write.
        self.gather.concurrent_input = send_buffer
        self.stream = workspace.auxiliary_stream
        self.stream_handle = self.stream.cuda_stream
        required_sms = _collective_reserve_sms(gather.runtime)
        for plan in plans:
            workspace.register_parallel(gather.plan, plan, reserve_sms=required_sms)
        register_finalizer(session, self.validate_scratch)

    def validate_scratch(self):
        # PCIe gather scratch belongs to its persistent channel, outside the shared arena.
        if self.gather.plan.memory_requirements().scratch_nbytes:
            raise ValueError("concurrent column gather requires a plan without caller scratch")

    def functional(self, *, session):
        self.gather.functional(session=session)
        return self

    def start(self, source, *, dependencies=()):
        output = self.gather.output
        if output is None:
            shape, stride, dtype = self.gather.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        dependencies = [*self.gather.dependencies, *dependencies]
        _start_all_gather(source, output, dependencies, self.gather.handle, self.stream_handle)
        return PendingAllGather(source, output, dependencies)

    def finish(self, pending, dependency):
        _join_all_gather(pending.source, pending.output, pending.dependencies, dependency, self.stream_handle)
        return pending.output


@triton.jit
def _broadcast_pack(sources, send, OFFSETS: tl.constexpr, SIZES: tl.constexpr,
                    BOOLS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for binding in tl.static_range(len(SIZES)):
        value = tl.load(sources[binding] + index, index < SIZES[binding], other=0)
        if BOOLS[binding]:
            value = (value != 0).to(tl.uint8)
        tl.store(send + OFFSETS[binding] + index, value, index < SIZES[binding])


@triton.jit
def _broadcast_unpack(received, destinations, OFFSETS: tl.constexpr, SIZES: tl.constexpr,
                      BOOLS: tl.constexpr, ROW_BYTES: tl.constexpr, WORLD: tl.constexpr,
                      BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    for binding in tl.static_range(len(SIZES)):
        offset = OFFSETS[binding] + index
        # Every received row places rank zero before the other rank partitions.
        source = offset // ROW_BYTES * (ROW_BYTES * WORLD) + offset % ROW_BYTES
        value = tl.load(received + source, index < SIZES[binding], other=0)
        if BOOLS[binding]:
            value = (value != 0).to(tl.uint8)
        tl.store(destinations[binding] + index, value, index < SIZES[binding])


# Typed operands preserve bool consumers and storage aliases during compilation.
@torch.library.custom_op("flare::broadcast_pack", mutates_args=("send",))
def _broadcast_pack_call(sources: list[torch.Tensor], send: torch.Tensor, handle: int) -> None:
    operation = _OWNERS[handle]._pack
    operation.compiled[operation.grid](tuple(source.view(torch.uint8).view(-1) for source in sources), send)


@_broadcast_pack_call.register_fake
def _fake_broadcast_pack_call(sources, send, handle):
    pass


@torch.library.custom_op("flare::broadcast_unpack", mutates_args=("destinations",))
def _broadcast_unpack_call(received: torch.Tensor, destinations: list[torch.Tensor], handle: int,
                           group: int) -> None:
    operation = _OWNERS[handle]._unpacks[group]
    operation.compiled[operation.grid](received,
        tuple(destination.view(torch.uint8).view(-1) for destination in destinations))


@_broadcast_unpack_call.register_fake
def _fake_broadcast_unpack_call(received, destinations, handle, group):
    pass


class PreparedBroadcast:
    """Copy rank zero's tensor bytes through a serial all-gather channel.

    Integer decisions and floating-point payloads retain their exact bit patterns.
    The BF16 channel views transport bytes without floating-point arithmetic.
    Overlapping destination views are restored in tensor order.
    """

    def __init__(self, tensors, *, runtime, session, coordinator, name, buffers=None):
        self.single = runtime is None
        if self.single:
            return
        tensors = tuple(tensors)
        if not tensors or any(not tensor.is_contiguous() or tensor.device != tensors[0].device
                              for tensor in tensors):
            raise ValueError("broadcast requires contiguous tensors on one device")
        offsets, size = packed_broadcast_layout((tuple(tensor.shape), tensor.dtype) for tensor in tensors)
        columns = ((size + 15) // 16 * 8 if _roce(runtime)
                   else runtime.heads_per_rank * runtime.query_head_dim)
        rows = (size + 2 * columns - 1) // (2 * columns)

        def allocate(shape):
            return (torch.zeros(shape, dtype=torch.uint8, device=tensors[0].device) if buffers is None
                    else buffers.zeros(shape, torch.uint8))

        self.send = allocate((rows, columns * 2))
        self.received = allocate((rows, columns * 2 * runtime.world_size))
        self.gather = PreparedAllGather(self.send.view(torch.bfloat16), self.received.view(torch.bfloat16),
            runtime=runtime, session=session, coordinator=coordinator, name=name)

        self._tensors = tensors
        self._byte_views = tuple(tensor.view(torch.uint8).view(-1) for tensor in tensors)
        self._offsets = tuple(offsets)
        self._sizes = tuple(tensor.numel() * tensor.element_size() for tensor in tensors)
        self._bools = tuple(tensor.dtype == torch.bool for tensor in tensors)
        groups, group, ranges = [], [], []
        for index, tensor in enumerate(tensors):
            begin, size = tensor.data_ptr(), self._sizes[index]
            end = begin + size
            if size and any(begin < other_end and other_begin < end for other_begin, other_end in ranges):
                groups.append(tuple(group))
                group, ranges = [], []
            group.append(index)
            if size:
                ranges.append((begin, end))
        groups.append(tuple(group))
        self._unpack_groups = tuple(groups)
        self._row_bytes = columns * 2
        self._world = runtime.world_size
        register_finalizer(session, self.prepare)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def prepare(self):
        from ignition.preparation.triton import prepare_triton

        if self._byte_views is None:
            return
        options = dict(OFFSETS=self._offsets, SIZES=self._sizes, BOOLS=self._bools, BLOCK=256, num_warps=4)
        grid = (triton.cdiv(max(self._sizes), 256), 1, 1)
        self._pack = prepare_triton(_broadcast_pack, (self._byte_views, self.send), grid, **options)
        self._unpacks = tuple(prepare_triton(_broadcast_unpack,
            (self.received, tuple(self._byte_views[index] for index in group)),
            (triton.cdiv(max(self._sizes[index] for index in group), 256), 1, 1),
            OFFSETS=tuple(self._offsets[index] for index in group),
            SIZES=tuple(self._sizes[index] for index in group),
            BOOLS=tuple(self._bools[index] for index in group),
            ROW_BYTES=self._row_bytes, WORLD=self._world, BLOCK=256, num_warps=4)
            for group in self._unpack_groups)

    def functional(self, *, session):
        """Accept runtime payloads and allocate transport scratch in the forward."""
        if not self.single and not hasattr(self, "send_shape"):
            self.send_shape = tuple(self.send.shape)
            self.gather.functional(session=session)
            register_finalizer(session, self._release_buffers)
        return self

    def _release_buffers(self):
        self.send = self.received = self._tensors = self._byte_views = None
        self._pack.args = ()
        for operation in self._unpacks:
            operation.args = ()

    def __call__(self, tensors=None):
        if self.single:
            return
        tensors = self._tensors if tensors is None else tuple(tensors)
        send = self.send
        if send is None:
            send = torch.zeros(self.send_shape, dtype=torch.uint8, device=tensors[0].device)
        _broadcast_pack_call(list(tensors), send, self.handle)
        received = self.gather(send.view(torch.bfloat16)).view(torch.uint8)
        # Aliased destinations keep their field order across separate stream-ordered launches.
        # Disjoint fields share one launch, including the ordinary sampling payload.
        for index, group in enumerate(self._unpack_groups):
            _broadcast_unpack_call(received, [tensors[field] for field in group], self.handle, index)


class PreparedAllGather:
    """Gather contiguous column partitions through a caller-owned b12x channel.

    Each output row contains rank zero's columns, then rank one's, and so on.
    Operations sharing the channel must execute serially on every rank.
    Dependencies order storage writes before the collective publishes them to peers.
    """

    def __init__(self, source, output, *, runtime, session, coordinator, name, dependencies=(), has_gate=False):
        import torch.distributed as dist
        from b12x.comm import pcie

        self.runtime, self.output = runtime, output
        self.dependencies = list(dependencies)
        self.gated = False
        self.roce = False
        self.dma = False
        self.concurrent_input = None
        # Traced forwards test this flag, never the runtime: compile workers see a runtime that
        # owns RDMA or IPC resources only as a placeholder.
        self.single = runtime is None
        if runtime is None:
            if source.shape != output.shape or source.dtype != output.dtype:
                raise ValueError("a single-rank gather copies its source into a matching output")
            return
        self.dma = isinstance(runtime, pcie.DmaAllReduce)
        if self.dma:
            if (not runtime.should_all_gather(source)
                    or tuple(output.shape) != (runtime.world_size, *source.shape)
                    or output.dtype != source.dtype or output.device != source.device
                    or not output.is_contiguous()):
                raise ValueError("DMA all-gather requires contiguous aligned input within shard capacity "
                                 "and matching [world, *source] output")
            self.plan = pcie.plan(
                pcie.dma_query_from_metadata(runtime, shape=tuple(output.shape), dtype=output.dtype),
                runtime=runtime,
            )
            ranks = tuple(dist.get_process_group_ranks(runtime.group))
            declare(session, (self.plan.request(name=name,
                prepare_call=lambda state: PreparedCall(
                    run=lambda: state.run_all_gather(source, out=output),
                    output=output, owners=(runtime,)),
                collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
            self.handle = next(_HANDLES)
            _OWNERS[self.handle] = self
            return
        if (source.ndim != 2 or source.dtype not in (torch.bfloat16, torch.float32, torch.float8_e4m3fn)
                or output.dtype != source.dtype or not source.is_contiguous() or not output.is_contiguous()):
            raise ValueError("column gathers require contiguous matching BF16, FP32 or E4M3 matrices")
        self.roce = _roce(runtime)
        self.roce_pipelined_col = False
        if self.roce and source.shape[1] * source.element_size() % 16:
            raise ValueError("RoCE gathers require column partitions of whole 16-byte packs")
        transport_source = _gather_transport_view(source, roce=self.roce)
        transport_output = _gather_transport_view(output, roce=self.roce)
        if self.roce:
            local_bytes = transport_source.numel() * 2
            total_bytes = local_bytes * runtime.world_size
            row_bytes = transport_source.shape[1] * 2
            self.gated = bool(has_gate and _accepts_keyword(getattr(runtime, "all_gather", None), "gate"))
            use_pipelined = (
                not has_gate
                and total_bytes >= (1 << 20)
                and _accepts_keyword(getattr(runtime, "gather_shards", None), "col_row_bytes")
                and runtime.should_gather_shards(transport_source)
                and os.environ.get("FLARE_ROCE_ONESHOT_GATHER") != "1"
            )
            max_local = (runtime.pipe_bytes // runtime.world_size) if use_pipelined else runtime.max_gather_bytes
            if (transport_source.dtype != torch.bfloat16
                    or transport_output.shape != (source.shape[0], transport_source.shape[1] * runtime.world_size)
                    or not 0 < local_bytes <= max_local):
                raise ValueError("RoCE gathers require BF16, FP32 or E4M3 column partitions within the byte capacity")
            self.roce_pipelined_col = use_pipelined
            surface = "AllReduce.gather_shards" if use_pipelined else "AllReduce.all_gather"
            self.plan = _roce_plan(runtime, coordinator, surface)
            ranks = tuple(dist.get_process_group_ranks(runtime.group))
            one_gate = torch.ones((1,), dtype=torch.int32, device=source.device) if self.gated else None
            # Priming runs before the plan is published, so it launches the materialized gather directly.
            def prepare_gather(state):
                if use_pipelined:
                    return PreparedCall(
                        run=lambda: runtime._run_prepared_gather_shards(
                            transport_source, prepared=state, out=transport_output, col_row_bytes=row_bytes,
                        ),
                        output=output,
                        owners=(runtime, transport_source, transport_output),
                    )
                if one_gate is not None and _accepts_keyword(getattr(runtime, "run_prepared_all_gather", None), "gate"):
                    return PreparedCall(
                        run=lambda: runtime.run_prepared_all_gather(
                            transport_source, prepared=state, dim=-1, out=transport_output, gate=one_gate,
                        ),
                        output=output,
                        owners=(runtime, one_gate),
                    )
                return PreparedCall(
                    run=lambda: runtime.run_prepared_all_gather(
                        transport_source, prepared=state, dim=-1, out=transport_output,
                    ),
                    output=output,
                    owners=(runtime,),
                )

            declare(session, (self.plan.request(name=name,
                prepare_call=prepare_gather,
                collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
            self.handle = next(_HANDLES)
            _OWNERS[self.handle] = self
            return
        if (runtime.world_size < 2 or source.ndim != 2
                or source.dtype not in (torch.bfloat16, torch.float32, torch.float8_e4m3fn) or output.dtype != source.dtype
                or source.device != runtime.device or output.device != source.device
                or not source.is_contiguous() or not output.is_contiguous()
                or not 0 < source.shape[0] <= runtime.max_batch_size
                or transport_source.shape[1] != runtime.heads_per_rank * runtime.query_head_dim
                or output.shape != (source.shape[0], source.shape[1] * runtime.world_size)):
            raise ValueError("all-gather requires contiguous BF16, FP32 or E4M3 column partitions matching its collective "
                             "channel")
        self.runtime, self.output = runtime, output
        call = {"local_input": transport_source.view(source.shape[0], runtime.heads_per_rank, runtime.query_head_dim),
                "out": transport_output.view(output.shape[0], runtime.total_heads, runtime.query_head_dim)}
        if has_gate:
            call["has_gate"] = True
            self.gated = True
        query = pcie.query_from_runtime(runtime, surface="DcpAllToAll.all_gather_heads", call=call)
        self.plan = pcie.plan(query, runtime=runtime)
        ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
        one_gate = torch.ones((1,), dtype=torch.int32, device=source.device) if self.gated else None
        run_call = {k: v for k, v in call.items() if k != "has_gate"}
        prepare_call_kwargs = run_call if one_gate is None else {**run_call, "gate": one_gate}
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.run(**prepare_call_kwargs), output=output,
                                                    owners=(runtime,) if one_gate is None else (runtime, one_gate)),
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        """Allocate the gathered destination inside the traced forward."""
        if self.output is not None:
            self.output_layout = (tuple(self.output.shape), self.output.stride(), self.output.dtype)
            self.output = None
        self.dependencies = []
        return self

    def __call__(self, source, output=None, *, dependencies=(), gate=None):
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            output.copy_(source)
        elif self.gated and gate is not None:
            _all_gather_gated(source, gate, output, [*self.dependencies, *dependencies], self.handle)
        else:
            _all_gather(source, output, [*self.dependencies, *dependencies], self.handle)
        return output

    def run_eager(self, source, output=None):
        """Gather on the current stream from inside another eager operation."""
        if output is None:
            output = self.output
        if output is None:
            shape, stride, dtype = self.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        if self.single:
            output.copy_(source)
        else:
            _gather_columns(source, output, self.handle)
        return output


@torch.library.custom_op("flare::all_gather_varlen", mutates_args=("output",))
def _all_gather_varlen(source: torch.Tensor, counts: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    # Rank-local slicing stays inside the opaque call so every rank shares the compiled input layout.
    owner.runtime.all_gather_varlen(source[owner.local_rank], counts, out=output, plan=owner.plan)


@_all_gather_varlen.register_fake
def _fake_all_gather_varlen(source, counts, output, handle):
    pass


@torch.library.custom_op("flare::all_gather_varlen_from", mutates_args=("output",))
def _all_gather_varlen_from(source: torch.Tensor, counts: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    # The runtime copies a contribution held outside the output into this rank's row.
    owner.runtime.all_gather_varlen(source, counts, out=output, plan=owner.plan)


@_all_gather_varlen_from.register_fake
def _fake_all_gather_varlen_from(source, counts, output, handle):
    pass


class PreparedVarlenGather:
    """Gather byte prefixes of every rank's row of `output` [world, capacity] to every rank.

    Each rank writes its contribution into its own row in place; `counts` is a [world] int64 device
    tensor of each rank's bytes, a multiple of 16, holding the same values on every rank and free to
    change between replays. Row r then holds rank r's first counts[r] bytes on every rank; bytes
    past them keep their values. Operations sharing the runtime must execute serially on every rank.

    A call may instead pass `source`, this rank's contiguous 16-byte-aligned contribution held outside
    `output`, which the RoCEnante runtime copies into this rank's row. A forward compiled once for every
    rank then needs no rank-dependent row address.

    `runtime` is a RoCEnante runtime across hosts. On one host it is a PCIe all-gather runtime created by
    create_varlen_gather_runtime, which admits two or four ranks.
    """

    def __init__(self, output, counts, *, runtime, session, coordinator, name):
        import torch.distributed as dist

        roce = _roce(runtime)
        ranks = tuple(dist.get_process_group_ranks(runtime.group if roce else runtime.exchange_group))
        if (output.shape[0] != len(ranks) or not output.is_contiguous() or counts.shape != (len(ranks),)
                or counts.dtype != torch.int64 or output[0].numel() * output.element_size() % 16):
            raise ValueError("variable-length gathers require one contiguous 16-byte-multiple row per rank")
        self.runtime, self.output, self.counts = runtime, output, counts
        self.roce = roce
        # A rank's own row is its source, so the gather leaves it in place.
        self.local_rank = ranks.index(dist.get_rank())
        self.source = output[self.local_rank]
        if roce:
            self.plan = _roce_plan(runtime, coordinator, "AllReduce.all_gather_varlen")

            def prepare_call(state):
                return PreparedCall(
                    run=lambda: runtime.run_prepared_all_gather_varlen(self.source, counts, prepared=state, out=output),
                    output=output, owners=(runtime, self.source, counts, output))
        else:
            from b12x.comm import pcie

            query = pcie.query_from_runtime(runtime, surface="DcpAllToAll.all_gather_varlen",
                call={"out": output, "counts": counts, "bank_bytes": VARLEN_BANK_BYTES})
            self.plan = pcie.plan(query, runtime=runtime)

            def prepare_call(state):
                return PreparedCall(run=lambda: state.run(out=output, counts=counts),
                    output=output, owners=(runtime, counts, output))
        declare(session, (self.plan.request(name=name, prepare_call=prepare_call,
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        register_finalizer(session, self._release_examples)
        return self

    def _release_examples(self):
        self.source = self.counts = self.output = None

    def __call__(self, output=None, counts=None, *, source=None):
        output = self.output if output is None else output
        counts = self.counts if counts is None else counts
        if source is None:
            _all_gather_varlen(output, counts, output, self.handle)
        elif not self.roce:
            raise ValueError("a contribution held outside the output requires a RoCE runtime")
        else:
            _all_gather_varlen_from(source, counts, output, self.handle)
        return output

def readiness_barrier(device, *, runtime, session, coordinator, name):
    """Construct a prepared all-reduce barrier matching Helios readiness timing operands."""
    from ignition.components.readiness import PreparedReadinessWait

    if runtime is None:
        return None
    barrier_input, barrier_output = PreparedReadinessWait.barrier_operands(device)
    return PreparedAllReduce(barrier_input, barrier_output, runtime=runtime, session=session,
                             coordinator=coordinator, name=name)


def prepare_sampling_broadcast(sampler, *, runtime, session, coordinator, name, buffers=None):
    """Attach a PreparedBroadcast covering a core PreparedSampling instance's result tensors."""
    return sampler.attach_broadcast(PreparedBroadcast(
        sampler.broadcast_tensors, runtime=runtime, session=session,
        coordinator=coordinator, name=name, buffers=buffers))


# ---------------------------------------------------------------------------
# Ordered synchronous / auxiliary-stream collectives with per-op CUDA events
# ---------------------------------------------------------------------------

_EVENTS = weakref.WeakValueDictionary()
_EVENT_HANDLES = itertools.count()


class StreamEventSlot:
    """Lazily created persistent CUDA event whose ``.handle`` is rebound per rank by AOT."""

    def __init__(self):
        self.event = None
        self.handle = next(_EVENT_HANDLES)
        _EVENTS[self.handle] = self

    def get(self):
        if self.event is None:
            self.event = torch.cuda.Event()
        return self.event


class GatherSliceOp:
    """Registry wrapper pairing a PreparedGatherShards with reshaped BF16 slice geometry."""

    def __init__(self, gather: PreparedGatherShards, src_shape: tuple[int, ...], dst_shape: tuple[int, ...]):
        self.gather = gather
        self.src_shape = src_shape
        self.dst_shape = dst_shape
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self


def _exec_ordered_gather(owner, source: torch.Tensor, output: torch.Tensor,
                         row_start: int, row_end: int, col_row_bytes: int) -> None:
    dst = output if row_end < 0 else output[row_start:row_end]
    if isinstance(owner, GatherSliceOp):
        src = source.view(torch.bfloat16).reshape(owner.src_shape)
        dst = dst.view(torch.bfloat16).reshape(owner.dst_shape)
        g = owner.gather
    else:
        src = source
        g = owner
    if g.single:
        dst.copy_(src)
    elif g.pcie:
        if col_row_bytes:
            raise ValueError("2D col_row_bytes gather is only supported on RoCE runtimes")
        g.runtime.all_gather(src, out=dst.view(g.runtime.world_size, *src.shape), plan=g.plan)
    elif col_row_bytes:
        g.runtime.gather_shards(src, out=dst, plan=g.plan, col_row_bytes=col_row_bytes)
    else:
        g.runtime.gather_shards(src, out=dst, plan=g.plan)


@torch.library.custom_op("flare::order_barrier", mutates_args=("anchor",))
def order_barrier(anchor: torch.Tensor, dependencies: list[torch.Tensor]) -> None:
    pass


@order_barrier.register_fake
def _fake_order_barrier(anchor, dependencies):
    pass


@torch.library.custom_op("flare::stream_event_wait", mutates_args=("outputs",))
def stream_event_wait(outputs: list[torch.Tensor], dependencies: list[torch.Tensor], ev_handle: int) -> None:
    """Wait on the main stream for an auxiliary-stream completion event."""
    torch.cuda.current_stream(outputs[0].device).wait_event(_EVENTS[ev_handle].get())


@stream_event_wait.register_fake
def _fake_stream_event_wait(outputs, dependencies, ev_handle):
    pass


@torch.library.custom_op("flare::ordered_gather_shards", mutates_args=("output", "channel_token"))
def ordered_gather_shards(source: torch.Tensor, output: torch.Tensor, channel_token: torch.Tensor,
                          dependencies: list[torch.Tensor], row_start: int, row_end: int,
                          handle: int, col_row_bytes: int) -> None:
    _exec_ordered_gather(_OWNERS[handle], source, output, row_start, row_end, col_row_bytes)


@ordered_gather_shards.register_fake
def _fake_ordered_gather_shards(source, output, channel_token, dependencies,
                                row_start, row_end, handle, col_row_bytes):
    pass


@torch.library.custom_op("flare::ordered_reduce_scatter", mutates_args=("output", "channel_token"))
def ordered_reduce_scatter(source: torch.Tensor, output: torch.Tensor, channel_token: torch.Tensor,
                           dependencies: list[torch.Tensor], handle: int) -> None:
    op = _OWNERS[handle]
    if op.single:
        output.copy_(source)
    else:
        op.runtime.reduce_scatter(source, out=output, plan=op.plan)


@ordered_reduce_scatter.register_fake
def _fake_ordered_reduce_scatter(source, output, channel_token, dependencies, handle):
    pass


@torch.library.custom_op("flare::dma_gather_enqueue", mutates_args=("output", "channel_token"))
def dma_gather_enqueue(source: torch.Tensor, output: torch.Tensor, channel_token: torch.Tensor,
                       dependencies: list[torch.Tensor], row_start: int, row_end: int,
                       handle: int, stream: int, handoff_ev: int, done_ev: int,
                       col_row_bytes: int) -> None:
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream, device=source.device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    with torch.cuda.stream(aux):
        _exec_ordered_gather(_OWNERS[handle], source, output, row_start, row_end, col_row_bytes)
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@dma_gather_enqueue.register_fake
def _fake_dma_gather_enqueue(source, output, channel_token, dependencies, row_start, row_end,
                             handle, stream, handoff_ev, done_ev, col_row_bytes):
    pass


@torch.library.custom_op("flare::dma_reduce_enqueue", mutates_args=("output", "channel_token"))
def dma_reduce_enqueue(source: torch.Tensor, output: torch.Tensor, channel_token: torch.Tensor,
                       dependencies: list[torch.Tensor], handle: int, stream: int,
                       handoff_ev: int, done_ev: int) -> None:
    main = torch.cuda.current_stream(source.device)
    aux = torch.cuda.ExternalStream(stream, device=source.device)
    if handoff_ev >= 0:
        ev = _EVENTS[handoff_ev].get()
        ev.record(main)
        aux.wait_event(ev)
    op = _OWNERS[handle]
    with torch.cuda.stream(aux):
        if op.single:
            output.copy_(source)
        else:
            op.runtime.reduce_scatter(source, out=output, plan=op.plan)
        if done_ev >= 0:
            _EVENTS[done_ev].get().record(aux)


@dma_reduce_enqueue.register_fake
def _fake_dma_reduce_enqueue(source, output, channel_token, dependencies, handle, stream,
                             handoff_ev, done_ev):
    pass


class AsyncOrderedCollective:
    """Ordered asynchronous gather or reduce-scatter on an auxiliary CUDA stream.

    Mutates a shared ``channel_token`` to enforce identical collective order across TP ranks,
    records an atomic main->aux handoff event inside enqueue, and waits on its own per-op
    completion event rather than ``wait_stream(aux)``.
    """

    def __init__(self, op, *, kind: str, stream_handle: int, handoff_ev: StreamEventSlot):
        self.op = op
        self.kind = kind
        self.stream_handle = stream_handle
        self.handoff_ev = handoff_ev
        self.done_ev = StreamEventSlot()

    def functional(self, *, session):
        self.op.functional(session=session)
        return self

    def start(self, source: torch.Tensor, channel_token: torch.Tensor, *, dependencies=()):
        if getattr(self.op, "output", None) is not None:
            output = self.op.output
        else:
            shape, stride, dtype = self.op.output_layout
            output = torch.empty_strided(shape, stride, dtype=dtype, device=source.device)
        deps = [source, *dependencies]
        if self.kind == "gather":
            dma_gather_enqueue(source, output, channel_token, deps, 0, -1, self.op.handle,
                               self.stream_handle, self.handoff_ev.handle, self.done_ev.handle, 0)
        else:
            dma_reduce_enqueue(source, output, channel_token, deps, self.op.handle,
                               self.stream_handle, self.handoff_ev.handle, self.done_ev.handle)
        return (source, output)

    def finish(self, pending, dependency):
        source, output = pending
        stream_event_wait([output], [source, dependency], self.done_ev.handle)
        return output
