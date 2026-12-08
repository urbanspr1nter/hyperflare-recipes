# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Combine context-parallel attention across hosts by log-sum-exp, over RoCE collectives.

Under decode context parallelism every rank attends all heads over its share of the
context and keeps its own head shard of the combined result. Ranks on one host
exchange shards through b12x's PCIe reduce-scatter. Ranks on separate hosts use one of
two exchanges.

Packs: every rank packs, per row, the partial outputs and natural-log LSEs of every
other rank's head shard, in rank order without their own, and all-gathers the packs.
Each rank then merges its own shard from its local partial and the block each peer
packed for it. A pack row holds (W - 1) * H/W * D BF16 partial values, then
(W - 1) * H/W FP32 LSEs stored as BF16 pairs, then zeros up to a whole number of
16-byte transport packs. Every rank receives every pack, W - 1 times the bytes it reads.

Weighted sums: the ranks all-gather their LSEs alone, each weights its partials by its
share of every head's combined mass, and a reduce-scatter over the heads sums the
weighted partials and leaves each rank its own shard. A rank receives only its shard.
The weighted partials cross as FP32 and round to BF16 once, after the sum, as a pack
merge does. Rows reduce in parts of at most half of the runtime's one-shot
capacity: parts of more than half the capacity cost three times as much a row at
sixteen ranks, and a reduce-scatter beyond the capacity takes the pipelined path at
about a hundred times.
"""

import os

import torch
import triton
import triton.language as tl


def pack_width(world, heads, head_dim):
    """BF16 elements in one row's pack of `heads` total heads, padded to whole 16-byte transport packs."""
    elements = (world - 1) * (heads // world) * (head_dim + 2)
    return -(-elements // 8) * 8


@triton.jit
def _pack(Partial, Lse, Send, SendLse, Rank, send_stride, send_lse_stride, WORLD: tl.constexpr,
          LOCAL: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    head = tl.program_id(2)
    rank = tl.load(Rank).to(tl.int32)
    # Blocks follow rank order and skip this rank's own shard.
    target = block + (block >= rank).to(tl.int32)
    source = row * WORLD * LOCAL + target * LOCAL + head
    columns = tl.arange(0, DIM)
    tl.store(Send + row * send_stride + (block * LOCAL + head) * DIM + columns,
             tl.load(Partial + source * DIM + columns))
    tl.store(SendLse + row * send_lse_stride + block * LOCAL + head, tl.load(Lse + source))


@triton.jit
def _merge(Received, ReceivedLse, Partial, Lse, Output, Rank, received_stride, received_lse_stride, pack_stride,
           pack_lse_stride, WORLD: tl.constexpr, LOCAL: tl.constexpr, DIM: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    rank = tl.load(Rank).to(tl.int32)
    columns = tl.arange(0, DIM)
    own = row * WORLD * LOCAL + rank * LOCAL + head
    own_lse = tl.load(Lse + own)
    # Each contributor's LSE for this head: this rank's own, else the block that peer packed for it.
    largest = own_lse
    for source in tl.static_range(WORLD):
        block = rank - (rank > source).to(tl.int32)
        lse = tl.load(ReceivedLse + row * received_lse_stride + source * pack_lse_stride + block * LOCAL + head,
                      mask=source != rank, other=-float("inf"))
        largest = tl.maximum(largest, lse)
    # A head no rank attended anything for combines to zero.
    base = tl.where(largest > -float("inf"), largest, 0.0)
    weight = tl.exp(own_lse - base)
    total = weight
    combined = tl.where(weight > 0, weight * tl.load(Partial + own * DIM + columns).to(tl.float32), 0.0)
    for source in tl.static_range(WORLD):
        block = rank - (rank > source).to(tl.int32)
        peer = source != rank
        lse = tl.load(ReceivedLse + row * received_lse_stride + source * pack_lse_stride + block * LOCAL + head,
                      mask=peer, other=-float("inf"))
        weight = tl.exp(lse - base)
        values = tl.load(Received + row * received_stride + source * pack_stride + (block * LOCAL + head) * DIM
                         + columns, mask=(columns < DIM) & peer, other=0.0)
        total += weight
        combined += tl.where(weight > 0, weight * values.to(tl.float32), 0.0)
    result = tl.where(total > 0, combined / total, 0.0)
    tl.store(Output + (row * LOCAL + head) * DIM + columns, result.to(Output.dtype.element_ty))


def _launch(kernel, grid, args, **meta):
    from torch.fx.experimental.proxy_tensor import get_proxy_mode

    if torch.compiler.is_compiling() or get_proxy_mode() is not None:
        torch.library.wrap_triton(kernel)[grid](*args, **meta)
    else:
        kernel[grid](*args, **meta)


def _lse_view(packs, world, heads, head_dim):
    """FP32 view of the LSE tails of [rows, packs * width] BF16 packs; row and pack strides in FP32 units."""
    values = (world - 1) * (heads // world) * head_dim
    return packs.view(torch.float32)[:, values // 2:]


def pack(partial, lse, send, rank, world):
    """Write every other rank's head shard of `partial` [rows, H, D] and `lse` [rows, H] into `send` [rows, width].

    `rank` is this rank as a one-element device tensor, so compiled forwards serve every rank.
    """
    rows, heads, dim = partial.shape
    send_lse = _lse_view(send, world, heads, dim)
    _launch(_pack, (rows, world - 1, heads // world), (partial, lse, send, send_lse, rank, send.stride(0),
            send.stride(0) // 2), WORLD=world, LOCAL=heads // world, DIM=dim, num_warps=4)


def merge(received, partial, lse, output, rank, world):
    """Combine this rank's head shard into `output` [rows, H/W, D] from its own partial and the gathered packs."""
    rows, heads, dim = partial.shape
    width = pack_width(world, heads, dim)
    received_lse = _lse_view(received, world, heads, dim)
    _launch(_merge, (rows, heads // world), (received, received_lse, partial, lse, output, rank,
            received.stride(0), received.stride(0) // 2, width, width // 2), WORLD=world, LOCAL=heads // world,
            DIM=dim, num_warps=4)


def shares(lse, every):
    """This rank's share of each head's combined mass, [rows, H] FP32.

    `lse` [rows, H] is this rank's natural-log LSE and `every` [rows, W, H] every rank's, its own
    included. A head no rank attended anything for has no mass, and every rank's share of it is zero.
    """
    largest = every.amax(dim=1)
    base = torch.where(largest > -torch.inf, largest, torch.zeros_like(largest))
    total = torch.exp(every - base.unsqueeze(1)).sum(dim=1)
    return torch.where(total > 0, torch.exp(lse - base) / total, torch.zeros_like(total))


def weigh(partial, share):
    """`partial` [rows, H, D] weighted by `share` [rows, H], head-major: [H * rows, D] FP32."""
    rows, heads, dim = partial.shape
    share = share.unsqueeze(-1)
    weighted = torch.where(share > 0, partial.to(torch.float32) * share, torch.zeros_like(share))
    return weighted.transpose(0, 1).contiguous().view(heads * rows, dim)


def sum_rows(runtime, heads, dim):
    """Rows whose weighted FP32 partials one reduce-scatter sums within channel capacity."""
    if os.environ.get("FLARE_ROCE_LEGACY_LSE_SUM_ROWS") == "1" or not getattr(runtime, "pipe_bytes", 0):
        return max(1, runtime.max_size // 2 // (heads * dim * 4))
    return max(1, runtime.pipe_bytes // (heads * dim * 4))


def remote_exchange(runtime, rank, rows, heads, dim, buffer):
    """Arguments selecting the exchange PreparedLseReduceScatter uses across hosts for `rows` rows.

    `buffer(name, shape, dtype)` returns declaration storage of that shape. Weighted sums apply while
    the runtime's reduce-scatter accepts one part of them, and packs otherwise.
    """
    from hyperflare_recipes.components.collectives import PreparedReduceScatter

    world = runtime.world_size
    weighted = buffer("lse_weighted", (heads * rows, dim), torch.float32)
    shard = buffer("lse_shard", (heads // world * rows, dim), torch.float32)
    part = min(rows, sum_rows(runtime, heads, dim))
    if PreparedReduceScatter.fits(runtime, weighted[:heads * part], shard[:heads // world * part], fp32=True):
        return dict(sums=(buffer("lse_every", (rows, world * heads), torch.float32), weighted, shard))
    width = pack_width(world, heads, dim)
    return dict(rank=rank, staging=(buffer("lse_send", (rows, width), torch.bfloat16),
                                    buffer("lse_received", (rows, world * width), torch.bfloat16)))


def create_head_exchange(
    group,
    device,
    *,
    max_rows,
    heads,
    head_dim,
    query_head_dim=None,
    ipc=None,
    threads=None,
    block_limit=None,
):
    """Allocate b12x staging for all-gathering head shards and LSE-combining partial attention.

    Queries may be wider than the combined values: latent attention gathers absorbed queries of
    `query_head_dim` and combines `head_dim` outputs.
    """
    import torch.distributed as dist
    from b12x.comm.pcie import DcpAllToAll

    world_size = dist.get_world_size(group)
    query_head_dim = head_dim if query_head_dim is None else query_head_dim
    if world_size < 2 or max_rows <= 0 or heads % world_size or head_dim % 8 or query_head_dim % 8:
        raise ValueError("head exchanges require multiple equal head shards and positive capacity")
    return DcpAllToAll.from_exchange_group(
        exchange_group=group,
        device=device,
        max_batch_size=max_rows,
        total_heads=heads,
        head_dim=head_dim,
        query_head_dim=query_head_dim,
        stream_affine=False,
        ipc=ipc,
        threads=threads,
        block_limit=block_limit,
    )


import itertools as _itertools
import weakref as _weakref

_OWNERS = _weakref.WeakValueDictionary()
_HANDLES = _itertools.count(1)


@torch.library.custom_op("flare::pcie_lse_reduce_scatter", mutates_args=("output",))
def _lse_reduce_scatter(partial: torch.Tensor, lse: torch.Tensor, output: torch.Tensor, handle: int) -> None:
    owner = _OWNERS[handle]
    owner.runtime.lse_reduce_scatter(partial, lse, out=output, plan=owner.plan, is_lse_base_on_e=True)


@_lse_reduce_scatter.register_fake
def _fake_lse_reduce_scatter(partial, lse, output, handle):
    pass


class PreparedLseReduceScatter:
    """Combine every rank's partial attention by natural-log LSE and keep this rank's heads.

    Partial outputs are [rows, heads, dim] over all heads with FP32 [rows, heads] LSE;
    the output holds this rank's contiguous head shard. Operations sharing the
    channel must execute serially on every rank. Over RoCEnante, ranks all-gather
    the shards each peer keeps through `staging` (send [rows, width] and received
    [rows, W * width] BF16, from head_exchange.pack_width) and merge locally;
    `rank` is this rank as a one-element device tensor. With `sums` instead (every
    rank's LSE [rows, W * heads], the weighted partials [heads * rows, dim] and this
    rank's shard of their sum [heads / W * rows, dim], all FP32), ranks gather the
    LSEs alone and reduce-scatter weighted partials over the heads.
    """

    def __init__(self, partial, lse, output, *, runtime, session, coordinator, name, staging=None, rank=None,
                 sums=None, threads=None, block_limit=None):
        import torch.distributed as dist
        from b12x.comm import pcie
        from b12x.preparation import CollectiveRequirement, PreparedCall
        from hyperflare_recipes.components.collectives import PreparedAllGather, PreparedReduceScatter, _roce
        from ignition.preparation.tuning import declare

        rows = partial.shape[0]
        self.roce = _roce(runtime)
        self.sums = self.roce and sums is not None
        if self.sums:
            heads, dim = partial.shape[1:]
            world = runtime.world_size
            every, weighted, shard = sums
            if (heads % world or partial.dtype != torch.bfloat16
                    or lse.shape != (rows, heads) or lse.dtype != torch.float32
                    or output.shape != (rows, heads // world, dim) or output.dtype != torch.bfloat16
                    or every.shape != (rows, world * heads) or every.dtype != torch.float32
                    or weighted.shape != (heads * rows, dim) or weighted.dtype != torch.float32
                    or shard.shape != (heads // world * rows, dim) or shard.dtype != torch.float32):
                raise ValueError("RoCE weighted head sums require BF16 partials, FP32 LSE and head-major FP32 sums")
            self.output, self.world = output, world
            self.gather = PreparedAllGather(lse, every, runtime=runtime, session=session,
                                            coordinator=coordinator, name=f"{name}.lse")
            step, local = sum_rows(runtime, heads, dim), heads // world
            self.bounds = [(begin, min(begin + step, rows)) for begin in range(0, rows, step)]
            # One prepared reduction per part: a prepared collective runs once in a captured graph.
            self.reduces = [PreparedReduceScatter(weighted[heads * begin:heads * end], shard[local * begin:local * end],
                                                  runtime=runtime, session=session, coordinator=coordinator,
                                                  name=f"{name}.shards{begin}")
                            for begin, end in self.bounds]
            return
        if self.roce:
            heads, dim = partial.shape[1:]
            world = runtime.world_size
            width = pack_width(world, heads, dim)
            send, received = (None, None) if staging is None else staging
            if (rank is None or send is None or heads % world or partial.dtype != torch.bfloat16
                    or lse.shape != (rows, heads) or lse.dtype != torch.float32
                    or output.shape != (rows, heads // world, dim) or output.dtype != torch.bfloat16
                    or send.shape[1:] != (width,) or received.shape[1:] != (world * width,)
                    or min(send.shape[0], received.shape[0]) < rows):
                raise ValueError("RoCE head combination requires BF16 partials, FP32 LSE, staging and the rank")
            self.output, self.rank, self.world = output, rank, world
            self.send, self.received = send[:rows], received[:rows]
            self.gather = PreparedAllGather(self.send, self.received, runtime=runtime, session=session,
                                            coordinator=coordinator, name=f"{name}.gather")
            return
        # Partials and outputs have the channel's value width, which a latent query may exceed.
        if (partial.shape != (rows, runtime.total_heads, runtime.head_dim) or partial.dtype != torch.bfloat16
                or lse.shape != (rows, runtime.total_heads) or lse.dtype != torch.float32
                or output.shape != (rows, runtime.heads_per_rank, runtime.head_dim)
                or output.dtype != torch.bfloat16 or not 0 < rows <= runtime.max_batch_size):
            raise ValueError("LSE reduce-scatter requires BF16 partials, FP32 LSE and a head shard of its channel")
        self.runtime, self.output = runtime, output
        call = {"partial_output": partial, "partial_lse": lse, "out": output, "is_lse_base_on_e": True}
        geometry = {key: value for key, value in (("threads", threads), ("block_limit", block_limit))
                    if value is not None}
        query = pcie.query_from_runtime(runtime, surface="DcpAllToAll.lse_reduce_scatter", call={**call, **geometry})
        self.plan = pcie.plan(query, runtime=runtime)
        ranks = tuple(dist.get_process_group_ranks(runtime.exchange_group))
        declare(session, (self.plan.request(name=name,
            prepare_call=lambda state: PreparedCall(run=lambda: state.run(**call), output=output,
                                                    owners=(runtime, partial, lse, output)),
            collective=CollectiveRequirement(key=name, ranks=ranks)),), coordinator=coordinator)
        self.handle = next(_HANDLES)
        _OWNERS[self.handle] = self

    def functional(self, *, session):
        self.output_layout = tuple(self.output.shape), tuple(self.output.stride()), self.output.dtype
        self.output = None
        if self.sums:
            self.gather.functional(session=session)
            for reduce in self.reduces:
                reduce.functional(session=session)
        elif self.roce:
            self.send_layout = tuple(self.send.shape), self.send.dtype
            self.send = self.received = None
            self.gather.functional(session=session)
        return self

    def __call__(self, partial, lse):
        output = self.output
        if output is None:
            output = torch.empty_strided(self.output_layout[0], self.output_layout[1], dtype=self.output_layout[2], device=partial.device)
        if self.sums:
            rows, heads, dim = partial.shape
            share = shares(lse, self.gather(lse).view(rows, self.world, heads))
            for (begin, end), reduce in zip(self.bounds, self.reduces):
                shard = reduce(weigh(partial[begin:end], share[begin:end]))
                output[begin:end].copy_(shard.view(heads // self.world, end - begin, dim).transpose(0, 1))
            return output
        if self.roce:
            send = self.send
            if send is None:
                send = torch.zeros(self.send_layout[0], dtype=self.send_layout[1], device=partial.device)
            pack(partial, lse, send, self.rank, self.world)
            received = self.gather(send)
            merge(received, partial, lse, output, self.rank, self.world)
            return output
        _lse_reduce_scatter(partial, lse, output, self.handle)
        return output
