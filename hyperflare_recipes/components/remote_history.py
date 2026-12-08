# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gather one request's interleaved history from context ranks on separate hosts.

Context ranks own interleaved positions: global position t is local record t // W of rank t % W.
A sparse prefill layer reads the records and index keys of every rank. Ranks on one host copy them
through CUDA IPC (interleaved_history, planar_index_history). Ranks on separate hosts pack their
local history with those modules' pack kernels and gather it as columns: row l of the gathered
records holds local record l of every rank in rank order, which is global positions l * W through
l * W + W - 1, so the gathered rows are the history in position order.

The gather runs in chunks of rows (collectives.PreparedChunkedAllGather). A gate per chunk skips, on
every rank alike, the chunks past the request's visible history, so a call exchanges the visible
history and no more, whatever context the graph was prepared for. Every chunk of the prepared context
is a launch in every prefill graph, so the chunks hold CHUNK_SCALE times the rows that cost least.
"""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components import interleaved_history, planar_index_history
from hyperflare_recipes.components.collectives import ConcurrentChunkedGatedAllGather, PreparedChunkedAllGather
from hyperflare_recipes.components.planar_index_history import PAGE_BYTES, PAGE_WORDS

# Records of one planar index page and of the model page whose keys two index pages hold.
INDEX_PAGE = 64
MODEL_PAGE = 128
FP8 = torch.float8_e4m3fn
# Rows of a history chunk, in chunks of least cost a row: halves CUDA graph nodes on 2-switch paced RoCE.
CHUNK_SCALE = 8


def chunk_gates(end, bounds, positions):
    """int32 [chunks]: one where a chunk of gathered rows holds any of the first `end` positions.

    `bounds` are the chunks' row ranges, equal in rows but for the last, and `positions` the global
    positions one gathered row holds.
    """
    first = torch.arange(len(bounds), dtype=torch.int64, device=end.device) * (bounds[0][1] * positions)
    return (end > first).to(torch.int32)


@triton.jit
def _interleave_index_pages_kernel(
    Gathered,
    Output,
    End,
    TOTAL_PAGES: tl.constexpr,
    PAGES: tl.constexpr,
    WORLD: tl.constexpr,
    EACH: tl.constexpr,
    HAS_END: tl.constexpr,
):
    if HAS_END:
        end_pos = tl.load(End).to(tl.int64)
        visible = tl.minimum((end_pos + 63) // 64, TOTAL_PAGES)
    else:
        visible = TOTAL_PAGES
    pid = tl.program_id(0).to(tl.int64)
    grid = tl.num_programs(0).to(tl.int64)
    e = tl.arange(0, EACH)[:, None]
    k = tl.arange(0, 32)[None, :]
    e1 = tl.arange(0, EACH)
    gp = pid
    while gp < visible:
        row = gp // (PAGES * WORLD)
        rem = gp - row * (PAGES * WORLD)
        p = rem // WORLD
        g_sub = rem - p * WORLD
        dst_page = Output + gp * 2112
        rec_in = g_sub * EACH + e
        rec_in1 = g_sub * EACH + e1
        for r in range(WORLD):
            src_page = Gathered + ((row * WORLD + r) * PAGES + p) * 2112
            keys = tl.load(src_page + rec_in * 32 + k)
            tl.store(dst_page + (e * WORLD + r) * 32 + k, keys)
            scales = tl.load(src_page + 2048 + rec_in1)
            tl.store(dst_page + 2048 + (e1 * WORLD + r), scales)
        gp += grid


def interleave_index_pages(gathered, output, world, end=None):
    """Reorder [rows, world, pages * PAGE_BYTES] rank-local planar pages into global planar pages.

    Local record l of rank r is global position l * world + r, so the 64 records of a local page spread
    over `world` consecutive global pages, 64 / world records in each. Records past a rank's visible
    history carry unspecified bytes to positions past the request's. When `end` is provided on CUDA,
    only the global pages covering `[0, end)` are written.
    """
    rows, pages = gathered.shape[0], gathered.shape[2] // PAGE_BYTES
    each, keys = INDEX_PAGE // world, INDEX_PAGE * 32
    if gathered.is_cuda and output.is_cuda and gathered.is_contiguous() and output.is_contiguous():
        total_pages = rows * pages * world
        grid = (min(1024, total_pages),)
        end_arg = output.view(torch.int64)[:1] if end is None else end
        torch.library.wrap_triton(_interleave_index_pages_kernel)[grid](
            gathered.view(torch.int32),
            output.view(torch.int32),
            end_arg,
            TOTAL_PAGES=total_pages,
            PAGES=pages,
            WORLD=world,
            EACH=each,
            HAS_END=end is not None,
            num_warps=4,
        )
        return
    local = gathered.view(torch.int32).view(rows, world, pages, PAGE_WORDS)
    merged = output.view(torch.int32).view(rows, pages, world, PAGE_WORDS)
    merged[..., :keys].view(rows, pages, world, each, world, 32).copy_(
        local[..., :keys].view(rows, world, pages, world, each, 32).permute(0, 2, 3, 4, 1, 5))
    merged[..., keys:].view(rows, pages, world, each, world).copy_(
        local[..., keys:].view(rows, world, pages, world, each).permute(0, 2, 3, 4, 1))


def _signals(device):
    # The pack kernels proceed on a zero completion signal and write a ready signal. On one host
    # collectives carry them; here the gather that reads the packed history orders it.
    return (torch.zeros((1, 8), dtype=torch.bfloat16, device=device),
            torch.empty((1, 8), dtype=torch.bfloat16, device=device))


def _validate(table, end, rank, stage):
    if stage.dtype != torch.uint8 or stage.ndim != 2 or not stage.is_contiguous():
        raise ValueError("remote history requires a contiguous uint8 stage of this rank's packed rows")
    if (table.ndim != 1 or table.dtype != torch.int32 or end.shape != (1,) or end.dtype != torch.int64
            or rank.shape != (1,) or rank.dtype != torch.int64):
        raise ValueError("remote history requires an int32 page table and int64 addressing")


class PreparedRemoteHistory:
    """Every rank's records of one request's visible history, gathered across hosts in position order.

    `cache` is this rank's paged records [pages, page records, width] and `table` the request's page
    table. `stage` [local records, width] uint8 declares this rank's packed history and `records`
    [positions, width] the gathered history of every rank, both for the whole prepared context.
    The result has `records`' layout: row t is the record of global position t.
    """

    def __init__(self, cache, table, end, rank, stage, records, *, runtime, session, coordinator, name):
        if cache.ndim != 3 or cache.dtype not in (torch.uint8, FP8):
            raise ValueError("remote history requires paged uint8 or E4M3 records")
        _, self.page, self.width = cache.shape
        self.world = runtime.world_size
        _validate(table, end, rank, stage)
        if (self.width % 16 or stage.shape != (table.numel() * self.page, self.width)
                or records.shape != (stage.shape[0] * self.world, self.width) or not records.is_contiguous()):
            raise ValueError("remote history requires 16-byte-multiple records for every position of the page table")
        self.cache, self.rank, self.session = cache, rank, session
        self.local = stage.shape[0]
        self.gather = PreparedChunkedAllGather(stage.view(FP8), records.view(FP8).view(self.local, -1),
            runtime=runtime, session=session, coordinator=coordinator, name=name, has_gate=True, scale=CHUNK_SCALE)
        self.concurrent = None

    def enable_concurrent(self, *, workspace, session, parallel_plans):
        self.concurrent = ConcurrentChunkedGatedAllGather(
            self.gather, workspace=workspace, session=session, parallel_plans=parallel_plans
        )
        return self

    def functional(self):
        self.gather.functional(session=self.session)
        self.session = None
        return self

    def _pack_stage(self, table, end):
        device, words = self.cache.device, self.width // 4
        completed, ready = _signals(device)
        stage = torch.empty((self.local, self.width), dtype=torch.uint8, device=device)
        torch.library.wrap_triton(interleaved_history._pack)[(min(1024, triton.cdiv(self.local, 4)),)](
            self.cache.view(torch.int32), table, end, self.rank, completed, stage.view(torch.int32), ready,
            COLUMNS=table.numel(), CACHE_PAGES=self.cache.shape[0], PAGE=self.page, WORLD=self.world,
            MAXIMUM=self.local * self.world, WORDS=words, BLOCK=triton.next_power_of_2(words), num_warps=4)
        return stage

    def start(self, table, end, *, dependencies=()):
        if self.concurrent is None:
            raise ValueError("remote history concurrency was not enabled")
        stage = self._pack_stage(table, end)
        gates = chunk_gates(end, self.gather.bounds, self.world)
        return self.concurrent.start(stage.view(FP8), gates, dependencies=dependencies)

    def finish(self, pending, dependency):
        gathered = self.concurrent.finish(pending, dependency)
        return gathered.view(self.cache.dtype).view(-1, self.width)

    def __call__(self, table, end):
        stage = self._pack_stage(table, end)
        gathered = self.gather(stage.view(FP8), gates=chunk_gates(end, self.gather.bounds, self.world))
        return gathered.view(self.cache.dtype).view(-1, self.width)


class PreparedRemoteIndexHistory:
    """Every rank's index keys and scales of one request's visible history, as global planar pages.

    `cache` is this rank's planar index pages, two per model page of `table`. `stage`
    [local pages, PAGE_BYTES] uint8 declares this rank's packed pages and `gathered`
    [local pages, world * PAGE_BYTES] uint8 every rank's, both for the whole prepared context.
    The result has the layout of `output`, as planar_index_history produces it: page g holds global
    positions from 64 g on.
    """

    def __init__(self, cache, table, end, rank, stage, gathered, output, *, runtime, session, coordinator, name):
        if (cache.ndim != 2 or output.ndim != 2 or cache.shape[1] != PAGE_BYTES or output.shape[1] != PAGE_BYTES
                or cache.shape[0] % 2 or any(value.dtype != torch.uint8 for value in (cache, output))):
            raise ValueError("remote index history requires uint8 planar pages of 64 keys and scales")
        _validate(table, end, rank, stage)
        self.pages = stage.shape[0]
        self.world = runtime.world_size
        if (INDEX_PAGE % self.world or stage.shape != (table.numel() * MODEL_PAGE // INDEX_PAGE, PAGE_BYTES)
                or output.shape[0] != self.pages * self.world
                or gathered.shape != (self.pages, self.world * PAGE_BYTES) or gathered.dtype != torch.uint8
                or not gathered.is_contiguous()):
            raise ValueError("remote index history requires whole planar pages covering every rank's context")
        self.cache, self.rank, self.session = cache, rank, session
        self.capacity = table.numel() * MODEL_PAGE
        self.output_shape = tuple(output.shape)
        self.gather = PreparedChunkedAllGather(stage.view(FP8), gathered.view(FP8), runtime=runtime,
            session=session, coordinator=coordinator, name=name, has_gate=True, scale=CHUNK_SCALE)

    def functional(self):
        self.gather.functional(session=self.session)
        self.session = None
        return self

    def __call__(self, table, end):
        device = self.cache.device
        completed, ready = _signals(device)
        stage = torch.empty((self.pages, PAGE_BYTES), dtype=torch.uint8, device=device)
        torch.library.wrap_triton(planar_index_history._pack)[(min(1024, self.pages * 16),)](
            self.cache.view(torch.int32), table, end, self.rank, completed, stage.view(torch.int32), ready,
            COLUMNS=table.numel(), CACHE_PAGES=self.cache.shape[0], WORLD=self.world,
            MAXIMUM=self.capacity * self.world, num_warps=4)
        # A gathered row is one local page of every rank: 64 local records each, 64 * world positions.
        gathered = self.gather(stage.view(FP8), gates=chunk_gates(end, self.gather.bounds, INDEX_PAGE * self.world))
        output = torch.empty(self.output_shape, dtype=torch.uint8, device=device)
        interleave_index_pages(
            gathered.view(torch.uint8).view(self.pages, self.world, PAGE_BYTES),
            output,
            self.world,
            end=end,
        )
        return output
