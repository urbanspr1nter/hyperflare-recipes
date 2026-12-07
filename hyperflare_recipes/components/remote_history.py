# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gather one request's interleaved history from context ranks on separate hosts.

Context ranks own interleaved positions: global position t is local record t // W of rank t % W.
A sparse prefill layer reads the records and index keys of every rank. Ranks on one host copy them
through CUDA IPC (interleaved_history, planar_index_history). Ranks on separate hosts pack windows of
their local history with those modules' pack kernels, and one variable-length RoCE gather per window
delivers every rank's window to every rank.

The transport registers two rows of one window per rank, so the window, not the context, sizes its
pinned memory. Every window of the prepared context gathers in every call; a rank contributes no bytes
to a window past the request's visible history.
"""

import torch
import triton

from hyperflare_recipes.components import interleaved_history, planar_index_history
from hyperflare_recipes.components.collectives import PreparedVarlenGather
from hyperflare_recipes.components.planar_index_history import PAGE_BYTES, PAGE_WORDS

# Records of one planar index page and of the model page whose keys two index pages hold.
INDEX_PAGE = 64
MODEL_PAGE = 128


def window_lengths(end, world, first, window):
    """Local records each rank holds in [first, first + window) of the first `end` positions, [world] int64."""
    ranks = torch.arange(world, dtype=torch.int64, device=end.device)
    owned = (end - ranks + world - 1).clamp(min=0) // world
    return (owned - first).clamp(0, window)


def gathered_rows(positions, world, window):
    """Rows of gathered [windows, world, window] records that hold non-negative global `positions`."""
    local = positions // world
    return ((local // window) * world + positions % world) * window + local % window


def interleave_index_pages(gathered, output, world):
    """Reorder [windows, world, pages * PAGE_BYTES] rank-local planar pages into global planar pages.

    Local record l of rank r is global position l * world + r, so the 64 records of a local page spread
    over `world` consecutive global pages, 64 / world records in each. Records past a rank's visible
    history carry unspecified bytes to positions past the request's.
    """
    windows, pages = gathered.shape[0], gathered.shape[2] // PAGE_BYTES
    each, keys = INDEX_PAGE // world, INDEX_PAGE * 32
    local = gathered.view(torch.int32).view(windows, world, pages, PAGE_WORDS)
    merged = output.view(torch.int32).view(windows, pages, world, PAGE_WORDS)
    merged[..., :keys].view(windows, pages, world, each, world, 32).copy_(
        local[..., :keys].view(windows, world, pages, world, each, 32).permute(0, 2, 3, 4, 1, 5))
    merged[..., keys:].view(windows, pages, world, each, world).copy_(
        local[..., keys:].view(windows, world, pages, world, each).permute(0, 2, 3, 4, 1))


def _signals(device):
    # The pack kernels proceed on a zero completion signal and write a ready signal. On one host
    # collectives carry them; here the gather that reads each packed window orders it.
    return (torch.zeros((1, 8), dtype=torch.bfloat16, device=device),
            torch.empty((1, 8), dtype=torch.bfloat16, device=device))


def _validate(table, end, rank, window_rows, counts, *, page, window, capacity):
    world = window_rows.shape[0]
    if (window <= 0 or window % page or capacity % window or window_rows.dtype != torch.uint8
            or not window_rows.is_contiguous() or counts.shape != (world,) or counts.dtype != torch.int64):
        raise ValueError("remote history requires contiguous uint8 windows of whole pages that divide the context")
    if (table.ndim != 1 or table.dtype != torch.int32 or end.shape != (1,) or end.dtype != torch.int64
            or rank.shape != (1,) or rank.dtype != torch.int64):
        raise ValueError("remote history requires an int32 page table and int64 addressing")


class PreparedRemoteHistory:
    """Every rank's records of one request's visible history, gathered across hosts.

    `cache` is this rank's paged records [pages, page records, width] and `table` the request's page
    table; `records` [world, window * width] uint8 and `counts` [world] int64 declare one window's gather.
    The result is [windows * world * window, width]: window k holds each rank's local records from
    k * window on, rank by rank. `slots` maps global positions to its rows, so a reader addresses the
    gathered records in place and no copy reorders them.
    """

    def __init__(self, cache, table, end, rank, records, counts, *, runtime, session, coordinator, name):
        if cache.ndim != 3 or records.ndim != 2 or cache.dtype not in (torch.uint8, torch.float8_e4m3fn):
            raise ValueError("remote history requires paged uint8 or E4M3 records and one window row per rank")
        _, self.page, self.width = cache.shape
        self.world = records.shape[0]
        self.window, remainder = divmod(records.shape[1], self.width)
        if self.width % 16 or remainder:
            raise ValueError("remote history requires windows of whole 16-byte-multiple records")
        capacity = table.numel() * self.page
        _validate(table, end, rank, records, counts, page=self.page, window=self.window, capacity=capacity)
        self.cache, self.rank, self.session = cache, rank, session
        self.gathers = tuple(PreparedVarlenGather(records, counts, runtime=runtime, session=session,
            coordinator=coordinator, name=f"{name}.window{first}") for first in range(0, capacity, self.window))

    def functional(self):
        for gather in self.gathers:
            gather.functional(session=self.session)
        self.session = None
        return self

    def slots(self, positions):
        """Rows of the result that hold non-negative global `positions`."""
        return gathered_rows(positions, self.world, self.window)

    def __call__(self, table, end):
        device, words, columns = self.cache.device, self.width // 4, self.window // self.page
        completed, ready = _signals(device)
        gathered = torch.empty((len(self.gathers), self.world, self.window * self.width),
                               dtype=torch.uint8, device=device)
        for index, gather in enumerate(self.gathers):
            lengths = window_lengths(end, self.world, index * self.window, self.window)
            stage = torch.empty((self.window, self.width), dtype=torch.uint8, device=device)
            # A window is a history of its own page-table columns. An end of `world` positions per record
            # gives this rank exactly its records of the window, whatever its rank.
            torch.library.wrap_triton(interleaved_history._pack)[(min(1024, triton.cdiv(self.window, 4)),)](
                self.cache.view(torch.int32), table[index * columns:(index + 1) * columns],
                lengths.index_select(0, self.rank) * self.world, self.rank, completed,
                stage.view(torch.int32), ready, COLUMNS=columns, CACHE_PAGES=self.cache.shape[0],
                PAGE=self.page, WORLD=self.world, MAXIMUM=self.window * self.world, WORDS=words,
                BLOCK=triton.next_power_of_2(words), num_warps=4)
            gather(output=gathered[index], counts=lengths * self.width, source=stage)
        return gathered.view(self.cache.dtype).view(-1, self.width)


class PreparedRemoteIndexHistory:
    """Every rank's index keys and scales of one request's visible history, as global planar pages.

    `cache` is this rank's planar index pages, two per model page of `table`; `pages`
    [world, window pages * PAGE_BYTES] uint8 and `counts` [world] int64 declare one window's gather.
    The result has the layout of `output`, as planar_index_history produces it: page g holds global
    positions from 64 g on.
    """

    def __init__(self, cache, table, end, rank, pages, counts, output, *, runtime, session, coordinator, name):
        if (cache.ndim != 2 or pages.ndim != 2 or output.ndim != 2 or cache.shape[1] != PAGE_BYTES
                or output.shape[1] != PAGE_BYTES or cache.shape[0] % 2
                or any(value.dtype != torch.uint8 for value in (cache, output))):
            raise ValueError("remote index history requires uint8 planar pages of 64 keys and scales")
        self.world = pages.shape[0]
        window_pages, remainder = divmod(pages.shape[1], PAGE_BYTES)
        self.window = window_pages * INDEX_PAGE
        capacity = table.numel() * MODEL_PAGE
        if remainder or INDEX_PAGE % self.world or output.shape[0] * INDEX_PAGE != capacity * self.world:
            raise ValueError("remote index history requires whole planar pages covering every rank's context")
        _validate(table, end, rank, pages, counts, page=MODEL_PAGE, window=self.window, capacity=capacity)
        self.cache, self.rank, self.session = cache, rank, session
        self.output_shape = tuple(output.shape)
        self.gathers = tuple(PreparedVarlenGather(pages, counts, runtime=runtime, session=session,
            coordinator=coordinator, name=f"{name}.window{first}") for first in range(0, capacity, self.window))

    def functional(self):
        for gather in self.gathers:
            gather.functional(session=self.session)
        self.session = None
        return self

    def __call__(self, table, end):
        device, columns, window_pages = self.cache.device, self.window // MODEL_PAGE, self.window // INDEX_PAGE
        completed, ready = _signals(device)
        gathered = torch.empty((len(self.gathers), self.world, window_pages * PAGE_BYTES),
                               dtype=torch.uint8, device=device)
        for index, gather in enumerate(self.gathers):
            lengths = window_lengths(end, self.world, index * self.window, self.window)
            stage = torch.empty((window_pages, PAGE_BYTES), dtype=torch.uint8, device=device)
            torch.library.wrap_triton(planar_index_history._pack)[(min(1024, window_pages * 16),)](
                self.cache.view(torch.int32), table[index * columns:(index + 1) * columns],
                lengths.index_select(0, self.rank) * self.world, self.rank, completed,
                stage.view(torch.int32), ready, COLUMNS=columns, CACHE_PAGES=self.cache.shape[0],
                WORLD=self.world, MAXIMUM=self.window * self.world, num_warps=4)
            # A rank sends the whole pages that hold its records of the window.
            gather(output=gathered[index], counts=(lengths + INDEX_PAGE - 1) // INDEX_PAGE * PAGE_BYTES,
                   source=stage)
        output = torch.empty(self.output_shape, dtype=torch.uint8, device=device)
        interleave_index_pages(gathered, output, self.world)
        return output
