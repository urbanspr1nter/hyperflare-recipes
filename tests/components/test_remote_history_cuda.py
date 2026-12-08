# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""History packing against a reference, with one device standing in for every rank in turn.

The transport is replaced by a recorded exchange: a first pass over the ranks records the rows each
packs, and a second pass delivers them as the gated chunked column gather does, every rank's rows of
each chunk whose gate is open and nothing of the others. The gather itself runs in the RoCE tests.
"""

import os

import pytest
import torch

from hyperflare_recipes.components.planar_index_history import PAGE_BYTES
from hyperflare_recipes.components.remote_history import PreparedRemoteHistory, PreparedRemoteIndexHistory

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an explicitly assigned CUDA device")

RECORD = 576
UNSENT = 0xA5


class RecordedColumns:
    """Every rank's packed rows, replayed as the gated chunked column gather delivers them."""

    def __init__(self, rows, width, world, step):
        self.bounds = [(begin, min(begin + step, rows)) for begin in range(0, rows, step)]
        self.width, self.world = width, world
        self.contributions, self.rank = {}, None

    def __call__(self, source, *, gates):
        self.contributions[self.rank] = source.view(torch.uint8).clone()
        # Rows of a chunk whose gate is closed keep bytes that no rank sent.
        output = torch.full((source.shape[0], self.width * self.world), UNSENT, dtype=torch.uint8,
                            device=source.device)
        for (begin, end), gate in zip(self.bounds, gates.tolist(), strict=True):
            if gate:
                for rank, contribution in self.contributions.items():
                    output[begin:end, rank * self.width:(rank + 1) * self.width] = contribution[begin:end]
        return output.view(source.dtype)


def page_table(columns, pages, generator, device):
    """A request's page table over a shuffled subset of the cache pages."""
    return torch.randperm(pages, generator=generator)[:columns].to(torch.int32).to(device)


def prepared(kind, cache, rank, *, world, gather, **fields):
    """A component bound to a recorded exchange in place of a prepared RoCE gather."""
    component = object.__new__(kind)
    component.cache, component.world, component.gather = cache, world, gather
    component.rank = torch.tensor([rank], dtype=torch.int64, device=cache.device)
    for name, value in fields.items():
        setattr(component, name, value)
    return component


def run_every_rank(components, gather, table, end):
    """Record each rank's packed rows, then return every rank's result of the complete exchange."""
    results = []
    for _ in range(2):
        results = []
        for rank, component in enumerate(components):
            gather.rank = rank
            results.append(component(table, end))
    return results


@pytest.mark.parametrize("world,end", [(4, 0), (4, 1), (4, 701), (16, 15), (16, 4096), (16, 5000), (16, 8192)])
@torch.no_grad()
def test_packed_records_reach_their_positions(world, end):
    device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(end)
    columns, pages, page, step = 4, 7, 128, 48
    local = columns * page
    gather = RecordedColumns(local, RECORD, world, step)
    table = page_table(columns, pages, generator, device)
    caches = [torch.randint(0, 256, (pages, page, RECORD), dtype=torch.uint8, generator=generator)
              .to(device).view(torch.float8_e4m3fn) for _ in range(world)]
    components = [prepared(PreparedRemoteHistory, cache, rank, world=world, gather=gather, page=page,
                           width=RECORD, local=local) for rank, cache in enumerate(caches)]
    end_tensor = torch.tensor([end], dtype=torch.int64, device=device)
    results = run_every_rank(components, gather, table, end_tensor)
    positions = torch.arange(end, device=device)
    owned = positions // world
    slots = table[owned // page].long() * page + owned % page
    expected = torch.stack([cache.view(torch.uint8).view(-1, RECORD) for cache in caches])[positions % world, slots]
    # Chunks past the visible history exchange nothing.
    exchanged = -(-end // (step * world)) * step * world
    for result in results:
        assert result.shape == (local * world, RECORD) and result.dtype == torch.float8_e4m3fn
        assert torch.equal(result.view(torch.uint8)[:end], expected)
        assert bool((result.view(torch.uint8)[exchanged:] == UNSENT).all())


@pytest.mark.parametrize("world,end", [(4, 0), (4, 1), (4, 701), (16, 15), (16, 4096), (16, 5000), (16, 8192)])
@torch.no_grad()
def test_packed_index_pages_reach_their_global_positions(world, end):
    device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(end + 1)
    columns, pages, step = 4, 7, 3
    capacity = columns * 128
    local_pages = capacity // 64
    gather = RecordedColumns(local_pages, PAGE_BYTES, world, step)
    table = page_table(columns, pages, generator, device)
    # Two planar index pages per model page: 64 records of 128 key bytes, then their 64 FP32 scales.
    caches = [torch.randint(0, 256, (2 * pages, PAGE_BYTES), dtype=torch.uint8, generator=generator).to(device)
              for _ in range(world)]
    shape = (local_pages * world, PAGE_BYTES)
    components = [prepared(PreparedRemoteIndexHistory, cache, rank, world=world, gather=gather, pages=local_pages,
                           capacity=capacity, output_shape=shape) for rank, cache in enumerate(caches)]
    end_tensor = torch.tensor([end], dtype=torch.int64, device=device)
    results = run_every_rank(components, gather, table, end_tensor)
    positions = torch.arange(end, device=device)
    local, owner = positions // world, positions % world
    source = torch.stack(caches)[owner, 2 * table[local // 128].long() + local % 128 // 64]
    offset = (local % 64)[:, None]
    expected_keys = source[:, :64 * 128].view(end, 64, 128).gather(1, offset[:, :, None].expand(end, 1, 128))[:, 0]
    expected_scales = source[:, 64 * 128:].view(end, 64, 4).gather(1, offset[:, :, None].expand(end, 1, 4))[:, 0]
    # A chunk of `step` local pages of every rank is `step * world` global pages.
    exchanged = -(-end // (step * world * 64)) * step * world
    for result in results:
        assert result.shape == shape and result.dtype == torch.uint8
        merged = result[positions // 64]
        slot = (positions % 64)[:, None, None]
        assert torch.equal(merged[:, :64 * 128].view(end, 64, 128).gather(1, slot.expand(end, 1, 128))[:, 0],
                           expected_keys)
        assert torch.equal(merged[:, 64 * 128:].view(end, 64, 4).gather(1, slot.expand(end, 1, 4))[:, 0],
                           expected_scales)
        assert bool((result[exchanged:] == UNSENT).all())
