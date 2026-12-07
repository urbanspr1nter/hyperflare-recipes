# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Windowed history packing against a reference, with one device standing in for every rank in turn.

The transport is replaced by a recorded exchange: a first pass over the ranks records what each
contributes to every window, and a second pass delivers those contributions as the variable-length
gather does, each rank's leading `counts` bytes into its row. The gather itself runs in the RoCE tests.
"""

import os

import pytest
import torch

from hyperflare_recipes.components.planar_index_history import PAGE_BYTES
from hyperflare_recipes.components.remote_history import PreparedRemoteHistory, PreparedRemoteIndexHistory

pytestmark = pytest.mark.skipif(os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
                              reason="requires an explicitly assigned CUDA device")

RECORD = 576


class RecordedExchange:
    """Every rank's contribution to one window, replayed as a variable-length gather delivers it."""

    def __init__(self):
        self.contributions = {}
        self.rank = None

    def __call__(self, output=None, counts=None, *, source=None):
        flat = source.reshape(-1).view(torch.uint8)
        self.contributions[self.rank] = flat[:int(counts[self.rank])].clone()
        for rank, contribution in self.contributions.items():
            assert contribution.numel() == int(counts[rank]) and contribution.numel() % 16 == 0
            output[rank, :contribution.numel()].copy_(contribution)
        return output


def page_table(columns, pages, generator, device):
    """A request's page table over a shuffled subset of the cache pages."""
    return torch.randperm(pages, generator=generator)[:columns].to(torch.int32).to(device)


def prepared(kind, cache, rank, *, world, window, exchanges, **fields):
    """A component bound to recorded exchanges in place of prepared RoCE gathers."""
    component = object.__new__(kind)
    component.cache, component.world, component.window, component.gathers = cache, world, window, exchanges
    component.rank = torch.tensor([rank], dtype=torch.int64, device=cache.device)
    for name, value in fields.items():
        setattr(component, name, value)
    return component


def run_every_rank(components, exchanges, table, end):
    """Record each rank's contributions, then return every rank's result of the complete exchange."""
    results = []
    for _ in range(2):
        results = []
        for rank, component in enumerate(components):
            for exchange in exchanges:
                exchange.rank = rank
            results.append(component(table, end))
    return results


@pytest.mark.parametrize("world,end", [(4, 0), (4, 1), (4, 701), (16, 15), (16, 4096), (16, 5000), (16, 8192)])
@torch.no_grad()
def test_windowed_records_reach_their_gathered_rows(world, end):
    device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(end)
    window, columns, pages, page = 256, 4, 7, 128
    capacity = columns * page
    exchanges = [RecordedExchange() for _ in range(capacity // window)]
    table = page_table(columns, pages, generator, device)
    caches = [torch.randint(0, 256, (pages, page, RECORD), dtype=torch.uint8, generator=generator)
              .to(device).view(torch.float8_e4m3fn) for _ in range(world)]
    components = [prepared(PreparedRemoteHistory, cache, rank, world=world, window=window, exchanges=exchanges,
                           page=page, width=RECORD) for rank, cache in enumerate(caches)]
    end_tensor = torch.tensor([end], dtype=torch.int64, device=device)
    results = run_every_rank(components, exchanges, table, end_tensor)
    positions = torch.arange(end, device=device)
    local = positions // world
    slots = table[local // page].long() * page + local % page
    expected = torch.stack([cache.view(torch.uint8).view(-1, RECORD) for cache in caches])[positions % world, slots]
    for component, result in zip(components, results, strict=True):
        assert result.shape == (capacity * world, RECORD) and result.dtype == torch.float8_e4m3fn
        assert torch.equal(result.view(torch.uint8)[component.slots(positions)], expected)


@pytest.mark.parametrize("world,end", [(4, 0), (4, 1), (4, 701), (16, 15), (16, 4096), (16, 5000), (16, 8192)])
@torch.no_grad()
def test_windowed_index_pages_reach_their_global_positions(world, end):
    device = torch.device("cuda:0")
    generator = torch.Generator().manual_seed(end + 1)
    window, columns, pages = 256, 4, 7
    capacity = columns * 128
    exchanges = [RecordedExchange() for _ in range(capacity // window)]
    table = page_table(columns, pages, generator, device)
    # Two planar index pages per model page: 64 records of 128 key bytes, then their 64 FP32 scales.
    caches = [torch.randint(0, 256, (2 * pages, PAGE_BYTES), dtype=torch.uint8, generator=generator).to(device)
              for _ in range(world)]
    shape = (capacity * world // 64, PAGE_BYTES)
    components = [prepared(PreparedRemoteIndexHistory, cache, rank, world=world, window=window,
                           exchanges=exchanges, output_shape=shape) for rank, cache in enumerate(caches)]
    end_tensor = torch.tensor([end], dtype=torch.int64, device=device)
    results = run_every_rank(components, exchanges, table, end_tensor)
    positions = torch.arange(end, device=device)
    local, owner = positions // world, positions % world
    source = torch.stack(caches)[owner, 2 * table[local // 128].long() + local % 128 // 64]
    offset = (local % 64)[:, None]
    expected_keys = source[:, :64 * 128].view(end, 64, 128).gather(1, offset[:, :, None].expand(end, 1, 128))[:, 0]
    expected_scales = source[:, 64 * 128:].view(end, 64, 4).gather(1, offset[:, :, None].expand(end, 1, 4))[:, 0]
    for result in results:
        assert result.shape == shape and result.dtype == torch.uint8
        merged = result[positions // 64]
        slot = (positions % 64)[:, None, None]
        assert torch.equal(merged[:, :64 * 128].view(end, 64, 128).gather(1, slot.expand(end, 1, 128))[:, 0],
                           expected_keys)
        assert torch.equal(merged[:, 64 * 128:].view(end, 64, 4).gather(1, slot.expand(end, 1, 4))[:, 0],
                           expected_scales)
