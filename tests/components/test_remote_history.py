# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the layouts that gather interleaved history across hosts."""

import pytest
import torch

from hyperflare_recipes.components.head_exchange import pack_width
from hyperflare_recipes.components.planar_index_history import PAGE_BYTES, PAGE_WORDS
from hyperflare_recipes.components.remote_history import gathered_rows, interleave_index_pages, window_lengths


@pytest.mark.parametrize("world", [4, 8, 16])
def test_window_lengths_partition_each_ranks_visible_records(world):
    window, capacity = 256, 1024
    for end in (0, 1, world - 1, world, world + 1, 255, 256 * world, 300 * world + 5, capacity * world):
        owned = [len(range(rank, end, world)) for rank in range(world)]
        total = torch.zeros(world, dtype=torch.int64)
        for first in range(0, capacity, window):
            lengths = window_lengths(torch.tensor([end]), world, first, window)
            assert lengths.dtype == torch.int64 and lengths.shape == (world,)
            assert lengths.tolist() == [min(max(count - first, 0), window) for count in owned]
            total += lengths
        assert total.tolist() == owned


@pytest.mark.parametrize("world,window", [(4, 128), (16, 256), (16, 8192)])
def test_gathered_rows_address_each_position_once(world, window):
    windows = 3
    positions = torch.arange(windows * window * world, dtype=torch.int32)
    rows = gathered_rows(positions, world, window)
    assert rows.dtype == torch.int32
    assert rows.sort().values.tolist() == positions.tolist()
    # Window k holds, rank by rank, each rank's local records from k * window on.
    layout = rows.view(windows, window, world)
    for index, rank, local in ((0, 0, 0), (0, world - 1, 5), (1, 1, 0), (windows - 1, world - 1, window - 1)):
        assert layout[index, local, rank].item() == (index * world + rank) * window + local


@pytest.mark.parametrize("world", [4, 8, 16])
def test_interleaved_index_pages_place_each_record_at_its_global_position(world):
    windows, pages = 2, 4
    local_records = windows * pages * 64
    generator = torch.Generator().manual_seed(world)
    keys = torch.randint(-2**31, 2**31 - 1, (world, local_records, 32), dtype=torch.int32, generator=generator)
    scales = torch.randint(-2**31, 2**31 - 1, (world, local_records), dtype=torch.int32, generator=generator)
    # Each rank's history as local planar pages: 64 records of 32 key words, then their 64 scale words.
    local = torch.empty((world, windows * pages, PAGE_WORDS), dtype=torch.int32)
    local[:, :, :2048] = keys.view(world, windows * pages, 2048)
    local[:, :, 2048:] = scales.view(world, windows * pages, 64)
    gathered = local.view(world, windows, pages * PAGE_WORDS).transpose(0, 1).contiguous()
    output = torch.empty((windows * pages * world, PAGE_BYTES), dtype=torch.uint8)
    interleave_index_pages(gathered.view(torch.uint8).view(windows, world, pages * PAGE_BYTES), output, world)
    merged = output.view(torch.int32).view(-1, PAGE_WORDS)
    positions = torch.arange(local_records * world)
    expected_keys = keys[positions % world, positions // world]
    expected_scales = scales[positions % world, positions // world]
    assert torch.equal(merged[:, :2048].reshape(-1, 32), expected_keys)
    assert torch.equal(merged[:, 2048:].reshape(-1), expected_scales)


def test_head_packs_fill_whole_transport_packs():
    # Two and four ranks of 64 heads already fill whole packs; sixteen ranks of 96 heads need padding.
    assert pack_width(2, 64, 512) == 32 * 514
    assert pack_width(4, 64, 512) == 3 * 16 * 514
    assert pack_width(16, 96, 512) == 15 * 6 * 514 + 4
    assert all(pack_width(world, heads, 512) * 2 % 16 == 0
               for world, heads in ((2, 64), (4, 64), (8, 96), (16, 96)))
