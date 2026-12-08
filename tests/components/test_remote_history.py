# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the layouts that gather interleaved history across hosts."""

import pytest
import torch

from hyperflare_recipes.components.head_exchange import pack_width
from hyperflare_recipes.components.planar_index_history import PAGE_BYTES, PAGE_WORDS
from hyperflare_recipes.components.remote_history import chunk_gates, interleave_index_pages


@pytest.mark.parametrize("world,step,rows", [(4, 7, 64), (16, 113, 1024), (16, 7, 16), (8, 5, 5)])
def test_chunk_gates_open_exactly_the_chunks_that_hold_visible_positions(world, step, rows):
    bounds = [(begin, min(begin + step, rows)) for begin in range(0, rows, step)]
    for positions in (world, 64 * world):
        total = rows * positions
        for end in (0, 1, positions - 1, positions, step * positions - 1, step * positions,
                    step * positions + 1, total - 1, total):
            gates = chunk_gates(torch.tensor([end]), bounds, positions)
            assert gates.dtype == torch.int32 and gates.shape == (len(bounds),)
            # A chunk of gathered rows [begin, last) holds global positions from begin * positions on.
            assert gates.tolist() == [int(begin * positions < end) for begin, _ in bounds]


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
    # The column gather delivers one local page of every rank in each row.
    columns = local.transpose(0, 1).contiguous()
    output = torch.empty((windows * pages * world, PAGE_BYTES), dtype=torch.uint8)
    interleave_index_pages(columns.view(torch.uint8).view(windows * pages, world, PAGE_BYTES), output, world)
    merged = output.view(torch.int32).view(-1, PAGE_WORDS)
    assert torch.equal(merged[:, :2048].reshape(-1, 32), expected_keys)
    assert torch.equal(merged[:, 2048:].reshape(-1), expected_scales)


def test_head_packs_fill_whole_transport_packs():
    # Two and four ranks of 64 heads already fill whole packs; sixteen ranks of 96 heads need padding.
    assert pack_width(2, 64, 512) == 32 * 514
    assert pack_width(4, 64, 512) == 3 * 16 * 514
    assert pack_width(16, 96, 512) == 15 * 6 * 514 + 4
    assert all(pack_width(world, heads, 512) * 2 % 16 == 0
               for world, heads in ((2, 64), (4, 64), (8, 96), (16, 96)))
