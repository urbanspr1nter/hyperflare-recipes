# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Weighted FP32 head sums reproduce the log-sum-exp merge of every rank's partial attention."""

import pytest
import torch

from hyperflare_recipes.components.head_exchange import shares, weigh

DIM = 64


def contributions(world, rows, heads, seed):
    """Every rank's BF16 partials [W, rows, H, D] and FP32 LSEs [W, rows, H], some without mass."""
    generator = torch.Generator().manual_seed(seed)
    partial = torch.randn((world, rows, heads, DIM), generator=generator).bfloat16()
    lse = torch.randn((world, rows, heads), generator=generator) * 6
    # A rank that attended nothing for a head, and one head no rank attended anything for.
    lse[torch.rand((world, rows, heads), generator=generator) < 0.2] = -torch.inf
    lse[:, 0, 1] = -torch.inf
    return partial, lse


def merged(partial, lse):
    """The reference merge: FP32 weights against the largest LSE, one rounding of the normalized sum."""
    largest = lse.amax(dim=0)
    base = torch.where(largest > -torch.inf, largest, torch.zeros_like(largest))
    weight = torch.exp(lse - base)
    total = weight.sum(dim=0)
    combined = (weight.unsqueeze(-1) * partial.float()).sum(dim=0)
    return torch.where(total.unsqueeze(-1) > 0, combined / total.unsqueeze(-1), torch.zeros_like(combined)).bfloat16()


@pytest.mark.parametrize("world,heads", [(2, 4), (4, 8), (8, 96), (16, 96)])
def test_weighted_sums_match_the_merge_within_bf16_rounding(world, heads):
    rows = 5
    partial, lse = contributions(world, rows, heads, seed=world)
    every = lse.permute(1, 0, 2).contiguous()
    # Each rank weights its own partials; a reduce-scatter accumulates them in FP32 in rank order,
    # and the receiver rounds its shard once.
    total = torch.zeros((heads * rows, DIM))
    for rank in range(world):
        share = shares(lse[rank], every)
        assert share.shape == (rows, heads) and bool((share >= 0).all()) and bool((share <= 1).all())
        weighted = weigh(partial[rank], share)
        assert weighted.shape == (heads * rows, DIM) and weighted.dtype == torch.float32 and weighted.is_contiguous()
        total += weighted
    summed = total.bfloat16().view(heads, rows, DIM).transpose(0, 1)
    expected = merged(partial, lse)
    assert bool((summed[0, 1] == 0).all()) and bool((expected[0, 1] == 0).all())
    # The same FP32 terms in another order of operations: nearly every value rounds to the same
    # BF16, and none is further than its last place from the merge.
    assert float((summed == expected).float().mean()) > 0.995
    scale = partial.float().abs().amax(dim=0).clamp_min(1e-30)
    assert float(((summed.float() - expected.float()).abs() / scale).max()) < 2 ** -7
    for rank in range(world):
        local = heads // world
        shard = total.bfloat16()[rank * local * rows:(rank + 1) * local * rows].view(local, rows, DIM).transpose(0, 1)
        assert torch.equal(shard, summed[:, rank * local:(rank + 1) * local])


def test_shares_of_every_rank_sum_to_one_where_any_rank_has_mass():
    world, rows, heads = 16, 3, 96
    _, lse = contributions(world, rows, heads, seed=7)
    every = lse.permute(1, 0, 2).contiguous()
    total = sum(shares(lse[rank], every) for rank in range(world))
    mass = (lse > -torch.inf).any(dim=0)
    assert torch.allclose(total[mass], torch.ones_like(total[mass]), atol=1e-5)
    assert bool((total[~mass] == 0).all())
