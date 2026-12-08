# SPDX-License-Identifier: Apache-2.0

"""Shard prefill index queries while preserving stored key and scale bytes."""

import torch
import triton
import triton.language as tl

from hyperflare_recipes.components.collectives import PreparedChunkedAllGather
from hyperflare_recipes.components.fp8_indexer import PreparedFP8Indexer
from hyperflare_recipes.components.planar_index_history import (
    PAGE_BYTES, PreparedPlanarIndexHistory, global_index_pages,
)
from hyperflare_recipes.components.remote_history import PreparedRemoteIndexHistory

from .dcp import PREFILL_ROWS, TOPK
from ignition.preparation.tuning import register_finalizer


@triton.jit
def _owned_queries(Query, Weights, Positions, Rank, LocalQuery, LocalWeights, Lengths,
                   query_stride, weight_stride, ROWS: tl.constexpr, WORLD: tl.constexpr):
    row = tl.program_id(0)
    original = row * WORLD + tl.load(Rank)
    position = tl.load(Positions + original, original < ROWS, other=-1)
    active = (original < ROWS) & (position >= 0)
    column = tl.arange(0, 4096)
    query = tl.load(Query + original * query_stride + column, active, other=0)
    tl.store(LocalQuery + row * 4096 + column, query)
    head = tl.arange(0, 32)
    weight = tl.load(Weights + original * weight_stride + head, active, other=0)
    tl.store(LocalWeights + row * 32 + head, weight)
    tl.store(Lengths + row, tl.where(active, position + 1, 0).to(tl.int32))


class PreparedQuerySelection:
    """Score interleaved query rows over replicated owner-encoded index history.

    Projection shapes and rounding remain those of the complete prefill graph.
    The selected-ID gather restores original query order and preserves each
    owner's selection order. Projection replicas and top-k ties still require
    numerical qualification; this decomposition does not promise bitwise
    equivalence to a distributed candidate fold. Context ranks on separate hosts
    gather the index history instead of reading shared pages, for every prefill size.
    """

    def __init__(self, query, weights, cache, metadata, shards, context, buffers, *,
                 session, name, workspace):
        from .indexer import SharedBuffers

        rows = query.shape[0]
        self.remote = getattr(context, "remote", False)
        if (query.shape != (rows, 4096) or query.dtype != torch.bfloat16
                or weights.shape != (rows, 32) or weights.dtype != torch.bfloat16
                or query.stride(1) != 1 or weights.stride(1) != 1
                or metadata.starts.numel() != 1 or context is None
                or not self.remote and (rows < 2560 or context.index_staging is None)
                or context.index_records is None
                or context.index_columns is None or context.selections is None):
            raise ValueError("query-sharded indexing requires large single-request BF16 prefill and shared index storage")
        self.query, self.weights, self.metadata, self.shards = query, weights, metadata, shards
        self.rows = rows
        self.local_rows = triton.cdiv(rows, shards.world)
        storage = SharedBuffers(buffers, query.device)
        self.end = storage.buffer("end", (1,), torch.int64)
        self.local_query = storage.buffer("query", (self.local_rows, 32, 128), torch.bfloat16)
        self.local_weights = storage.buffer("weights", (self.local_rows, 32), torch.bfloat16)
        self.lengths = storage.buffer("lengths", (self.local_rows,), torch.int32)
        self.local_selected = storage.buffer("local_selected", (self.local_rows, TOPK), torch.int32)
        self.gathered = storage.buffer("gathered", (self.local_rows, TOPK * shards.world), torch.int32)
        self.selected = self.gathered.view(self.local_rows * shards.world, TOPK)[:rows]
        history = context.index_records
        self.columns = context.index_columns
        if self.columns.shape != (history.shape[0],) or self.columns.dtype != torch.int32:
            raise ValueError("query-sharded indexing requires one int32 column per global index page")
        self.pages = storage.buffer("pages", (1, history.shape[0]), torch.int32)
        self.cache_pages = cache.shape[0] // 2
        if self.remote:
            # Every rank's pages gather as columns of the global pages' bytes, which `history` already declares.
            local_pages = history.shape[0] // shards.world
            self.history = PreparedRemoteIndexHistory(cache, metadata.page_table[0], self.end, shards.index,
                storage.buffer("stage", (local_pages, PAGE_BYTES), torch.uint8),
                history.view(local_pages, shards.world * PAGE_BYTES), history,
                runtime=context.records, session=session, coordinator=context.coordinator, name=name + ".history")
        else:
            self.history = PreparedPlanarIndexHistory(cache, metadata.page_table[0], self.end,
                shards.index, context.index_staging.tensor.view(-1, 64 * 132), context.index_staging.addresses,
                history, context.index_signals, runtime=context.stage_runtime, session=session,
                coordinator=context.coordinator, name=name + ".history")
        self.indexers = {}
        for begin in range(0, self.local_rows, PREFILL_ROWS):
            end = min(begin + PREFILL_ROWS, self.local_rows)
            count = end - begin
            if count in self.indexers:
                continue
            lengths = storage.buffer("slice_lengths", (count,), torch.int32)
            selected = storage.buffer("slice_selected", (count, TOPK), torch.int32)
            indexer = PreparedFP8Indexer(self.local_query[begin:end], self.local_weights[begin:end],
                history, self.pages.expand(count, -1), lengths, None,
                selected, mode="prefill", session=session, name=f"{name}.rows{count}",
                workspace=workspace, buffers=SharedBuffers(buffers, query.device, prefix="fp8."),
                prefill_records_per_call=131072, topk=TOPK, head_weight_scale=1.0,
                hadamard=False, key_power_of_two=False)
            indexer.functional(session=session, dynamic_cache=True)
            self.indexers[count] = indexer, lengths, selected
        self.send = self.local_selected.view(torch.bfloat16).view(self.local_rows, TOPK * 2)
        self.gather = PreparedChunkedAllGather(self.send,
            self.gathered.view(torch.bfloat16).view(self.local_rows, TOPK * shards.world * 2),
            runtime=context.selections, session=session, coordinator=context.coordinator,
            name=name + ".selected", dependencies=self._gather_dependencies(history))

        self.history.functional()
        self.gather.functional(session=session)
        self.page_columns = history.shape[0]
        register_finalizer(session, self._release_examples)

    def _gather_dependencies(self, history):
        # Shared pages release their stage through a completion signal; gathered history has none.
        return (history,) if self.remote else (history, self.history.completed)

    def _release_examples(self):
        self.query = self.weights = self.metadata = self.end = self.local_query = self.local_weights = None
        self.lengths = self.local_selected = self.gathered = self.selected = self.pages = self.send = None
        self.indexers = {count: (value[0], None, None) for count, value in self.indexers.items()}

    @property
    def local_plans(self):
        return tuple(
            plan for indexer, _, _ in self.indexers.values()
            for plan in (indexer.query_plan, indexer.selection.plan)
        )

    def gather_history(self, metadata, *, end=None):
        if end is None:
            end = (metadata.starts + metadata.lengths) * (metadata.lengths > 0)
        return self.history(metadata.page_table[0], end)

    def score_local(self, query, weights, metadata, history):
        pages = torch.empty((1, self.page_columns), dtype=torch.int32, device=query.device)
        global_index_pages(metadata.page_table[0], self.columns, pages,
                           world=self.shards.world, cache_pages=self.cache_pages)
        local_query = torch.empty((self.local_rows, 32, 128), dtype=query.dtype, device=query.device)
        local_weights = torch.empty((self.local_rows, 32), dtype=weights.dtype, device=query.device)
        lengths = torch.empty((self.local_rows,), dtype=torch.int32, device=query.device)
        local_selected = torch.empty((self.local_rows, TOPK), dtype=torch.int32, device=query.device)
        torch.library.wrap_triton(_owned_queries)[(self.local_rows,)](
            query, weights, metadata.positions, self.shards.index,
            local_query, local_weights, lengths, query.stride(0), weights.stride(0),
            ROWS=self.rows, WORLD=self.shards.world, num_warps=8)
        for begin in range(0, self.local_rows, PREFILL_ROWS):
            end = min(begin + PREFILL_ROWS, self.local_rows)
            indexer = self.indexers[end - begin][0]
            selected = indexer(local_query[begin:end], local_weights[begin:end],
                pages.expand(end - begin, -1), lengths[begin:end], cache=history)
            local_selected[begin:end].copy_(selected)
        return local_selected

    def exchange_selected(self, local_selected, history, *, dependencies=()):
        deps = (*self._gather_dependencies(history), *dependencies)
        gathered = self.gather(local_selected.view(torch.bfloat16).view(self.local_rows, TOPK * 2),
                              dependencies=deps)
        return gathered.view(torch.int32).view(self.local_rows * self.shards.world, TOPK)[:self.rows]

    def __call__(self, query, weights, metadata):
        history = self.gather_history(metadata)
        local_selected = self.score_local(query, weights, metadata, history)
        return self.exchange_selected(local_selected, history)
