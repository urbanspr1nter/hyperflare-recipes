# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Gated sparse MLA over globally selected interleaved FP8 latent records."""

from typing import NamedTuple

import torch
from b12x.attention import dense_mla

from hyperflare_recipes.components.collectives import ConcurrentAllGather, PreparedAllGather
from hyperflare_recipes.components.head_exchange import PreparedLseReduceScatter, remote_exchange
from hyperflare_recipes.components.dense_mla import PreparedDenseMLA
from hyperflare_recipes.components.peer_record_gather import PreparedPeerRecordGather
from hyperflare_recipes.components.interleaved_history import PreparedInterleavedHistory
from hyperflare_recipes.components.prefill_record_stage import PreparedPrefillRecordStage
from hyperflare_recipes.components.remote_history import PreparedRemoteHistory
from hyperflare_recipes.recipes.kimi3.attention import (
    FP8,
    MLAProjectionOutput,
    PreparedMLAProjection,
    quantize_absorbed_with_rope,
)
from hyperflare_recipes.recipes.kimi3.dcp import ContextShards

from .dcp import RECORD_BYTES, TOPK, selection_slots, write_records
from .indexer import PreparedDSAIndexer, SharedBuffers
from ignition.preparation.tuning import register_finalizer


class _AttentionStage(NamedTuple):
    quantized: torch.Tensor | None
    gathered: torch.Tensor | None
    partial: torch.Tensor | None
    lse: torch.Tensor | None
    selected: torch.Tensor | None
    selected_scores: torch.Tensor | None
    owners: torch.Tensor
    slots: torch.Tensor
    counts: torch.Tensor
    index: tuple | None


class _AttentionResult(NamedTuple):
    output: torch.Tensor
    projected: MLAProjectionOutput
    attended: torch.Tensor
    last_stage: _AttentionStage


class PreparedDSA(PreparedMLAProjection):
    """Kimi latent projections with per-token global top-2048 sparse attention.

    Decode and verification gather absorbed query heads and combine local selected-record
    partials by their LSE. Single-request prefill keeps local heads and reuses staged
    logical records whenever its visible history fits in the attention workspace. Context ranks
    on separate hosts gather the visible history of every prefill graph instead of reading peer caches.
    """

    def __init__(self, weights, source, metadata, cache, *, index_cache, eps, mode, session, name, workspace,
                 buffers, latents=None, coordinator=None, context=None, peers=None, chunk_rows=None):
        if mode not in ("decode", "verify", "prefill"):
            raise ValueError("Kimi K3.1 sparse attention requires decode, verify, or prefill")
        super().__init__(weights, source, metadata, cache, eps=eps, mode=mode, session=session, name=name,
            workspace=workspace, buffers=buffers, latents=latents, coordinator=coordinator,
            context=context, peers=peers, chunk_rows=chunk_rows)
        self.shards = ContextShards() if context is None else context.shards
        if self.shards.world not in (4, 8, 16):
            raise ValueError("Kimi K3.1 sparse attention requires DCP4, DCP8, or DCP16 context ranks")
        if index_cache.shape[0] != 2 * cache.shape[0]:
            raise ValueError("Kimi sparse index cache requires two 64-record subpages per latent page")
        self.indexer = PreparedDSAIndexer(weights, source, self.query_norm, metadata, index_cache, self.shards,
            context=context, eps=eps, mode=mode, session=session, name=name + ".index", workspace=workspace,
            buffers=buffers.setdefault("index", {}), latent_cache=cache)
        self.slots = self.buffer("cache_slots", dtype=torch.int64)
        self.mode = mode
        self.remote = getattr(context, "remote", False)
        self.history = None
        if mode == "prefill" and (source.shape[0] >= 2560 or self.remote):
            if (context.staging is None and not self.remote or context.staged_records is None
                    or metadata.starts.numel() != 1):
                raise ValueError("large sparse prefill requires fixed staging for one request's history")
            history_storage = SharedBuffers(buffers.setdefault("history", {}), source.device)
            self.history_end = history_storage.buffer("end", (1,), torch.int64)
            self.history_records = context.staged_records
            if self.remote:
                world = self.shards.world
                self.history = PreparedRemoteHistory(cache, metadata.page_table[0], self.history_end,
                    self.shards.index,
                    history_storage.buffer("stage", (self.history_records.shape[0] // world, RECORD_BYTES), torch.uint8),
                    self.history_records, runtime=context.records,
                    session=session, coordinator=coordinator, name=name + ".history")
            else:
                self.history = PreparedInterleavedHistory(cache, metadata.page_table[0], self.history_end,
                    self.shards.index, context.staging.tensor.view(-1, RECORD_BYTES), context.staging.addresses,
                    self.history_records, context.stage_signals, runtime=context.stage_runtime,
                    session=session, coordinator=coordinator, name=name + ".history")
        self.reuse_records = (mode == "prefill" and self.history is None and
                              metadata.starts.numel() == 1 and len(self.indexer.bounds) > 1)
        self.slab_rows = max(end - start for start, end in self.indexer.bounds) * TOPK
        self.parts = {}
        storage = SharedBuffers(buffers.setdefault("selected_attention", {}), source.device)
        heads = self.absorbed.shape[1]
        common = dict(device=source.device, kv_dtype=FP8, page_size=1, use_cuda_graph=True,
                      partial_dtype=torch.float32)
        constants = context.attention_constants
        cache_records = cache.view(-1, 1, RECORD_BYTES)
        for start, end in self.indexer.bounds:
            rows = end - start
            if rows in self.parts:
                continue
            selector = None if self.indexer.sharded is not None else self.indexer.selections[rows]
            owners = storage.buffer("owners", (rows, TOPK), torch.int32)
            slots = storage.buffer("slots", (rows, TOPK), torch.int32)
            counts = storage.buffer("counts", (rows,), torch.int32)
            starts, pages = constants.starts[:rows + 1], constants.pages[:rows]
            part = dict(selector=selector, owners=owners, slots=slots, counts=counts, starts=starts, pages=pages)
            tuning = getattr(context, "selection_tuning", None)
            if (mode in ("decode", "verify") and 1 <= rows <= 64 and self.shards.world in (4, 8, 16)
                    and tuning is not None and selector is not None and tuning.supports_local_slots_rows(rows)):
                from .local_slots import PreparedLocalSlots

                choice = PreparedLocalSlots(selector.local, selector.scores, metadata.positions[start:end],
                    metadata.token_page_table[start:end], owners, slots, counts, cache_pages=cache.shape[0],
                    context=context, session=session, name=name + ".local_slots")
                tuning.register_slots(choice, selector.merge)
                part["local_slots"] = choice
            if mode == "prefill":
                if not self.remote and (peers is None or peers.shape != (self.shards.world,)):
                    raise ValueError("Kimi sparse prefill requires every rank's latent-cache address")
                if self.reuse_records:
                    declared = storage.buffer("record_slab", (self.slab_rows, RECORD_BYTES), FP8)
                    part["stage"] = PreparedPrefillRecordStage(peers, cache, metadata.page_table[0], owners,
                        slots, counts, declared, session=session, name=f"{name}.stage{start}")
                    record_view = declared.view(-1, 1, RECORD_BYTES)
                    declared_pages = pages
                elif self.history is not None:
                    # Interleaved history already materializes every visible record in local HBM;
                    # attend directly through the global slot page table without gathering copies.
                    record_view = self.history_records.view(-1, 1, RECORD_BYTES)
                    declared_pages = slots
                else:
                    selected = storage.buffer("records", (rows, TOPK, RECORD_BYTES), FP8)
                    part["gather"] = PreparedPeerRecordGather(
                        peers, owners, slots, counts, selected,
                        peer_records=cache.shape[0] * cache.shape[1],
                        session=session, name=f"{name}.records{start}")
                    record_view = selected.view(-1, 1, RECORD_BYTES)
                    declared_pages = pages
                caps = dense_mla.Caps(mode="decode", q_dtype=torch.bfloat16, num_q_heads=heads,
                    max_total_q=rows, max_batch=rows, max_cache_tokens=TOPK, max_page_table_width=TOPK,
                    num_cache_pages=record_view.shape[0], **common)
                part["attention"] = PreparedDenseMLA(self.absorbed[start:end], record_view,
                    self.attended[start:end], declared_pages, counts, starts, caps=caps, scale=192 ** -.5,
                    session=session, name=f"{name}.attention{start}", workspace=workspace,
                    kv_scale=constants.scale, q_scale=constants.scale)
            else:
                total = heads * self.shards.world
                quantized = storage.buffer("query", (rows, heads, RECORD_BYTES), FP8)
                gathered = storage.buffer("gathered_query", (rows, total, RECORD_BYTES), FP8)
                partial = storage.buffer("partial", (rows, total, 512), torch.bfloat16)
                lse = storage.buffer("lse", (rows, total), torch.float32)
                part.update(quantized=quantized, gathered=gathered, partial=partial, lse=lse)
                part["gather"] = PreparedAllGather(quantized.view(rows, -1), gathered.view(rows, -1),
                    runtime=context.heads, session=session, coordinator=context.coordinator,
                    name=name + ".gather_heads")
                caps = dense_mla.Caps(mode="decode", q_dtype=FP8, num_q_heads=total,
                    max_total_q=rows, max_batch=rows, max_cache_tokens=TOPK, max_page_table_width=TOPK,
                    num_cache_pages=cache.shape[0] * cache.shape[1], **common)
                part["attention"] = PreparedDenseMLA(gathered, cache_records, partial,
                    slots, counts, starts, caps=caps, scale=192 ** -.5, session=session,
                    name=name + ".attention", workspace=workspace, lse=lse,
                    kv_scale=constants.scale, q_scale=constants.scale)
                lse_threads = 128 if self.shards.world in (4, 8) else 512
                lse_blocks = 64 if self.shards.world in (4, 8) else 8
                # Across hosts the combine exchanges head shards through the one RoCE runtime.
                staging = (remote_exchange(context.heads, self.shards.index, rows, total, 512, storage.buffer)
                           if self.remote else {})
                part["combine"] = PreparedLseReduceScatter(partial, lse, self.attended,
                    runtime=context.heads, session=session, coordinator=context.coordinator, name=name + ".combine",
                    threads=lse_threads, block_limit=lse_blocks, **staging)
            self.parts[rows] = part
        self.query_overlap = None
        if mode in ("decode", "verify") and len(self.parts) == 1 and workspace is not None and workspace.overlap:
            part, = self.parts.values()
            q_rows = self.absorbed.shape[0]
            # Both candidate transports consume the joined query before reusing the channel.
            part["gather"].dependencies.append(cache)
            part["selector"].merge.dependencies.append(part["gather"].output)
            send = storage.buffer("query_send", (q_rows, heads * RECORD_BYTES), FP8)
            self.query_overlap = ConcurrentAllGather(part["gather"], workspace=workspace, session=session,
                                                     parallel_plans=self.indexer.local_plans, send_buffer=send)
        self.history_overlap = (
            mode == "prefill"
            and self.remote
            and self.history is not None
            and self.indexer.sharded is not None
            and workspace is not None
            and workspace.overlap
        )
        if self.history_overlap:
            self.history.enable_concurrent(
                workspace=workspace,
                session=session,
                parallel_plans=self.indexer.sharded.local_plans,
            )

        self.functional(session=session)
        if self.history is not None:
            self.history.functional()
        for part in self.parts.values():
            if "gather" in part:
                part["gather"].functional(session=session)
            if mode == "prefill":
                part["attention"].functional(session=session, cache=None)
            else:
                part["attention"].functional(session=session)
                part["combine"].functional(session=session)
        if self.query_overlap is not None:
            self.query_overlap.functional(session=session)
        register_finalizer(session, self._release_dsa_examples)

    def _release_dsa_examples(self):
        self.slots = self.history_end = self.history_records = None
        for part in self.parts.values():
            for name in ("owners", "slots", "counts", "quantized", "gathered", "partial", "lse"):
                part.pop(name, None)

    def __call__(self, source, metadata=None, *, shared_index=None):
        return self._run(source, metadata, shared_index=shared_index, observe_selection=False).output

    def run_core(self, source, local, metadata, *, shared_index=None):
        """Run latent gather, sparse selection, and MLA core without the output projection."""
        result = self._run(source, metadata, shared_index=shared_index, observe_selection=False,
                           local=local, run_finish=False)
        return result.attended, result.projected.gate

    def _run(self, source, metadata, *, shared_index=None, observe_selection=True, local=None, run_finish=True):
        """Keep the full selected-ID list when a caller observes the sparse-attention stages."""
        if metadata is None:
            raise ValueError("sparse MLA execution requires invocation metadata")
        fuse_quant = self.mode != "prefill" and not observe_selection
        projected = (self.project(source, metadata, skip_tail_copy=fuse_quant) if local is None
                     else self.project_from_local(local, metadata, skip_tail_copy=fuse_quant))
        slots = (self.shards.token_slots(metadata.positions, metadata.token_page_table)
                 if shared_index is None else shared_index.slots)
        write_records(projected.latent, slots, self.cache.view(-1, RECORD_BYTES))
        pending = None
        if self.query_overlap is not None:
            quantized = (quantize_absorbed_with_rope(projected.absorbed, projected.rope)
                         if projected.rope is not None
                         else projected.absorbed.float().clamp(-448., 448.).to(FP8))
            pending = self.query_overlap.start(quantized.view(source.shape[0], -1), dependencies=(self.cache,))
        fuse_raw_weights = self.mode != "prefill" and not observe_selection and self.indexer.sharded is None
        query, weights = (self.indexer.project(source, projected.query_norm, metadata,
                                               scale_weights=not fuse_raw_weights)
                          if shared_index is None else
                          self.indexer.project(source, projected.query_norm, metadata, slots=slots,
                                               scale_weights=not fuse_raw_weights))
        history = None
        if self.history is not None or self.reuse_records:
            visible_end = (metadata.starts + metadata.lengths) * (metadata.lengths > 0)
        if self.history_overlap and not observe_selection:
            index_history = self.indexer.sharded.gather_history(metadata, end=visible_end)
            pending_history = self.history.start(
                metadata.page_table[0], visible_end, dependencies=(self.cache, index_history)
            )
            local_selected = self.indexer.sharded.score_local(query, weights, metadata, index_history)
            history = self.history.finish(pending_history, local_selected)
            selected_all = self.indexer.sharded.exchange_selected(
                local_selected, index_history, dependencies=(history,)
            )
        else:
            selected_all = None if self.indexer.sharded is None else self.indexer.sharded(query, weights, metadata)
            if self.history is not None:
                history = self.history(metadata.page_table[0], visible_end)
        if self.reuse_records:
            record_slab = torch.empty((self.slab_rows, RECORD_BYTES), dtype=FP8, device=source.device)
        single_bound = len(self.indexer.bounds) == 1
        attended = None if single_bound else torch.empty(
            (source.shape[0], self.heads, 512), dtype=source.dtype, device=source.device)
        for start, end in self.indexer.bounds:
            rows = end - start
            part = self.parts[rows]
            positions, tables = metadata.positions[start:end], metadata.token_page_table[start:end]
            gathered = partial = lse = index = selected_scores = None
            if self.mode == "prefill":
                quantized = None
            direct = part.get("local_slots")
            if direct is not None and direct.enabled and not observe_selection:
                ids, scores, *_ = part["selector"].score_local(query[start:end], weights[start:end],
                    positions, tables, shared_index=shared_index, raw_weights=fuse_raw_weights)
                if pending is not None:
                    gathered = self.query_overlap.finish(pending, scores)
                owners, slots, counts = direct(ids, scores, positions, tables,
                    dependencies=(self.cache,) if gathered is None else (self.cache, gathered))
                selected = None
            elif selected_all is not None:
                selected = selected_all[start:end]
            else:
                selector = part["selector"]
                index = (selector.prepare_local_result(query[start:end], weights[start:end], positions, tables,
                                                       raw_weights=fuse_raw_weights)
                         if shared_index is None else
                         selector.prepare_local_result(query[start:end], weights[start:end], positions, tables,
                                                       shared_index=shared_index, raw_weights=fuse_raw_weights))
                packed = index[0]
                if pending is not None:
                    gathered = self.query_overlap.finish(pending, packed)
                selected, selected_scores = selector.exchange_result(packed, positions,
                    dependencies=() if gathered is None else (gathered,))
            if selected is not None:
                owners = torch.empty((rows, TOPK), dtype=torch.int32, device=source.device)
                slots = torch.empty_like(owners)
                counts = torch.empty((rows,), dtype=torch.int32, device=source.device)
                selection_slots(selected, positions, tables, owners, slots, counts, self.shards,
                    self.cache.shape[0], local=self.mode != "prefill", global_records=history is not None,
                    logical_ids=self.reuse_records)
            if self.mode == "prefill":
                attention_deps = ()
                if self.reuse_records:
                    records = part["stage"](metadata.page_table[0], visible_end, owners, slots, counts,
                                            record_slab, first=start == 0)
                    pages = torch.where(visible_end <= self.slab_rows, owners.clamp_min(0), part["pages"])
                elif history is not None:
                    records = history
                    pages = slots.clamp_min(0)
                    if not self.remote:
                        attention_deps = (self.history.completed,)
                else:
                    records = part["gather"](owners, slots, counts)
                    pages = part["pages"]
                output = part["attention"](projected.absorbed[start:end],
                    cache=records.view(-1, 1, RECORD_BYTES), page_table=pages,
                    lengths=counts, starts=part["starts"], dependencies=attention_deps)
            else:
                if gathered is None:
                    quantized = (quantize_absorbed_with_rope(projected.absorbed[start:end], projected.rope[start:end])
                                 if projected.rope is not None
                                 else projected.absorbed[start:end].float().clamp(-448., 448.).to(FP8))
                    gathered = part["gather"](quantized.view(rows, -1), dependencies=(self.cache,))
                partial, lse = part["attention"](gathered.view(rows, self.heads * self.shards.world, RECORD_BYTES),
                    page_table=slots, lengths=counts, starts=part["starts"])
                output = part["combine"](partial, lse)
            if single_bound:
                attended = output
            else:
                attended[start:end].copy_(output)
        if self.reuse_records:
            # Observation consumers receive the owner rank for every compacted physical slot.
            owners = torch.where(owners >= 0, owners % self.shards.world, -1)
        last_stage = _AttentionStage(quantized, gathered, partial, lse, selected,
            selected_scores, owners, slots, counts, index)
        output = self.finish(attended, projected) if run_finish else None
        return _AttentionResult(output, projected, attended, last_stage)
