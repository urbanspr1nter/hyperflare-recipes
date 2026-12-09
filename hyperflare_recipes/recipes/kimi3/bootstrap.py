# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepare Kimi K3 text and image graphs with tensor-parallel decoder storage."""

import contextlib
from dataclasses import dataclass, field, fields as dataclass_fields, replace
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.distributed as dist

from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill, PromptScoring, prefill_graph_count, prefill_modes,
    prefill_variants, terminal_prefill_capacities,
)
from ignition.preparation import runtime_core_pb2 as contract_proto

from ignition.components.capacity import (
    batch_capacities, prefill_capacities, request_capacity,
    speculative_token_capacity, serving_modes,
)
from ignition.parameters import (
    PromptLogprobsParameters,
    SpeculationParameters,
    VisionParameters,
)
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.collectives import CollectivePreparation, create_roce_runtime
from hyperflare_recipes.components.collectives import create_all_gather_runtime, create_all_reduce_runtime, create_dma_all_reduce_runtime
from hyperflare_recipes.components.head_exchange import create_head_exchange, pack_width
from .routing import create_route_runtime
from ignition.preparation.rank_group import minimum_across_ranks
from ignition.preparation.capture import capture_forwards
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from hyperflare_recipes.components.image_specs import KIMI_MOONVIT_IMAGE_SPEC
from ignition.preparation.frontend import prepare_frontend
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.selection import BenchmarkSelection
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.preparation.tuning_replicas import TuningReplica
from ignition.progress import phase

from .config import DSparkConfig, ModelConfig, PAGE_TOKENS
from .recipe import Kimi3Parameters
from hyperflare_recipes.recipes.kimi31.dflash_config import DFlash2Config
from .contract import prepare as prepare_contract
from .decoder import DecoderStorage, PreparedDecoder, Scratch
from .pool import ContinuationPool, continuation_layout, page_bytes
from .weights import ModelWeights
from .vision import PATCH_CAPACITIES, FEATURES, HIDDEN, PreparedVision, VisionInputs, VisionScratch
from .vision_state import PreparedVisionGeneration
from ignition.components.vision_state import PrefillVisionInputs, VisionState
from ignition.preparation.bootstrap import BasePreparationConfig, validate_host_topology


# Most rows of one all-reduce; larger prefill reductions run in chunks of this many rows.
REDUCE_ROWS = 1024


def _default_parameters() -> Kimi3Parameters:
    return Kimi3Parameters(
        max_concurrency=4,
        max_concurrency_limit=64,
        prefill_chunk=4096,
        speculation=SpeculationParameters(
            draft_tokens=7,
            max_draft_tokens=7,
            token_capacity=128,
            packed_verification=True,
            graph_budget=64,
        ),
        vision=VisionParameters(separable_encoder=True),
        prompt_logprobs=PromptLogprobsParameters(),
    )


def target_tuning_identity(config, headers, world_size, *, online_mxfp8_scope="all", context_parallel_size=None,
                           extra_fields=None):
    """Scope kernel selections to target geometry, independently of attached drafts.

    The target-only descriptor retains its empty draft field. Each operator's
    encoded query, invocation and candidate programs distinguish additional
    draft shapes and arithmetic contracts inside the selection cache.
    """
    value = {
        "config": config.text, "headers": headers, "vision": config.vision,
        "draft": None, "world_size": world_size,
        "contract": "kimi3.graph-inputs.v1"}
    if online_mxfp8_scope != "all":
        value["online_mxfp8_scope"] = online_mxfp8_scope
    if context_parallel_size is not None and context_parallel_size != world_size:
        value["context_parallel_size"] = context_parallel_size
    if extra_fields:
        value.update(extra_fields)
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PreparationConfig(BasePreparationConfig):
    parameters: Kimi3Parameters = field(default_factory=_default_parameters)
    devices: tuple[int, ...] = tuple(range(16))
    # Each rank's host when ranks run on separate hosts; devices are then host-local ordinals.
    hosts: tuple[str, ...] | None = None
    context: int = 1048576
    benchmark_selection: BenchmarkSelection | None = None
    # Learned draft checkpoint selected by the recipe's speculation method.
    draft_checkpoint: Path | None = None
    # The draft's directory within the target checkpoint when the checkpoint carries it. Each rank then
    # reads the draft through its own snapshot: a peer on another host holds the checkpoint's metadata
    # at its own path and reads tensors from rank zero.
    draft_directory: str | None = None
    # Recipe-owned serving metadata travels with each rank's preparation configuration.
    sampling_defaults: dict | None = None
    frontend_template: str | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def draft_head_quantization(self) -> str | None:
        dq = getattr(self.parameters, "draft_quantization", None)
        return None if dq is None else dq.draft_head_quantization

    @property
    def draft_body_quantization(self) -> str | None:
        dq = getattr(self.parameters, "draft_quantization", None)
        return None if dq is None else dq.draft_body_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        dq = getattr(self.parameters, "draft_quantization", None)
        return None if dq is None else dq.markov_head_quantization

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def speculative_graph_budget(self) -> int:
        if self.parameters.speculation is None or self.parameters.speculation.graph_budget is None:
            return 64
        return self.parameters.speculation.graph_budget

    @property
    def online_mxfp8(self) -> bool:
        return self.parameters.online_mxfp8.enabled

    @property
    def online_mxfp8_scope(self) -> str:
        return self.parameters.online_mxfp8.effective_scope

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def row_shard_prefill(self) -> bool:
        return self.parameters.row_shard_prefill

    @property
    def tiered_moe_offload(self):
        return self.parameters.tiered_moe_offload

    @property
    def context_parallel(self) -> bool:
        return self.parameters.context_parallel.enabled

    @property
    def context_parallel_size(self) -> int:
        return self.parameters.context_parallel.effective_size(len(self.devices))

    @property
    def vision(self) -> bool:
        return self.parameters.vision is not None and not self.parameters.vision.language_model_only

    @property
    def spans_hosts(self) -> bool:
        """Whether ranks run on separate hosts, which share no memory and exchange over one RoCE runtime."""
        return self.hosts is not None and len(set(self.hosts)) > 1

    def __post_init__(self):
        if not isinstance(self.parameters, Kimi3Parameters):
            raise TypeError("Kimi PreparationConfig requires Kimi3Parameters")
        if self.markov_head_quantization is not None and (
                self.markov_head_quantization != "fp8" or self.speculative_method != "dspark"):
            raise ValueError("row-scaled FP8 Markov weights require the sliding-window DSpark method")
        if self.mtp_only and (not self.drafting
                or max(self.speculative_widths, default=1) <= 1 or self.speculative_fixed_width == 1):
            raise ValueError("--mtp-only requires enabled learned speculation with positive draft depth")
        if self.draft_head_quantization not in (None, "mxfp8", "nvfp4"):
            raise ValueError("Kimi draft head conversion must be mxfp8 or nvfp4")
        if self.draft_head_quantization is not None and not self.drafting:
            raise ValueError("Kimi draft head conversion requires draft weights")
        if self.draft_body_quantization not in (None, "mxfp8"):
            raise ValueError("Kimi draft body conversion must be omitted or mxfp8")
        if self.draft_body_quantization is not None and not self.drafting:
            raise ValueError("Kimi draft body conversion requires draft weights")
        if self.online_mxfp8_scope not in ("all", "kda-input", "kda-all"):
            raise ValueError("online MXFP8 scope must be all, kda-input, or kda-all")
        if self.online_mxfp8_scope != "all" and not self.online_mxfp8:
            raise ValueError("online MXFP8 scope requires online conversion")
        if self.speculative_widths and max(self.speculative_widths) > 8:
            raise ValueError("Kimi K3 draft model supports at most seven draft tokens")
        validate_host_topology(self.roce_ring, self.roce_chain, self.hosts)
        placements = tuple(zip(self.hosts or ("",) * len(self.devices), self.devices))
        # Ranks on one host exchange through PCIe island topologies of eight or sixteen GPUs. Ranks on
        # separate hosts exchange through one RoCE runtime, which also joins four.
        counts = (4, 8, 16) if self.spans_hosts else (8, 16)
        if (len(self.devices) not in counts or len(set(placements)) != len(self.devices)
                or self.hosts is not None and (not isinstance(self.hosts, tuple) or len(self.hosts) != len(self.devices))
                or any(d < 0 for d in self.devices)):
            raise ValueError("Kimi preparation requires eight or sixteen distinct GPUs on one host,"
                             " or four, eight or sixteen hosts")
        if self.context_parallel_size not in (4, 8, 16) or self.context_parallel_size > len(self.devices):
            raise ValueError("Kimi context parallelism requires DCP4, DCP8 or DCP16 within the GPU count")
        if self.tiered_moe_offload.enabled and self.row_shard_prefill:
            raise ValueError("tiered_moe_offload cannot accompany row_shard_prefill")
        if self.spans_hosts:
            # Separate hosts share no memory and carry one RoCE runtime for the whole rank group.
            if self.roce_ring or self.roce_chain:
                raise ValueError("Kimi preparation across hosts requires a switched fabric: omit --roce-ring and --roce-chain")
            if self.context_parallel and self.context_parallel_size != len(self.devices):
                if not (len(self.devices) == 16 and self.context_parallel_size == 8):
                    raise ValueError("Kimi context parallelism across hosts must span every rank, or use DCP8 at TP16")
            if self.row_shard_prefill and len(self.devices) != 16:
                raise ValueError("--row-shard-prefill across hosts requires 16 hosts (TP16)")
            if self.tiered_moe_offload.enabled:
                raise ValueError("--enable-offload requires GPUs on one host")
        request_capacity(self.max_active)
        selection = self.benchmark_selection
        if selection is not None:
            if (not self.drafting and not selection.prefill_chunk) or self.prompt_logprobs or selection.speculation_study:
                raise ValueError("Kimi benchmark preparation requires complete unscored text graphs")
            if selection.max_batch > self.max_active or (not selection.prefill_chunk
                    and not set(selection.selected_verification_widths) <= set(self.speculative_widths)):
                raise ValueError("benchmark shapes exceed the configured request or width capacities")
            if selection.required_context > self.context:
                raise ValueError("benchmark workload and output allowance must fit the context")
            if selection.prefill_chunk and selection.prefill_chunk != self.prefill_chunk_size:
                raise ValueError("benchmark chunk must match the prepared prefill chunk")
            if (not selection.prefill_chunk and self.speculative_token_capacity is not None
                    and selection.max_batch * selection.width > self.speculative_token_capacity):
                raise ValueError("benchmark shapes exceed the speculative token capacity")
        if self.drafting:
            if not self.speculative_widths or not set(self.speculative_widths) <= set(range(1, 9)):
                raise ValueError("Kimi K3 drafts verify one through eight rows per request")
            if self.speculative_fixed_width is not None and self.speculative_fixed_width not in self.speculative_widths:
                raise ValueError("fixed verification width must belong to the captured widths")
            _ = self.speculative_round_shapes
        if not self.page_tokens <= self.context <= 1048576 or self.context % self.page_tokens:
            raise ValueError(f"Kimi K3 context must be {self.page_tokens}-aligned in [{self.page_tokens},1048576]")
        if not 128 <= self.prefill_chunk_size <= self.context or self.prefill_chunk_size % 128:
            raise ValueError("Kimi K3 prefill chunk must be 128-aligned and fit the context")
        if self.snapshot_budget_bytes <= 0 or self.headroom_bytes < 0:
            raise ValueError("snapshot budget must be positive and headroom nonnegative")

    @property
    def drafting(self):
        return self.parameters.speculation is not None and self.draft_checkpoint is not None

    @property
    def page_tokens(self):
        """Global positions per KV page: PAGE_TOKENS local records on each rank that shares the context."""
        return PAGE_TOKENS * (self.context_parallel_size if self.context_parallel else 1)

    @property
    def preparation_pages(self):
        """Back tuning and selected benchmark contexts before sharing peer mappings."""
        pages = -(-self.prefill_chunk_size // self.page_tokens) + 2 * request_capacity(self.max_active)
        if self.benchmark_selection is not None:
            pages = max(pages, self.benchmark_selection.physical_pages(self.page_tokens))
        return pages

    @property
    def tuning_state_rows(self):
        """Null and live decode rows, or one prefill row and its checkpoint."""
        return max(3, 1 + request_capacity(self.max_active))

    @property
    def speculative_round_shapes(self):
        from ignition.components.capacity import parallel_speculative_shapes

        if self.benchmark_selection is not None:
            return self.benchmark_selection.speculative_round_shapes
        return parallel_speculative_shapes(self.max_active, self.speculative_widths,
            self.speculative_token_capacity, self.speculative_graph_budget,
            fixed_width=self.speculative_fixed_width) if self.drafting else ()

    @property
    def decode_tokens(self):
        return max((packed for _, _, packed in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def dcp_reduction_elements(self):
        """BF16 elements for staged signals and byte-exact selected-ID broadcasts."""
        # Each of the 2048 selected int32 IDs expands to four BF16 byte values.
        return max(8, self.decode_tokens * 2048 * 4)

    @property
    def decode_samples(self):
        return max((batch * width for batch, width, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def draft_tokens(self):
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def completion_token_capacity(self):
        return max((width for _, width, _ in self.speculative_round_shapes), default=1)


def remote_gather_bytes(config, model, world, *, slots, max_tokens):
    """Bytes of the largest contribution one rank makes to a fixed-size gather across hosts.

    One RoCE runtime carries every gather. Components that chunk a prefill gather stay within this
    capacity; the others gather whole prefill chunks, which these sizes count.
    Its receive slots hold at least 2 MiB, the least a one-shot reduction registers.
    """
    from .dcp import RECORD_BYTES
    from hyperflare_recipes.recipes.kimi31.dcp import TOPK

    text = model.text
    heads = text["num_attention_heads"] // world
    latent = -(-((text["q_lora_rank"] + text["kv_lora_rank"] + text["qk_rope_head_dim"]) // world) // 8) * 8
    samples = max(config.decode_samples, slots * (config.draft_tokens or 1))
    exchange = max(config.decode_tokens, slots * config.draft_tokens)
    draft_context = 0
    if config.drafting and isinstance(model.draft, DFlash2Config):
        draft_context = (model.draft.layers * RECORD_BYTES // world + 7) // 8 * 8
    # Head combination gathers packs only when one row of weighted FP32 partials exceeds the pipelined
    # capacity, which holds one prefill chunk of hidden states; otherwise it gathers FP32 LSEs.
    packs = exchange * pack_width(world, heads * world, 512)
    if heads * world * 512 * 2 <= max_tokens * model.hidden:
        packs = exchange * heads * world * 2
    elements = max(
        max_tokens * max(model.hidden // world, draft_context),  # embeddings and draft context projections
        max_tokens * latent,  # query and KV latent rows
        max_tokens * (text["routed_expert_hidden_size"] + 2 * text["num_experts"]) // world,  # routes
        samples * model.vocabulary // world,  # logits
        slots * 2 * model.vocabulary // world,  # FP32 Markov logits
        exchange * heads * RECORD_BYTES,  # absorbed query heads, BF16 in the draft
        packs,  # packs of partial outputs and their LSE, or the LSEs alone
        config.decode_tokens * TOPK * 4,  # FP32 candidate scores and IDs
        -(-config.prefill_chunk_size // world) * TOPK * 2,  # selected IDs
    )
    return max(2 << 20, -(-2 * elements // 16) * 16)


def remote_dcp_gather_bytes(config, model, world, dcp_size, *, slots):
    """Bytes of the largest per-rank contribution on a switch-local DCP subgroup RoCE runtime."""
    from .dcp import RECORD_BYTES
    from hyperflare_recipes.recipes.kimi31.dcp import TOPK

    heads = model.text["num_attention_heads"] // world
    dcp_heads = heads * dcp_size
    exchange = max(config.decode_tokens, slots * config.draft_tokens)
    elements = max(
        exchange * heads * RECORD_BYTES,  # absorbed query heads (FP8; 2x margin)
        exchange * dcp_heads * 2,  # FP32 LSEs (4 bytes = 2 BF16 elements each)
        config.decode_tokens * TOPK * 4,  # FP32 candidate scores and int32 IDs
        -(-config.prefill_chunk_size // dcp_size) * TOPK * 2,  # prefill selected int32 IDs
    )
    return max(2 << 20, -(-2 * elements // 16) * 16)


def _benchmark_state(buffers, pool, requests, speculation):
    state = {name: tensor for name, tensor in buffers.items() if name != "state_pool"}
    state["state_pool"] = pool.backing[:int(pool.memory_capacity[0].item())]
    pages = int(pool.memory_capacity[1].item())
    state.update((f"cache.{name}", tensor[:pages]) for name, tensor in pool.pages.items())
    state.update((f"request.{field.name}", getattr(requests, field.name)) for field in dataclass_fields(requests))
    if speculation is not None:
        state.update((f"speculation.rng.{field.name}", getattr(speculation.rng, field.name))
                     for field in dataclass_fields(speculation.rng))
        state.update({"speculation.generation": speculation.generation, "speculation.offset": speculation.offset})
    return state


def _register_speculative_graphs(speculation, shapes, inputs, register):
    """Register every packed graph with its own draft vocabulary prefix."""
    from functools import partial
    import gc
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    for batch, width, packed in sorted(shapes, key=lambda shape: (shape[2], shape[0]), reverse=True):
        name = f"speculative{batch}x{width}-tokens{packed}"
        round_forwards = speculation.forwards
        if (batch == 1 and 1 < packed < width and getattr(speculation, "block_proposal_broadcast", False)
                and isinstance(speculation.weights.config.draft, DSparkConfig)):
            # Preserve the complete local GEMM. Only this prefix enters the fused sampler.
            round_forwards = replace(round_forwards, draft=partial(round_forwards.draft, gather_rows=packed - 1))
        operation = PreparedParallelDraftRound(speculation, batch, width, name, target_token_capacity=packed,
                                              forwards=round_forwards)
        operation.prepare()
        register(name, operation, "speculative", batch, width, (*inputs.buffers(), "sampling_grammar_mask"),
                 enabled=True, packed_tokens=packed)
        gc.collect()
        torch.cuda.empty_cache()


@torch.no_grad()
@with_autotune_effort
def prepare_rank(snapshot, config, *, rank, group, progress=None, core_storage):
    snapshot = Path(snapshot).resolve()
    model_config = ModelConfig.load(snapshot)
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(snapshot, config.context, recipe="Kimi")
    if model_config.dsa is None and config.spans_hosts:
        raise ValueError("Kimi K3 preparation requires GPUs on one host: only Kimi K3.1 gathers prefill context across hosts")
    if model_config.dsa is not None:
        if not config.context_parallel:
            raise ValueError("Kimi K3.1 preparation requires context parallelism")
        if config.sampling_defaults is None or config.frontend_template is None:
            raise ValueError("Kimi K3.1 preparation requires recipe sampling defaults and a frontend template")
    shard = TensorParallelShard(rank, len(config.devices))
    device = torch.device("cuda", config.devices[rank])
    torch.cuda.set_device(device)
    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [shard.header_sha256 for shard in manifest.shards]
    from hyperflare_recipes.components.tiered_moe_offload import TieredMoeAttachment

    text_cfg = model_config.text
    num_moe_layers = int(text_cfg["num_hidden_layers"]) - int(text_cfg["first_k_dense_replace"])
    tiered = TieredMoeAttachment.configure(
        config.tiered_moe_offload,
        model_tag="kimi31" if model_config.dsa is not None else "kimi3",
        num_layers=num_moe_layers,
        num_experts=int(text_cfg["num_experts"]),
        hidden_size=int(text_cfg["hidden_size"]),
        intermediate_size=int(text_cfg["moe_intermediate_size"]) // shard.world_size,
        top_k=int(text_cfg["num_experts_per_token"]),
        kernel_cache=config.kernel_cache,
        checkpoint_key=TieredMoeAttachment.checkpoint_key_for(manifest),
        s_active_decode=128,
        s_active_prefill=128,
        max_decode_tokens=16,
        router_score_mode="sigmoid",
        k_dma=1,
        k_nvme=2,
        rank=shard.rank,
        world_size=shard.world_size,
    )
    replicate_routers = bool(tiered.enabled and tiered.config is not None and tiered.config.predictor_mode != "none")
    draft_checkpoint = config.draft_checkpoint
    if draft_checkpoint is not None and config.draft_directory is not None:
        draft_checkpoint = str(snapshot / config.draft_directory)
    with core_storage.transient():
        # Ranks on separate hosts cannot stage checkpoint tensors for each other through CUDA IPC.
        peers = (None if group is None or core_storage.peer_storage is None or config.spans_hosts
                 else (group, core_storage.peer_storage))
        weights = ModelWeights.load(manifest, device, shard=shard, progress=progress, online_mxfp8=config.online_mxfp8, online_mxfp8_scope=config.online_mxfp8_scope,
                                    draft_checkpoint=draft_checkpoint, peers=peers,
                                    vision=config.vision,
                                    vision_tp=not config.spans_hosts,
                                    draft_head_quantization=config.draft_head_quantization,
                                    draft_body_quantization=config.draft_body_quantization,
                                    markov_head_quantization=config.markov_head_quantization,
                                    speculative_method=config.speculative_method,
                                    offload_packer=tiered.packer,
                                    share_expert_slabs=tiered.shares_resident_slabs,
                                    replicate_routers=replicate_routers)
        del manifest
        release_unused()
    if tiered.enabled:
        first_moe = int(weights.config.text["first_k_dense_replace"])
        moe_layers = weights.layers[first_moe:]
        if replicate_routers:
            tiered.bind_routers(
                tuple(layer["full_router"] for layer in moe_layers),
                router_biases=tuple(layer["correction"] for layer in moe_layers),
                device=device,
                core_storage=core_storage,
            )
        else:
            tiered.bind_routers((), router_biases=None, device=device, core_storage=core_storage)
    elif tiered.shares_resident_slabs:
        tiered.bind_weights(weights, device=device, core_storage=core_storage)
    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient())
    layout = continuation_layout(weights.config, shard.world_size, speculative_tokens=config.draft_tokens)
    snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
    if snapshots < 1:
        raise ValueError("snapshot budget must hold a complete Kimi K3 continuation")
    slots, blocks = request_capacity(config.max_active), config.context // config.page_tokens
    drafting = weights.draft is not None
    max_tokens = max(config.prefill_chunk_size, config.decode_tokens)
    state_rows = slots + snapshots
    capture_state_rows = min(state_rows + 1, 1 + 2 * slots)
    pages = config.preparation_pages
    total_memory = minimum_across_ranks(torch.cuda.mem_get_info(device)[1], group)
    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.for_model(weights.config, shard.world_size, state_rows + 1, pages, device,
            speculative_tokens=config.draft_tokens, storage=core_storage,
            maximum_pages=total_memory // page_bytes(weights.config),
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(capture_state_rows, config.tuning_state_rows))
        vocabulary = weights.config.vocabulary
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(max_tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device)
        coordinator = CollectivePreparation(group)
        is_exl3 = weights.config.text.get("quantization_config", {}).get("quant_method") == "exl3"
        if coordinator.spans_hosts:
            # Separate hosts share no memory. When DCP spans the whole cluster, one RoCE runtime
            # carries every reduction and gather. With hybrid DCP8 at TP16, a second switch-local
            # RoCE communicator carries all DSA context collectives (heads, LSE, candidates,
            # selections, and gated history) without crossing the inter-switch uplink.
            from hyperflare_recipes.recipes.kimi31.dcp import (
                PREFILL_ROWS, TWO_SHOT_BYTES, AttentionConstants, ContextParallel, TOPK,
            )
            from .dcp import RECORD_BYTES, ContextShards

            hybrid_dcp = config.context_parallel and config.context_parallel_size < shard.world_size
            tp_comm_kwargs = (
                dict(communicator_id=f"tp{shard.world_size}", members=tuple(range(shard.world_size)))
                if hybrid_dcp
                else {}
            )
            collective = create_roce_runtime(group, device, max_tokens=config.decode_tokens,
                pipe_tokens=max_tokens, hidden_size=weights.config.hidden,
                gather_bytes=remote_gather_bytes(config, weights.config, shard.world_size, slots=slots,
                                                 max_tokens=max_tokens),
                core_storage=core_storage, two_shot_bytes=TWO_SHOT_BYTES.get(shard.world_size),
                **tp_comm_kwargs)
            prefill_collective = router_collective = route_collective = None
            vocabulary_collective = embedding_collective = prefill_route_collective = collective
            latent_runtimes = (collective,)
            context_collective = markov_collective = draft_context_collective = convolution_collective = None
            if drafting:
                context_collective = collective
                if isinstance(weights.config.draft, DFlash2Config):
                    draft_context_collective = convolution_collective = collective
                elif config.markov_head_quantization is None:
                    markov_collective = collective
            if hybrid_dcp:
                size = config.context_parallel_size
                dcp_groups = tuple(
                    dist.new_group(ranks=list(range(start, start + size)), backend=dist.get_backend(group))
                    for start in range(0, shard.world_size, size)
                )
                for start, subgroup in zip(range(0, shard.world_size, size), dcp_groups, strict=True):
                    coordinator.register_group(tuple(range(start, start + size)), subgroup)
                group_index = rank // size
                dcp_group = dcp_groups[group_index]
                dcp_rank = rank % size
                dcp_members = tuple(range(group_index * size, (group_index + 1) * size))
                dcp_heads = weights.config.text["num_attention_heads"] * size // shard.world_size
                dcp_exchange = max(config.decode_tokens, slots * config.draft_tokens)
                dcp_pipe_bytes = max(
                    size * (-(-config.prefill_chunk_size // size)) * TOPK * 4,
                    dcp_exchange * dcp_heads * 512 * 4,
                    4 << 20,
                )
                dcp_collective = create_roce_runtime(
                    dcp_group, device, max_tokens=1,
                    pipe_tokens=-(-dcp_pipe_bytes // 8192), hidden_size=4096,
                    gather_bytes=remote_dcp_gather_bytes(config, weights.config, shard.world_size, size, slots=slots),
                    core_storage=core_storage, two_shot_bytes=TWO_SHOT_BYTES.get(size),
                    communicator_id=f"dcp{size}-{dcp_members[0]}", members=dcp_members,
                )
                context = ContextParallel(ContextShards.on(dcp_rank, size, device), heads=dcp_collective,
                    coordinator=coordinator, peers=None,
                    attention_constants=AttentionConstants.allocate(
                        device, query_capacity=config.decode_tokens, prefill_rows=PREFILL_ROWS),
                    candidates=dcp_collective, selections=dcp_collective, remote=True, records=dcp_collective,
                    groups=dcp_groups)
            else:
                dcp_collective = collective
                context = ContextParallel(ContextShards.on(rank, shard.world_size, device), heads=collective,
                    coordinator=coordinator, peers=None,
                    attention_constants=AttentionConstants.allocate(
                        device, query_capacity=config.decode_tokens, prefill_rows=PREFILL_ROWS),
                    candidates=collective, selections=collective, remote=True, records=collective)
        else:
            dcp_collective = None
            # Prefill activations reduce in chunks of the rows decode and verification already need a channel for: a
            # channel sized for whole prefill chunks would stage 448 MiB per rank for 4096 rows. With row-sharded
            # prefill at TP16, the 2048-row island channel serves hidden RS/AG, expert RS/A2A, and paired route gathers.
            # Tight-VRAM TP8 EXL3 uses 256-row chunks with ConcurrentChunkedAllReduce to preserve prefill overlap.
            base_reduce_rows = 256 if is_exl3 and shard.world_size <= 8 else REDUCE_ROWS
            channel_rows = max(min(max_tokens, base_reduce_rows), config.decode_tokens)
            reduce_rows = max(min(max_tokens, 2 * REDUCE_ROWS if config.row_shard_prefill else base_reduce_rows),
                              config.decode_tokens)
            dcp_threads = 0 if weights.config.dsa is not None else 512
            dcp_block_limit = 0 if weights.config.dsa is not None else 8
            all_reduce_kwargs = dict(
                algorithm_override="island_rs",
                hierarchical_deferred_consumption=True,
                hierarchical_threads=256,
            )
            dcp_kwargs = dict(threads=dcp_threads, block_limit=dcp_block_limit)
            collective = create_all_reduce_runtime(group, device, max_tokens=reduce_rows,
                hidden_size=weights.config.hidden, ipc=core_storage.peer_storage, **all_reduce_kwargs)
            prefill_collective = None
            vocabulary_collective = create_all_gather_runtime(group, device,
                max_rows=max(config.decode_samples, slots * (config.draft_tokens or 1)),
                columns=weights.config.vocabulary, ipc=core_storage.peer_storage, **dcp_kwargs)
            # Prefill rows beyond a channel's capacity gather in chunks, as they reduce.
            embedding_collective = create_all_gather_runtime(group, device, max_rows=channel_rows,
                columns=weights.config.hidden, ipc=core_storage.peer_storage, **dcp_kwargs)
            context_collective = markov_collective = draft_context_collective = convolution_collective = None
            if drafting:
                # Embedding lookup and accepted-feature projection run serially,
                # gathering the same hidden-column partitions.
                context_collective = embedding_collective
                if isinstance(weights.config.draft, DFlash2Config):
                    draft_context_collective = create_head_exchange(group, device, max_rows=channel_rows,
                        heads=shard.world_size, head_dim=(weights.config.draft.layers*576//shard.world_size+7)//8*8,
                        ipc=core_storage.peer_storage, **dcp_kwargs)
                    convolution_collective = create_head_exchange(group, device,
                        max_rows=slots*(config.draft_tokens+1), heads=shard.world_size,
                        head_dim=4*weights.config.hidden//16//shard.world_size, ipc=core_storage.peer_storage,
                        **dcp_kwargs)
                elif config.markov_head_quantization is None:
                    markov_collective = create_all_gather_runtime(group, device, max_rows=slots,
                        columns=2 * weights.config.vocabulary, ipc=core_storage.peer_storage, **dcp_kwargs)
            router_collective = (None if shard.world_size > 1 else
                create_all_gather_runtime(group, device, max_rows=channel_rows,
                    columns=2 * shard.world_size * ((weights.config.text["num_experts"] // shard.world_size + 31) // 32 * 32),
                    ipc=core_storage.peer_storage, **dcp_kwargs))
            route_collective = (create_route_runtime(group, device, ipc=core_storage.peer_storage, **dcp_kwargs)
                                if shard.world_size > 1 else None)
            prefill_route_collective = (
                collective
                if (config.row_shard_prefill and shard.world_size == 16 and max_tokens >= 1024
                    and collective.island_rs is not None)
                else (create_head_exchange(group, device, max_rows=channel_rows,
                    heads=shard.world_size,
                    head_dim=(weights.config.text["routed_expert_hidden_size"] + 2 * weights.config.text["num_experts"]) // shard.world_size,
                    ipc=core_storage.peer_storage, **dcp_kwargs) if shard.world_size > 1 else None)
            )
            dcp_group, dcp_rank, dcp_reduction, dcp_groups = group, rank, collective, ()
            dcp_ipc = core_storage.peer_storage
            if config.context_parallel and config.context_parallel_size < shard.world_size:
                # Every rank creates both contiguous groups in the same order. Each DCP8 group covers the
                # whole context for its own TP16 head partition; the other group owns the remaining heads.
                size = config.context_parallel_size
                dcp_groups = tuple(dist.new_group(ranks=list(range(start, start + size)), backend=dist.get_backend(group))
                                   for start in range(0, shard.world_size, size))
                for start, subgroup in zip(range(0, shard.world_size, size), dcp_groups, strict=True):
                    coordinator.register_group(tuple(range(start, start + size)), subgroup)
                dcp_group = dcp_groups[rank // size]
                dcp_rank = rank % size
                dcp_ipc = core_storage.peer_storage.for_group(dcp_group)
                # Full hidden activations use the TP16 runtime above. Hybrid DCP reductions carry only
                # staged 1x8 signals and selected-ID bytes expanded to BF16, so avoid another hidden-sized channel.
                dcp_reduction = create_all_reduce_runtime(dcp_group, device,
                    max_tokens=1, hidden_size=config.dcp_reduction_elements, ipc=dcp_ipc, **all_reduce_kwargs)
            context = None
            if config.context_parallel and shard.world_size > 1:
                from .dcp import RECORD_BYTES, ContextParallel, ContextShards

                extra = {"groups": dcp_groups}
                if weights.config.dsa is not None:
                    from hyperflare_recipes.recipes.kimi31.dcp import AttentionConstants, ContextParallel, PREFILL_ROWS

                    dsa_prefill_rows = 64 if is_exl3 and shard.world_size <= 8 else PREFILL_ROWS
                    extra["prefill_rows"] = dsa_prefill_rows
                    extra["attention_constants"] = AttentionConstants.allocate(
                        device, query_capacity=config.decode_tokens, prefill_rows=dsa_prefill_rows)
                    extra["candidates"] = create_head_exchange(dcp_group, device,
                        max_rows=max(min(config.prefill_chunk_size, dsa_prefill_rows), config.decode_tokens),
                        heads=config.context_parallel_size, head_dim=8192, ipc=dcp_ipc, **dcp_kwargs)
                    if drafting and config.compile_decoder and config.autotune_effort != "off":
                        from b12x.comm.pcie.pcie_dcp_topk import PCIeDCPTopKOwnerExchange

                        from hyperflare_recipes.components.published_candidates import PublishedCandidateStorage

                        extra["candidate_owners"] = PCIeDCPTopKOwnerExchange.from_exchange_group(
                            exchange_group=dcp_group, device=device, max_rows=config.draft_tokens + 1,
                            topk=2048, stream_affine=False, ipc=dcp_ipc)
                        if config.prefill_chunk_size >= 2 * config.context_parallel_size:
                            extra["published_candidates"] = PublishedCandidateStorage(dcp_group, device,
                                min(config.prefill_chunk_size, dsa_prefill_rows), 2048, ipc=dcp_ipc)
                # Each DCP group gathers the TP16 head partition owned by that group and combines its partial outputs.
                heads = weights.config.text["num_attention_heads"]
                context = ContextParallel(ContextShards.on(dcp_rank, config.context_parallel_size, device),
                    heads=create_head_exchange(dcp_group, device, max_rows=max(config.decode_tokens, slots * config.draft_tokens),
                                               heads=heads * config.context_parallel_size // shard.world_size,
                                               head_dim=512, query_head_dim=RECORD_BYTES, ipc=dcp_ipc, **dcp_kwargs),
                    coordinator=coordinator, peers=pool.share_pages(core_storage, dcp_group), slab=None, **extra)
                if weights.config.dsa is not None and config.prefill_chunk_size >= 2560:
                    from hyperflare_recipes.components.shared_pages import SharedPages

                    staging = SharedPages(dcp_group, device, config.context // config.context_parallel_size * RECORD_BYTES,
                                          ipc=dcp_ipc)
                    index_staging = SharedPages(dcp_group, device, config.context // config.context_parallel_size * 132,
                                                ipc=dcp_ipc)
                    context = replace(context, staging=staging, stage_runtime=dcp_reduction,
                        stage_signals=tuple(torch.zeros((1, 8), dtype=torch.bfloat16, device=device) for _ in range(4)),
                        index_staging=index_staging,
                        index_signals=tuple(torch.zeros((1, 8), dtype=torch.bfloat16, device=device) for _ in range(4)),
                        selections=create_head_exchange(dcp_group, device,
                            max_rows=-(-config.prefill_chunk_size // config.context_parallel_size),
                            heads=config.context_parallel_size, head_dim=4096, ipc=dcp_ipc))
                if getattr(context, "candidate_owners", None) is not None:
                    from hyperflare_recipes.recipes.kimi31.selection_tuning import CandidateSelectionTuning

                    context = replace(context, selection_tuning=CandidateSelectionTuning(
                        context, dcp_reduction, cache_root=config.kernel_cache))
            # Every MLA step gathers each rank's query and KV latent rows, padded to 16 bytes: one exchange for up to
            # eight rows, as vLLM's b12x latent transport carries, and one that prefill steps use in chunks.
            text = weights.config.text
            latent = (text["q_lora_rank"] + text["kv_lora_rank"] + text["qk_rope_head_dim"]) // shard.world_size
            latent_runtimes = tuple(create_head_exchange(group, device, max_rows=rows, heads=shard.world_size,
                                                         head_dim=-(-latent // 8) * 8, ipc=core_storage.peer_storage)
                                    for rows in sorted({min(8, max_tokens), channel_rows}))
        tuning_identity = target_tuning_identity(weights.config, headers, shard.world_size,
            online_mxfp8_scope=config.online_mxfp8_scope, context_parallel_size=config.context_parallel_size)
        identity = target_tuning_identity(weights.config, headers, shard.world_size,
            online_mxfp8_scope=config.online_mxfp8_scope, context_parallel_size=config.context_parallel_size,
            extra_fields=tiered.identity_fields())
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers, autotune_effort=config.autotune_effort, tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations, lock_gpu_clocks=config.lock_gpu_clocks,
            device=device, checkpoint=tuning_identity, forward_namespace=tiered.identity_fields(),
            workload_schema="kimi3", numerical_policy="default", coordinator=coordinator,
            headroom_bytes=config.headroom_bytes, benchmark_storage=core_storage)
        session.__enter__()
        register_benchmark_state(session, pool.reserved_backing, storage=pool.reserved_backing,
                                 restore=pool.clear_for_preparation)
        if drafting and slots + 1 != pool.reserved_backing.shape[0]:
            spec_backing = pool.reserved_backing[:slots + 1]
            register_benchmark_state(session, spec_backing, storage=spec_backing,
                                     restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        from .examples import ExampleArena
        _example_arena = ExampleArena(
            device,
            800 << 20,
            namespace_bases={
                "vision": (0, 800 << 20),
                "common": (0, 416 << 20),
                "kda": (416 << 20, 800 << 20),
                "dsa": (416 << 20, 800 << 20),
            },
        )
        examples = {
            "__arena__": _example_arena,
            "index": {"__arena__": _example_arena},
            "selected_attention": {"__arena__": _example_arena},
        }
        deferred_pool = core_storage.scratch_pool()
        patches = PATCH_CAPACITIES if config.vision and config.benchmark_selection is None else ()
        prefill_storage = Scratch.allocate(config.prefill_chunk_size, 1, weights.config,
                                          shard.world_size, device, examples=examples)
        decode_storage = Scratch.allocate(config.decode_tokens, config.decode_samples, weights.config,
                                         shard.world_size, device, examples=examples)
        vision_storage = {}
        if context is not None and weights.config.dsa is None:
            from .dcp import CONTEXT_WINDOW, RECORD_BYTES

            window = min(CONTEXT_WINDOW, config.context)
            context = replace(context, window=window, slab=torch.zeros(
                (window + config.prefill_chunk_size, RECORD_BYTES), dtype=torch.float8_e4m3fn, device=device))
        if context is not None and (getattr(context, "staging", None) is not None
                                    or getattr(context, "remote", False)):
            context = replace(context,
                staged_records=torch.zeros((config.context, RECORD_BYTES), dtype=torch.float8_e4m3fn, device=device),
                index_records=torch.zeros((config.context // 64, 64 * 132), dtype=torch.uint8, device=device),
                index_columns=torch.arange(config.context // 64, dtype=torch.int32, device=device))
        vision_inputs = vision_prefill = vision_state = None
        if patches:
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            # Uploads and published image features are unused by private tuning
            # fixtures. Retain addresses while releasing their physical backing.
            with deferred_pool:
                vision_inputs = VisionInputs.allocate(device, max_patches=patches[-1])
                vision_state = VisionState(inputs, vision_prefill, requests, image_slots=config.image_concurrency,
                                           image_token=163605, features=FEATURES, hidden=HIDDEN // shard.world_size)
        vision_buffers = {} if not patches else {**vision_inputs.buffers(), **vision_prefill.buffers()}
        buffers = dict(inputs.buffers(), **vision_buffers, **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing, memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask, frame_index=frame,
            submission_sequence=sequence, **completion.buffers())
        tiered.register_buffers(buffers)
    scoring = PromptScoring.allocate(config, device, buffers, frame=frame, group=group,
        ipc=core_storage.peer_storage, runtime=collective, coordinator=coordinator)
    forwards, signatures, metadata = {}, {}, {}
    decoder_buffers = DecoderStorage.allocate(weights.config, shard, device)
    if config.compile_decoder and (
        (shard.world_size == 16 and getattr(collective, "algorithm", None) == "hierarchical")
        or (shard.world_size == 8 and getattr(collective, "algorithm", None) == "oneshot")
    ):
        from .row_reductions import (
            RowReductionTuning,
            get_tp8_ro_mix7168_launcher,
            get_tp8_ro_norm3584_launcher,
            get_tp8_ro_resnorm7168_launcher,
        )
        if shard.world_size == 16 or (
            get_tp8_ro_mix7168_launcher is not None
            and get_tp8_ro_norm3584_launcher is not None
            and get_tp8_ro_resnorm7168_launcher is not None
        ):
            decoder_buffers = replace(decoder_buffers, row_tuning=RowReductionTuning(
                coordinator, device, weights.config.text["rms_norm_eps"], config.kernel_cache))
    prefill_sizes, batch_sizes = prefill_capacities(config.prefill_chunk_size), batch_capacities(config.max_active)
    if config.benchmark_selection is not None:
        prefill_sizes = config.benchmark_selection.prefill_capacities(config.prefill_chunk_size)
        batch_sizes = config.benchmark_selection.batches
    collectives = dict(runtime=collective, embedding_runtime=embedding_collective, router_runtime=router_collective,
        route_runtime=route_collective, vocabulary_runtime=vocabulary_collective, coordinator=coordinator,
        vision_state=vision_state, context=context, latent_runtimes=latent_runtimes,
        prefill_route_runtime=prefill_route_collective)
    speculation = None
    if drafting:
        from .dspark import SpeculativePreparation

        extra = dict(markov_runtime=markov_collective)
        if isinstance(weights.config.draft, DFlash2Config):
            from hyperflare_recipes.recipes.kimi31.dflash import SpeculativePreparation
            extra = dict(latent_runtime=latent_runtimes[0], context_latent_runtime=draft_context_collective,
                         convolution_runtime=convolution_collective)
        speculation = SpeculativePreparation(weights, pool, requests, inputs, decode_storage, completion=completion,
            frame=frame, sequence=sequence, session=session, workspace=arena, collectives=collectives,
            decoder_buffers=decoder_buffers, examples=examples, draft_tokens=config.draft_tokens, context_runtime=context_collective,
            page_tokens=config.page_tokens, **extra)
    modes = (drafting,) if config.benchmark_selection is not None else serving_modes(drafting, config.mtp_only)
    terminal_capacities = set(
        terminal_prefill_capacities(prefill_sizes, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
    )
    count = (len(modes) * (prefill_graph_count(prefill_sizes, scoring, terminal=terminal_capacities) + 4 * len(batch_sizes))
             + (len(batch_sizes) if False in modes else 0)
             + len(config.speculative_round_shapes) + len(patches))
    if config.benchmark_selection is not None:
        count = prefill_graph_count(prefill_sizes, scoring, terminal=terminal_capacities) + len(batch_sizes) + len(config.speculative_round_shapes)
    deferred_pool.release_backing()
    try:
        with phase(progress, "Construct graph catalog", total=count) as stage:
            def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0):
                if kind == "scored_prefill":
                    forward = PreparedScoredPrefill(forward, requests, inputs)
                    fields = (*fields, "prompt_target_tokens")
                forwards[name] = forward
                signatures[name] = GraphSignature(kind, rows, tokens, tuple(fields), speculation_enabled=enabled,
                    packed_token_capacity=packed_tokens)
                stage.update(advance=1)

            forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
            for enabled in modes:
                mode_weights = weights if enabled else replace(weights, draft=None)
                suffix = "-no-mtp" if drafting and not enabled else ""
                for kind, mode, sizes in prefill_modes(prefill_sizes,
                        () if enabled or config.benchmark_selection is not None else reversed(batch_sizes), scoring):
                    for capacity in sizes:
                        rows = 1 if mode == "prefill" else capacity
                        for graph_kind, sample in prefill_variants(kind, capacity, terminal_capacities):
                            name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                            m = metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                            scratch = (prefill_storage if mode == "prefill" else decode_storage).rows(capacity, rows)
                            decoder = PreparedDecoder(mode_weights, scratch, m, pool, mode=mode,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                session=session, name=name, workspace=arena, buffers=decoder_buffers, examples=examples,
                                row_shard_prefill=config.row_shard_prefill,
                                prefill_runtime=prefill_collective if mode == "prefill" else None,
                                sample=sample, **collectives)
                            batch = PreparedBatch(inputs, requests, m, mode=mode, shard=weights.shard, pool=pool,
                                validate_prefill=vision_state.validate_prefill if mode == "prefill" and patches else None,
                                page_tokens=config.page_tokens)
                            # Plain graphs do not update draft context.
                            forward = PreparedGeneration(decoder, batch, completion, frame, sequence, runtime=collective,
                                coordinator=coordinator, session=session, name=name + ".generation", workspace=arena,
                                context_factory=(None if speculation is None or not enabled
                                                 else speculation.forwards.context),
                                sample=sample, absorb_context=enabled)
                            add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1,
                                (*forward_inputs, *(vision_prefill.buffers() if mode == "prefill" and patches else ())),
                                enabled=enabled)
            if speculation is not None:
                _register_speculative_graphs(speculation, config.speculative_round_shapes, inputs, add)

            for capacity in reversed(patches):
                name = f"vision{capacity}"
                vision_storage[capacity] = VisionScratch.allocate(
                    capacity, device, examples=examples,
                    tp_size=weights.vision.tp_size, local_heads=weights.vision.local_heads,
                )
                encoder = PreparedVision(weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name,
                    runtime=collective, coordinator=coordinator)
                forward = PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence,
                                                    feature_range=shard.partition(HIDDEN))
                add(name, forward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))
            row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
            for enabled in modes:
                mode_weights = weights if enabled else replace(weights, draft=None)
                suffix = "-no-mtp" if drafting and not enabled else ""
                for capacity in reversed(batch_sizes):
                    if config.benchmark_selection is None:
                        name = f"resume{capacity}" + suffix
                        forward = PreparedResume(mode_weights, requests, pool, inputs, completion, frame, sequence,
                            rows=capacity, runtime=collective, vocabulary_runtime=vocabulary_collective,
                            coordinator=coordinator, session=session, name=name, activation_mode="auto")
                        add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                    for mode in (("init",) if config.benchmark_selection is not None else ("init", "restore", "snapshot")):
                        name = f"{mode}{capacity}" + suffix
                        forward = PreparedMaintenance(mode, requests, pool, commands, inputs, completion, frame, sequence,
                            runtime=collective, coordinator=coordinator, session=session, name=name, capacity=capacity,
                            admission_buffers=admission, draft_state=enabled, page_tokens=config.page_tokens)
                        fields = row_inputs if mode == "snapshot" else ("request_state_rows", *admission.__dataclass_fields__)
                        add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()),
                            enabled=enabled)
        transient.close()
        with phase(progress, "Prepare and tune kernels") as stage, core_storage.transient():
            tuning = session.tune(show_progress=progress is not None, console=stage.console)

        # Release preparation examples and scratch arena before composition tuning so
        # tight-memory configurations (e.g. online_mxfp8_scope="kda-input") keep ample
        # driver-free VRAM for trial graph capture and forward compiler workers.
        if speculation is not None:
            speculation.release_examples()
        def _clear_nested(mapping):
            for _val in list(mapping.values()):
                if isinstance(_val, dict):
                    _clear_nested(_val)
            mapping.clear()
        _clear_nested(examples)
        metadata.clear()
        vision_storage.clear()
        prefill_storage = decode_storage = scratch = decoder = batch = encoder = m = forward = None
        if context is not None:
            context = replace(context, slab=None)
            if weights.config.dsa is not None:
                context = replace(context, staged_records=None, index_records=None)
            collectives["context"] = context
        arena.release_preparation()
        _example_arena.release()
        _example_arena = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

        if decoder_buffers.row_tuning is not None and decoder_buffers.row_tuning.choices:
            with phase(progress, "Tune four-row reduction epilogues"), core_storage.transient():
                tuning["row_reductions"] = decoder_buffers.row_tuning.tune(session)

        if context is not None and getattr(context, "selection_tuning", None) is not None:
            with phase(progress, "Tune sparse candidate compositions"):
                tuning["candidate_compositions"] = context.selection_tuning.tune(
                    session, transient=core_storage.transient)

        gc.collect()
        torch.cuda.empty_cache()
    except BaseException as error:
        try:
            deferred_pool.materialize()
        except BaseException as cleanup:
            error.add_note(f"Vision storage restoration failed: {cleanup!r}")
        raise
    else:
        deferred_pool.materialize()
    stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
    if config.compile_decoder:
        deferred_pool.release_backing()

    def materialize():
        deferred_pool.materialize()
        # Maintenance graphs need snapshot destinations beside live rows;
        # operator tuning does not. Grow before complete-forward warmup.
        core_storage.grow("STATE_ROWS", capture_state_rows)
        pool.memory_capacity[0] = capture_state_rows
        if vision_inputs is not None:
            vision_inputs.vision_slot.fill_(-1)
        pool.clear_for_preparation()

    try:
        extra_collectives = () if dcp_collective is None or dcp_collective is collective else (dcp_collective,)
        graphs, compiled = capture_forwards(forwards, signatures, session=session, device=device,
            stream=stream, pool=graph_pool, collective=collective, additional_collectives=extra_collectives,
            coordinator=coordinator, compile_decoder=config.compile_decoder, progress=progress,
            cache_root=config.kernel_cache, retain_graphs=config.retain_graphs, materialize=materialize,
            warmup_storage=core_storage,
            compile_kinds=("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "vision", "speculative"))
        tiered_export = tiered.export_kwargs(
            stream=stream,
            graph_pool=graph_pool,
            core_storage=core_storage,
            serving_graph_names=tuple(graphs.keys()),
        )
    except BaseException:
        tiered.close()
        raise
    finally:
        deferred_pool.materialize()
    observers = None
    if config.benchmark_selection is not None:
        from ignition.bench.observations import capture_observers

        selected = {name: forward for name, forward in forwards.items()
                    if signatures[name].kind in ("prefill", "terminal_prefill", "speculative")}
        observers = capture_observers(selected, signatures, session=session, device=device,
            stream=stream, pool=graph_pool, collective=collective, coordinator=coordinator,
            compile_decoder=config.compile_decoder, progress=progress, cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs, materialize=materialize, warmup_storage=core_storage)
    session.freeze()
    pool.clear_for_preparation()
    torch.cuda.synchronize(device)
    release_unused()
    from .tokenizer import convert, runtime_assets
    assets = runtime_assets(convert(snapshot), template=config.frontend_template)
    sampling_defaults = config.sampling_defaults
    if sampling_defaults is None:
        from .recipe import RECIPE

        sampling_defaults = RECIPE.sampling_defaults.as_dict()
    eos = weights.config.text["eos_token_id"]
    eos_ids = list(dict.fromkeys([*(eos if isinstance(eos, list) else [eos]), 163586]))
    frontend = prepare_frontend(snapshot, eos_token_ids=eos_ids, image_spec=KIMI_MOONVIT_IMAGE_SPEC if patches else None)
    frontend["template_encoding"] = 1
    server_config = dict(identity=identity, model_id=snapshot.name, max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size, pages=pages, state_rows=state_rows, snapshots=snapshots,
        page_tokens=config.page_tokens, frontend=frontend,
        sampling_defaults=sampling_defaults, assets=assets,
        model_contract=prepare_contract(signatures, buffers, pool, image_slots=config.image_concurrency,
                                        vocabulary=vocabulary, page_tokens=config.page_tokens,
                                        draft_lag=0 if drafting else None, vision=bool(patches)))
    free, total = torch.cuda.mem_get_info(device)
    offloaded_bytes = (
        0
        if tiered.runtime is None
        else tiered.runtime.config.num_layers * tiered.runtime.config.num_experts * tiered.runtime.layout.slab_bytes
    )
    memory = dict(rank=rank, world_size=shard.world_size, device=config.devices[rank], weights_bytes=weights.allocated_bytes,
        mapped_host_bytes=0, offloaded_bytes=offloaded_bytes, continuation_bytes=pool.backing.nbytes, state_rows=state_rows,
        preparation_state_rows=int(pool.memory_capacity[0].item()),
        preparation_state_bytes=int(pool.memory_capacity[0].item()) * layout.row_bytes,
        pages=pages, page_bytes=page_bytes(weights.config), page_tokens=config.page_tokens,
        kv_bytes=pages * page_bytes(weights.config), completion_output_bytes=completion.nbytes, operator_scratch_bytes=arena.tensor.nbytes, graphs=len(graphs),
        prefill_capacities=prefill_sizes, free_device_bytes=free, total_device_bytes=total,
        headroom_bytes=config.headroom_bytes, tuning=tuning, compiled_decoder=config.compile_decoder)
    if scoring is not None:
        memory.update(scoring.memory_report())
    if drafting:
        server_config.update(speculative_widths=tuple(sorted({width for _, width, _ in config.speculative_round_shapes})),
            speculative_token_capacity=speculative_token_capacity(config.max_active, max(config.speculative_widths),
                                                                  config.speculative_token_capacity),
            speculative_fixed_width=config.speculative_fixed_width)
        memory.update(speculative_round_shapes=config.speculative_round_shapes,
                      speculative_graph_budget=config.speculative_graph_budget)
    aliases = (("weights.draft.embedding", "weights.embedding"),) if (
        drafting and getattr(weights.draft, "embedding", None) is weights.embedding) else ()
    state = None if config.benchmark_selection is None else _benchmark_state(buffers, pool, requests, speculation)
    return PreparedModel(rebuild_weights=declare_weights(weights,
        components=('embedding', 'norm', 'head', 'output_res_score', 'vision', 'draft'), aliases=aliases),
        device=config.devices[rank], graphs=graphs, buffers=buffers, signatures=signatures,
        max_active=config.max_active, session=session, server_config=server_config, memory_report=memory,
        **tiered_export,
        benchmark_state=state, benchmark_pool=pool if state is not None else None,
        benchmark_requests=requests if state is not None else None,
        benchmark_prefills=None if state is None else {},
        benchmark_observers=None if observers is None else observers.observers,
        graph_resources=(() if observers is None else (observers,)),
        benchmark_rounds=None if state is None else {name: forward for name, forward in forwards.items()
            if signatures[name].kind == "speculative"},
        close_resources=(() if scoring is None else (scoring,)) +
                        (() if prefill_collective is None else (prefill_collective,)) +
                        ((collective,) if coordinator.spans_hosts else ()) +
                        ((dcp_collective,) if coordinator.spans_hosts and dcp_collective is not collective else ()) +
                        (() if context is None or getattr(context, "candidate_owners", None) is None
                         else (context.candidate_owners,)) +
                        (() if context is None or getattr(context, "published_candidates", None) is None
                         else (context.published_candidates,)) +
                        (() if context is None or getattr(context, "staging", None) is None
                         else (context.staging, context.index_staging)) +
                        tiered.close_resources(),
        export_zero_ranges=(*(() if scoring is None else scoring.zero_ranges()),
                           *storage_ranges([
                               *(() if context is None or getattr(context, "staging", None) is None
                                 else (context.staging.tensor, context.index_staging.tensor)),
                               *(() if context is None or getattr(context, "published_candidates", None) is None
                                 else (context.published_candidates.pages.tensor,)),
                               *(() if not patches else (vision_state.arena,))]), *completion.zero_ranges(),
                           *tiered.zero_ranges()),
        resources=(scoring, weights, pool, requests, inputs, admission, commands, forwards, context,
                   compiled, stream, graph_pool, session, coordinator, collective, dcp_collective, prefill_collective,
                   vocabulary_collective, embedding_collective, router_collective, route_collective,
                   prefill_route_collective,
                   vision_inputs, vision_prefill, vision_state, deferred_pool,
                   speculation, context_collective, markov_collective, latent_runtimes,
                   draft_context_collective, convolution_collective, *tiered.resources()))
