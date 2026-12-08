# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3 direct transfers with sharded attention, latent projections, and experts."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys

import torch

from hyperflare_recipes.components.weights import (DirectWeightLoader, SharedColumnReads, fp4_down_staging_bytes,
                                         quantize_bf16_linear_as_mxfp8)
from ignition.preparation.host_memory import release_unused
from ignition.preparation.persistent import (allocated_tensor_bytes, persistent_cat, persistent_copy,
                                             persistent_empty)

from .config import DSparkConfig, ModelConfig

PREFIX = "language_model.model"
# Routed experts keep BF16 activations; MXFP4 weights expand in the expert kernels.
EXPERT_ACTIVATION = "a16"


@dataclass(frozen=True)
class ModelWeights:
    config: ModelConfig
    shard: object
    embedding: torch.Tensor
    norm: torch.Tensor
    head: torch.Tensor
    output_res_score: torch.Tensor
    layers: tuple[dict, ...]
    scale_scratch: tuple[torch.Tensor, ...] | None
    allocated_bytes: int
    vision: object = None
    draft: object = None

    @classmethod
    def load(cls, manifest, device, *, shard, progress=None, draft_checkpoint=None, online_mxfp8=False,
             online_mxfp8_scope="all", peers=None, vision=True, vision_tp=True, draft_head_quantization=None,
             draft_body_quantization=None, markov_head_quantization=None, speculative_method=None,
             offload_packer=None, share_expert_slabs=False, replicate_routers=False):
        """``peers``, a host's Gloo group and peer storage, reads column-sharded projections once per host.

        ``draft_checkpoint`` loads the declared DSpark or DFlash2 checkpoint.
        Without ``vision``, the vision encoder stays on disk.
        """
        before = allocated_tensor_bytes(device)
        with KimiWeightLoader(manifest, device, shard=shard, progress=progress, online_mxfp8=online_mxfp8,
                              online_mxfp8_scope=online_mxfp8_scope, peers=peers,
                              offload_packer=offload_packer, share_expert_slabs=share_expert_slabs,
                              replicate_routers=replicate_routers) as loader:
            config = loader.config
            embedding = loader.linear(f"{PREFIX}.embed_tokens", columns=shard.partition(config.hidden, alignment=64))
            norm = loader.load_tensor(f"{PREFIX}.norm.weight")
            output_res_score = loader.score(f"{PREFIX}.output_attn_res_norm.weight",
                                            f"{PREFIX}.output_attn_res_proj.weight")
            head = loader.load_tensor("language_model.lm_head.weight",
                extent=slice(*shard.partition(config.vocabulary, alignment=64)))
            layers = []
            for index in range(len(config.layers)):
                layers.append(loader.load_layer(index))
        release_unused()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        if vision:
            from .vision import VisionWeights
            vision_mxfp8 = online_mxfp8 and online_mxfp8_scope in ("all", "kda-all")
            vision = VisionWeights.load(
                manifest, device, shard=shard,
                tp_enabled=(vision_tp and shard.world_size in (8, 16)),
                online_mxfp8=vision_mxfp8, progress=progress,
            )
            release_unused()
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
        else:
            vision = None
        draft = None
        if draft_checkpoint is None and draft_body_quantization is not None:
            raise ValueError("DFlash2 body conversion requires draft weights")
        if draft_body_quantization not in (None, "mxfp8"):
            raise ValueError("DFlash2 body conversion must be omitted or mxfp8")
        if draft_checkpoint is not None:
            raw_draft = json.loads((Path(draft_checkpoint) / "config.json").read_text())
            draft_online_mxfp8 = online_mxfp8 and online_mxfp8_scope == "all"
            if speculative_method == "dspark":
                from hyperflare_recipes.recipes.kimi31.dspark_config import window_draft
                from .dspark_weights import DraftWeights

                draft_online_mxfp8 = draft_online_mxfp8 or draft_body_quantization == "mxfp8"
                draft_spec = window_draft(raw_draft, config.text)
                draft_args = dict(target_embedding=embedding, draft_head_quantization=draft_head_quantization,
                                  markov_head_quantization=markov_head_quantization)
            elif raw_draft.get("architectures") == ["DFlash2DraftModel"]:
                from hyperflare_recipes.recipes.kimi31.dflash_weights import DraftWeights
                draft_online_mxfp8 = draft_online_mxfp8 or draft_body_quantization == "mxfp8"
                draft_spec = DSparkConfig.load(draft_checkpoint, config)
                draft_args = dict(draft_head_quantization=draft_head_quantization)
            elif draft_body_quantization is not None:
                raise ValueError("DFlash2 body conversion requires DFlash2 draft weights")
            elif draft_head_quantization is not None:
                raise ValueError("Kimi draft head conversion requires the MLA DFlash2 draft")
            elif config.dsa is None:
                from .dspark_weights import DraftWeights

                draft_spec, draft_args = DSparkConfig.load(draft_checkpoint, config), {}
            else:
                from hyperflare_recipes.recipes.kimi31.dspark_config import DSparkConfig as MLADraftConfig
                from hyperflare_recipes.recipes.kimi31.dspark_weights import DraftWeights

                draft_spec = MLADraftConfig.load(draft_checkpoint, config)
                draft_args = dict(target_embedding=embedding)
            config = replace(config, draft=draft_spec)
            draft = DraftWeights.load(draft_checkpoint, config, device, shard, target_head=head, progress=progress,
                                      online_mxfp8=draft_online_mxfp8, **draft_args)
        return cls(config, shard, embedding, norm, head, output_res_score, tuple(layers),
                   loader.scale_scratch, allocated_tensor_bytes(device) - before, vision=vision, draft=draft)


class KimiWeightLoader(DirectWeightLoader):
    def __init__(self, manifest, device, *, shard, progress=None, prefixes=None, online_mxfp8=False,
                 online_mxfp8_scope="all", peers=None, offload_packer=None, share_expert_slabs=False,
                 replicate_routers=False):
        if online_mxfp8_scope not in ("all", "kda-input", "kda-all"):
            raise ValueError("online MXFP8 scope must be all, kda-input, or kda-all")
        super().__init__(manifest, device, prefixes=prefixes, progress=progress)
        self.peers, self.shared_columns = peers, None
        self.offload_packer = offload_packer
        self.share_expert_slabs = bool(share_expert_slabs)
        self.replicate_routers = bool(replicate_routers)
        self._symmetric_expert_load = True
        self.config, self.shard = ModelConfig.load(manifest.snapshot), shard
        # Scope selects stored E4M3 weights with E8M0 block-32 scales; activations stay BF16.
        self.online_mxfp8 = online_mxfp8
        self.online_mxfp8_scope = online_mxfp8_scope
        self.config.validate_shard(shard)
        self.scale_scratch = None
        if self.config.text.get("quantization_config", {}).get("quant_method") == "exl3":
            expected = tuple(range(self.config.text["first_k_dense_replace"],
                                   self.config.text["num_hidden_layers"]))
            if self.exl3_manifest.geometry.moe_layer_indices != expected:
                raise ValueError("EXL3 manifest must cover every routed-expert layer")

    def _selected_names(self):
        return {n for n in super()._selected_names() if n.startswith("language_model.")}

    def __exit__(self, *exc):
        shared, self.shared_columns = self.shared_columns, None
        if exc[0] is None and shared is not None:
            try:
                shared.close()
            except BaseException:
                super().__exit__(*sys.exc_info())
                raise
        return super().__exit__(*exc)

    def _shared_reads(self):
        """Read column-sharded projections once per host; staging holds this rank's whole expert down projections."""
        if self.peers is None:
            return None
        if self.shared_columns is None:
            group, peer_storage = self.peers
            c = self.config.text
            if c.get("quantization_config", {}).get("quant_method") == "exl3":
                # EXL3 loads experts directly from its manifest; shared staging only serves dense column-sharded BF16 projections.
                capacity = 32 << 20
            else:
                capacity = -(-c["num_experts"] // self.shard.world_size) * fp4_down_staging_bytes(
                    c["routed_expert_hidden_size"], c["moe_intermediate_size"], 32)
            self.shared_columns = SharedColumnReads(group, peer_storage, self.device, capacity)
        return self.shared_columns

    def linear(self, prefix, *, rows=None, columns=None, temporary=False):
        source = self._sources[prefix + ".weight"]
        if source.ndim != 2 or source.dtype != torch.bfloat16:
            raise ValueError(f"{prefix}: expected unquantized BF16 projection")
        shared = self._shared_reads() if rows is None and columns is not None else None
        if shared is not None:
            allocate = torch.empty if temporary else persistent_empty
            out = allocate((source.shape[0], columns[1] - columns[0]), dtype=source.dtype, device=self.device)
            return shared.read_columns(self, source, columns, out)
        return self.load_tensor(prefix + ".weight", extent=(slice(*(rows or (0, source.shape[0]))),
            slice(*(columns or (0, source.shape[1])))), temporary=temporary)

    def fused(self, prefixes, ranges, *, temporary=False, pad_to=1):
        values = [self.linear(p, rows=r, temporary=True) for p, r in zip(prefixes, ranges, strict=True)]
        rows = sum(value.shape[0] for value in values)
        if rows % pad_to:
            values.append(values[0].new_zeros((-rows % pad_to, values[0].shape[1])))
        return (torch.cat if temporary else persistent_cat)(values)

    def score(self, norm_name, projection_name):
        norm, projection = self.load_tensors((norm_name, projection_name), temporary=True)
        result = persistent_empty(norm.shape, dtype=torch.float32, device=norm.device)
        return torch.mul(norm.float(), projection.float().flatten(), out=result)

    def mlp(self, prefix, intermediate, *, online_mxfp8=False):
        interval = self.shard.partition(intermediate, alignment=32)
        weights = dict(gate_up=self.fused([prefix + ".gate_proj", prefix + ".up_proj"],
                                         [interval] * 2, temporary=online_mxfp8),
                       down=self.linear(prefix + ".down_proj", columns=interval, temporary=online_mxfp8))
        return {key: quantize_bf16_linear_as_mxfp8(weight) for key, weight in weights.items()} if online_mxfp8 else weights

    def load_attention(self, index):
        c, shard = self.config.text, self.shard
        prefix = f"{PREFIX}.layers.{index}"
        a = prefix + ".self_attn"
        heads = c["linear_attn_config"]["num_heads"] if self.config.layers[index] == "kda" else c["num_attention_heads"]
        h0, h1 = shard.partition(heads)
        head_rows = h0 * 128, h1 * 128
        converted = set()
        if self.online_mxfp8:
            if self.online_mxfp8_scope == "all":
                converted = {"input", "forget", "latent_gate", "q_b", "output"}
            elif self.online_mxfp8_scope == "kda-all":
                converted = {"input", "output"} if self.config.layers[index] == "kda" else set()
            else:
                converted = {"input"} if self.config.layers[index] == "kda" else set()
        attention = {}
        if self.config.layers[index] == "kda":
            # Every projection of the layer input in one GEMM: query, key, value, forget-gate input, output gate and
            # beta. Each output segment starts on a 16-byte boundary and zero rows pad the width to eight.
            projected = self.fused([a + "." + n for n in ("q_proj", "k_proj", "v_proj", "f_a_proj", "g_proj", "b_proj")],
                [head_rows] * 3 + [None, head_rows, (h0, h1)], temporary="input" in converted, pad_to=8)
            attention["input"] = projected
            attention["forget"] = self.linear(a + ".f_b_proj", rows=head_rows, temporary="forget" in converted)
            conv = [self.load_tensor(a + "." + n + ".weight", extent=slice(*head_rows), temporary=True)
                    for n in ("q_conv1d", "k_conv1d", "v_conv1d")]
            attention["convolution"] = persistent_cat(conv).squeeze(1)
            log = self._sources[a + ".A_log"]
            if tuple(log.shape) not in ((heads,), ((heads + 127) // 128 * 128,)) or log.dtype != torch.float32:
                raise ValueError(f"{a}.A_log must cover the logical heads, optionally padded to 128")
            attention["A_log"] = self.load_tensor(a + ".A_log", extent=slice(h0, h1))
            attention["dt_bias"] = self.load_tensor(a + ".dt_bias", extent=slice(*head_rows))
            attention["norm"] = self.load_tensor(a + ".o_norm.weight")
        else:
            attention["q_b"] = self.linear(a + ".q_b_proj", rows=(h0 * 192, h1 * 192), temporary="q_b" in converted)
            kv = self.linear(a + ".kv_b_proj", rows=(h0 * 256, h1 * 256), temporary=True).view(h1 - h0, 256, 512)
            attention["key"] = persistent_empty((h1 - h0, 128, 512), dtype=kv.dtype,
                                                  device=kv.device).copy_(kv[:, :128])
            attention["value"] = persistent_empty((h1 - h0, 512, 128), dtype=kv.dtype,
                                                    device=kv.device).copy_(kv[:, 128:].transpose(1, 2))
            attention["query_norm"] = self.load_tensor(a + ".q_a_layernorm.weight")
            attention["kv_norm"] = self.load_tensor(a + ".kv_a_layernorm.weight")
        if self.config.layers[index] != "kda":
            # This rank's query and KV latent rows beside its output gate; the ranks gather the latents, as
            # vLLM's VLLM_KIMI_SHARD_QKV_A does. Zero rows pad the latent shard to the exchange's 16-byte width.
            latent = (self.linear(a + ".q_a_proj", rows=shard.partition(c["q_lora_rank"]), temporary=True),
                      self.linear(a + ".kv_a_proj_with_mqa",
                                  rows=shard.partition(c["kv_lora_rank"] + c["qk_rope_head_dim"]), temporary=True))
            gate = self.linear(a + ".g_proj", rows=head_rows, temporary=True)
            width = sum(x.shape[0] for x in latent)
            cat = torch.cat if "latent_gate" in converted else persistent_cat
            attention["latent_gate"] = cat((*latent, gate.new_zeros((-width % 8, gate.shape[1])), gate))
        if self.config.layers[index] == "dsa":
            d = self.config.dsa
            shapes = {"wq_b": (d.heads * d.head_dim, c["q_lora_rank"]),
                      "wk": (d.head_dim, c["hidden_size"]),
                      "weights_proj": (d.heads, c["hidden_size"])}
            for key, shape in shapes.items():
                name = a + ".indexer." + key
                source = self._sources[name + ".weight"]
                if tuple(source.shape) != shape or source.dtype != torch.bfloat16:
                    raise ValueError(f"{name}: expected BF16 indexer projection {shape}")
                attention["indexer." + key] = self.linear(name)
            for key in ("weight", "bias"):
                name = a + ".indexer.k_norm." + key
                source = self._sources[name]
                if tuple(source.shape) != (d.head_dim,) or source.dtype != torch.bfloat16:
                    raise ValueError(f"{name}: expected BF16 LayerNorm vector")
                attention["indexer.k_norm." + key] = self.load_tensor(name)
        attention["output"] = self.linear(a + ".o_proj", columns=head_rows, temporary="output" in converted)
        for key in attention:
            if key in converted:
                attention[key] = quantize_bf16_linear_as_mxfp8(attention[key], retain_scale_rows=False)
        return attention

    def load_layer(self, index):
        c, shard = self.config.text, self.shard
        prefix = f"{PREFIX}.layers.{index}"
        result = {name: self.load_tensor(f"{prefix}.{name}.weight") for name in
            ("input_layernorm", "post_attention_layernorm")}
        for score, norm, projection in (("attention_res_score", "self_attention_res_norm", "self_attention_res_proj"),
                                        ("mlp_res_score", "mlp_res_norm", "mlp_res_proj")):
            result[score] = self.score(f"{prefix}.{norm}.weight", f"{prefix}.{projection}.weight")
        result["attention"] = self.load_attention(index)
        if index < c["first_k_dense_replace"]:
            result["mlp"] = self.mlp(prefix + ".mlp", c["intermediate_size"])
            return result
        m = prefix + ".block_sparse_moe"
        result["shared"] = self.mlp(m + ".shared_experts", c["num_shared_experts"] * c["moe_intermediate_size"],
                                    online_mxfp8=self.online_mxfp8 and self.online_mxfp8_scope == "all")
        result["router"] = self.linear(m + ".gate", rows=shard.partition(c["num_experts"], alignment=8))
        if self.replicate_routers:
            from hyperflare_recipes.components.tiered_moe_offload import quantize_rowwise_int8_packed
            from ignition.preparation.tensor_metadata import record_numeric_tensor
            raw_full_router = self.linear(m + ".gate", temporary=True)
            if raw_full_router.ndim == 2 and raw_full_router.shape[1] >= 64 and (raw_full_router.shape[1] % 16) == 0:
                full_router = persistent_copy(quantize_rowwise_int8_packed(raw_full_router))
            else:
                full_router = persistent_copy(raw_full_router)
            record_numeric_tensor(full_router)
            result["full_router"] = full_router
            del raw_full_router
        result["correction"] = self.load_tensor(m + ".gate.e_score_correction_bias")
        convert_latent = self.online_mxfp8 and self.online_mxfp8_scope == "all"
        # Multi-rank graphs always gather row-sharded latent projections via route_runtime / prefill_route_runtime;
        # column-sharded latent_down is only read when world_size == 1 (prefill_route_runtime is None).
        if shard.world_size == 1:
            result["latent_down"] = self.linear(m + ".routed_expert_down_proj",
                columns=shard.partition(c["hidden_size"]), temporary=convert_latent)
        # Decode and multi-rank prefill rows project their own latent rows and gather them with the router shards.
        result["latent_down_rows"] = self.linear(m + ".routed_expert_down_proj",
                                                 rows=shard.partition(c["routed_expert_hidden_size"]), temporary=convert_latent)
        result["latent_up"] = self.linear(m + ".routed_expert_up_proj",
            columns=shard.partition(c["routed_expert_hidden_size"]), temporary=convert_latent)
        if self.online_mxfp8 and self.online_mxfp8_scope == "all":
            for key in ("latent_down", "latent_down_rows", "latent_up"):
                if key in result:
                    result[key] = quantize_bf16_linear_as_mxfp8(result[key])
        # Each rank applies the latent norm's weights to the columns its up-projection shard reads.
        result["latent_norm"] = self.load_tensor(m + ".routed_expert_norm.weight",
                                                 extent=slice(*shard.partition(c["routed_expert_hidden_size"])))
        prefixes = [f"{m}.experts.{i}" for i in range(c["num_experts"])]
        formats = {self.config.projection_format(f"{p}.{projection}") for p in prefixes for projection in ("w1", "w2", "w3")}
        if self.offload_packer is not None:
            if formats != {"mxfp4"}:
                raise ValueError(
                    f"{m}: tiered MoE offloading requires native uncompressed MXFP4 experts, got {sorted(formats)}"
                )
            moe_idx = index - c["first_k_dense_replace"]
            hidden = c["routed_expert_hidden_size"]
            if self.peers is not None and moe_idx == 1:
                import torch.distributed as dist

                local_reuse = 1 if self.offload_packer.can_reuse_cached_scales(1) else 0
                mn = torch.tensor([local_reuse], dtype=torch.int32, device=self.device)
                mx = mn.clone()
                dist.all_reduce(mn, op=dist.ReduceOp.MIN, group=self.peers[0])
                dist.all_reduce(mx, op=dist.ReduceOp.MAX, group=self.peers[0])
                self._symmetric_expert_load = (int(mn.item()) == int(mx.item()))
            use_shared = self._shared_reads() if self._symmetric_expert_load else None
            result["experts"] = self.offload_packer.load_or_ingest(
                moe_idx,
                lambda: self.load_fp4_experts(
                    prefixes,
                    hidden_size=hidden,
                    intermediate_size=c["moe_intermediate_size"],
                    format="mxfp4",
                    activation_mode=EXPERT_ACTIVATION,
                    intermediate_range=shard.partition(c["moe_intermediate_size"], alignment=32),
                    projection_names=("w1", "w3", "w2"),
                    weight_name="weight_packed",
                    activation="situ",
                    w13_layout="w31",
                    scale_compression=None,
                    scale_scratch=None,
                    shared_columns=use_shared,
                ),
                device=self.device,
            )
            return result
        if self.share_expert_slabs:
            if formats != {"mxfp4"}:
                raise ValueError(
                    f"{m}: shared slab extents require native uncompressed MXFP4 experts, got {sorted(formats)}"
                )
            result["experts"] = self.load_fp4_experts(
                prefixes,
                hidden_size=c["routed_expert_hidden_size"],
                intermediate_size=c["moe_intermediate_size"],
                format="mxfp4",
                activation_mode=EXPERT_ACTIVATION,
                intermediate_range=shard.partition(c["moe_intermediate_size"], alignment=32),
                projection_names=("w1", "w3", "w2"),
                weight_name="weight_packed",
                activation="situ",
                w13_layout="w31",
                scale_compression=None,
                scale_scratch=None,
                shared_columns=self._shared_reads(),
            )
            return result
        if formats == {"exl3"}:
            result["experts"], result["expert_trellis"] = self.load_exl3_experts(index,
                num_experts=c["num_experts"], hidden_size=c["routed_expert_hidden_size"],
                intermediate_size=c["moe_intermediate_size"],
                intermediate_range=shard.partition(c["moe_intermediate_size"], alignment=128),
                activation="situ")
            return result
        if len(formats) != 1 or not formats <= {"mxfp4", "mxfp4_csf"}:
            raise ValueError(f"{m}: expert storage disagrees with quantization configuration")
        hidden, intermediate = c["routed_expert_hidden_size"], c["moe_intermediate_size"] // shard.world_size
        if self.scale_scratch is None:
            def buffer(rows, columns):
                return torch.empty((c["num_experts"], (rows + 255) // 256 * 256,
                                    (columns + 7) // 8 * 8), dtype=torch.uint8, device=self.device)
            self.scale_scratch = (buffer(2 * intermediate, hidden // 32), buffer(hidden, intermediate // 32))
        if formats == {"mxfp4"}:
            # Native E8M0 block scales are compressed while the experts are prepared, so both
            # checkpoint encodings keep the same resident form; gate/up follow b12x's w31 order.
            result["experts"] = self.load_fp4_experts(prefixes, hidden_size=hidden,
                intermediate_size=c["moe_intermediate_size"], format="mxfp4", activation_mode=EXPERT_ACTIVATION,
                intermediate_range=shard.partition(c["moe_intermediate_size"], alignment=32),
                projection_names=("w1", "w3", "w2"), weight_name="weight_packed", activation="situ",
                w13_layout="w31", scale_compression="csf", scale_scratch=self.scale_scratch,
                shared_columns=self._shared_reads())
            return result
        result["experts"] = self.load_mxfp4_csf_experts(prefixes, hidden_size=hidden,
            intermediate_size=c["moe_intermediate_size"], intermediate_range=shard.partition(c["moe_intermediate_size"], alignment=32),
            projection_names=("w1", "w3", "w2"), weight_name="weight_packed",
            activation="situ", activation_mode=EXPERT_ACTIVATION, scale_scratch=self.scale_scratch)
        return result
