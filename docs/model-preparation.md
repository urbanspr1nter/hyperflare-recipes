# Model preparation and serving

## Runtime cores

Run commands from the repository root. Ignition prepares a source checkpoint
into a **runtime core** and publishes a directory entry in
`paths.core_cache` (default `~/.cache/flare/cores`). Its primary,
`model.safetensors`, contains the signed `flare.manifest`, unsigned
`flare.locations`, optional reconstruction hints, and frontend assets. Readably
named safetensors companions hold layer weights, tuning-dependent weights,
initial state, zstd-compressed cubins, and graph records. Cache companions hardlink
immutable payload objects whose identities hash the payload bytes.

The first canonical form packs the core into one `.safetensors` file; the
second is the directory form used by the cache. Export always publishes to that
cache. `ignition convert CACHE_ENTRY --output DIRECTORY` creates a standalone
directory; `ignition convert CACHE_ENTRY --form packed --output FILE` creates
one exact file path. `CACHE_ENTRY` is the path printed by export. Packing and
unpacking preserve signed payloads and require no signing key or GPU. Layer payloads are not grouped by a size threshold. Internal
logical-resource cores use envelope 6 with monolithic, numbered-shard, or
blob layouts. Legacy blob publication uses a fixed maximum of 64 GiB per file;
there is no configurable shard-size threshold.

`ignition export --no-weights` requires the exact stable and tuned weight
payloads in the cache. Initial state and execution resources may change with
the prepared capacities. Preparation and weight reads still occur. Successful
exports select their cache entry as the model's default. Recipes can declare
`export_repository` as the Hugging Face publishing target; prepared storage
uses the shared Flare cache. Multi-host export publishes the complete entry
in the coordinator's cache. See [core snapshots](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#core-snapshots) for cache
management, conversion, and upload.

`ignition export --reuse-weights` uses the model's cached default core as
the weight source. It reuses that version's signed weight hashes and initializer
mappings, skips reading declared numeric weight storage during export, and
hardlinks the cached payloads into the resulting core without rehashing their
contents. Checkpoint loading
and model preparation still run. The checkpoint revision, TP size, architecture,
and declared weight layouts must match; missing or incompatible weights fail
export. Cached weight bytes are authoritative and are not compared with live
tensor values. Use ordinary export after changing weight values or packing.
Reuse includes Engram's file-backed embedding weights and scale planes, in
both shared and row-partitioned table layouts. Their geometry, quantization,
vocabulary map, and hashing parameters must match the cached version.
Graphs and initial state are always exported from the prepared model. See
[export flags](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#31-ignition-command-line-flags) for the metadata requirements.

Each tensor-parallel deployment contains independently prepared rank metadata,
graphs, and kernels. Combining exported deployments can share or reconstruct
byte-identical weights; it cannot create an unexported TP size. Ignition creates
a per-user development signing key when `[publishing]` is absent. `flare run`
needs the corresponding publisher profile and first-use acceptance. See
[signing and development](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#signing-and-local-development).
Unsigned rank staging is private to preparation and cannot load in Helios.

Flare loads the core files without Python. Helios is a Rust library;
`flare_heliopause` is a CPython extension imported by Ignition.

Recipes generally use FP8 E4M3 KV storage. Kimi DSpark drafts retain BF16 keys and values,
and Qwen Flash retains BF16 selector keys;
GLM and DeepSeek retain their packed latent formats, including scale metadata and any BF16 rotary fields.
Recurrent state, compressor accumulators, and hidden activations retain their
model-specific precision. Cache writers and attention readers use matching
scales where required, and memory planning includes each cache's declared page
precision and partial-page snapshots.
A core's cache layouts are fixed when it is prepared.

## Environment setup

Set up the preparation environment and build the native CLI:

```sh
uv sync --locked --extra prepare --extra test
cargo build --release --manifest-path flare-cli/Cargo.toml
```

`ignition.runtime_patches` installs process-local fixes for PyTorch 2.14.1+cu132
and Triton 3.8.0. Preparation commands set dependency paths and GPU visibility
before installation. Spawned ranks, tuning replicas, b12x compiler workers, and
Inductor workers install the fixes they require before using the affected code.
Dependency files and shared wheel-cache files remain unchanged. Version and
source-context checks reject incompatible implementations; existing source-patched
installations are also accepted.

The fixes preserve cooperative CUDA launch attributes in serialized kernels,
match Triton's 150-character cache filenames, retain dependencies on mutated
inputs when replacing kernel templates, and reduce compiler bookkeeping costs.
Inductor retains zeroed graph workspaces through the final graph operation, so
its memory planner cannot reuse their storage while the graph still needs it.
Triton's helper cache key uses machine, operating system, and interpreter pointer
width without invoking `file`, avoiding subprocess probing under profiler injection.
Compiled-forward and Torch graph cache identities include the runtime patches.

Standalone Python tools that use Torch or Triton directly must install the fixes
in the same process before compilation or CUDA driver initialization:

```python
from ignition import runtime_patches

runtime_patches.apply()
```

`python scripts/setup_preparation.py` updates FlashInfer to the tip of its `main`
branch, syncs preparation and test dependencies, and rebuilds FlashInfer and
Heliopause. It updates `uv.lock` when the branch advances.

Build dependencies include a C/C++ compiler, CMake, Ninja, pkg-config, Protobuf's
`protoc`, OpenSSL headers, Python headers, and liburing headers. On Ubuntu:

```sh
sudo apt-get install build-essential cmake ninja-build pkg-config protobuf-compiler libssl-dev python3-dev liburing-dev
```

Windows native builds also require Perl for the bundled static OpenSSL build,
alongside the C/C++ toolchain. The resulting binaries do not require OpenSSL DLLs.

The JPEG decoder builds its bundled libjpeg-turbo source. Preparation requires
the CUDA toolkit, including `nvcc` and CUPTI. Native build libraries discover
the system toolkit; `[paths] cuda` overrides that discovery with an explicit
toolkit directory.

The `prepare` extra installs `cuda-tile[tileiras]`, including the `tileiras`
compiler toolchain required by cuTile kernels during model preparation.
cuTile discovers its matching compiler tools in the Python environment
independently of the toolkit used for native builds.

The DeepSeek Rust crates share a pinned revision of
[`local-inference-lab/deepseek-recipe`](https://github.com/local-inference-lab/deepseek-recipe)
in `helios/Cargo.toml`. Its `flare` branch exposes normalized-message byte
boundaries, advisory checkpoint hints, and numeric V4.1 reasoning effort.
To update these crates, integrate upstream changes
on that branch, validate the encoder, and update all three dependency revisions
together. Refresh and commit every lockfile that records the crates:
`helios/Cargo.lock`, `flare/Cargo.lock`, `flare-cli/Cargo.lock`,
`heliopause/Cargo.lock`, and `flare-winui/bridge/Cargo.lock`. Run the Helios
frontend/protocol tests and build Flare and Heliopause against the pinned
revision. Compare rendered prompts and token
IDs with upstream when changing encoder behavior.

The preparation dependencies track the `main` branches of
`local-inference-lab/flashinfer` (`flashinfer-python`) and
`NVIDIA/hyperflare-inference` (`ignition` and `flare-heliopause`) in
`pyproject.toml`; `uv.lock` records the resolved commits.
`.github/workflows/track-flashinfer-main.yml` checks both upstream `main`
branches every 15 minutes and updates `uv.lock` on `main` when either advances,
so `uv sync --locked --extra test` tracks upstream `main` without manual pin
edits. To pull a `main` commit ahead of the scheduled
refresh, run `uv lock --upgrade-package flashinfer-python` or
`uv lock --upgrade-package ignition --upgrade-package flare-heliopause`
(both `NVIDIA/hyperflare-inference` packages must be upgraded together so `uv`
advances their shared Git revision).
For local FlashInfer development, install the sibling
checkout explicitly with `uv pip install --python .venv/bin/python --no-deps -e ../flashinfer`;
`uv sync --locked --extra prepare --extra test` restores the Git dependency.
Inspect that checkout and its local changes before modifying it. After changing
Rust code in `heliopause/`, or Helios code used by the extension, rebuild the
installed extension explicitly:

```sh
uv pip install --python .venv/bin/python --no-deps ./heliopause
```

## GPU selection

Inspect GPU occupancy with `nvidia-smi` before preparation or loading. Select
available GPUs explicitly on shared hosts. `--gpus 2` means one rank on GPU 2;
`--gpus 0,1` means two ranks on GPUs 0 and 1. With `CUDA_VISIBLE_DEVICES` set,
indices refer to the exposed device list. Each tensor-parallel size requires a
separately prepared core; a TP2 core cannot be loaded as TP1. Qualified end to
end: Qwen at TP1 and TP2, and GLM at TP4. Not qualified: Qwen at TP4.

## Preparation resources

Core assembly retains file handles and cache leases for every rank's weight
payloads until publication finishes. For sixteen-rank Kimi exports on Linux, set
`ulimit -Sn 65536` in the export shell; its hard limit must allow that value.

Checkpoint reads use b12x's pinned-host reader. Each rank initializes only its
destination GPU for file transfers, avoiding CUDA contexts on its peers' GPUs.

`--autotune-effort off|default|audit` controls b12x candidate filtering.
`off` prepares heuristic choices without tuning races or tuned-selection cache
lookups. `default` races the candidates that pass each kernel family's
performance exclusions. `audit` lifts those exclusions and races every
candidate satisfying correctness, resource, dominance, and explicit
configuration constraints; it exists to check that the default search prunes
no winners and is meant for occasional sampled runs, not routine tuning. The
audit search includes every default candidate. Kernel families retain their
declared tuning axes.

`--lock-gpu-clocks` locks each participating GPU to its maximum supported
graphics frequency for the b12x tuning batch and actual Inductor autotuning
trials during compiled-forward preparation. Frozen warmup, capture, and serving
run without these locks. It applies to serving ranks and
extra tuning replicas, and does nothing with `--autotune-effort off`. The GPU's
UUID selects the device under `CUDA_VISIBLE_DEVICES`. Run with permission to
control clocks: Ignition uses `sudo -n nvidia-smi` when not root. Unsupported
clock control or missing permission fails preparation. Locks reset to driver
defaults after tuning or a Python exception; preexisting manual clock locks
are not restored. Memory clocks and tuning caches are unchanged.

Without extra tuning replicas, tensor-parallel ranks on identical GPUs divide
the candidates of a shared local kernel race and adopt its measured winner.
When the model catalogs differ, preparation groups together each local request,
its dependencies and its declaration aliases. A group can share a race when all
ranks declare the same requests, candidate factories and memory requirements.
The remaining local operations prepare on their owning ranks. Collective kernels
prepare on every participating rank. This applies within one host and across hosts.

Set `[preparation] autotune_effort = "audit"` for a persistent setting; an
explicit flag wins. The plan carries the setting to every preparation rank
and tuning replica. Effort separates cached selections and prepared cores;
identical kernel programs share compilation artifacts across efforts.

Tuning checkpoints each completed measurement batch in a SQLite database beside
the kernel selection cache. Tensor-parallel ranks save independently, including
completed local races waiting for winner exchange. Restarting the same workload
restores measured candidates and the carried winner, then measures unfinished
candidates against that winner. The progress display distinguishes restored,
newly measured, and rejected candidates. An interruption loses the unfinished
measurement batch on each rank; compilation artifacts remain separately cached.

Partial checkpoints require the same candidate program identities, effort,
tuning shard count, and measurement settings. A kernel or predicate change
invalidates the affected race's checkpoint. Completed selection caches remain
usable independently of the tuning shard count. Resource-dependent cooperative
launch rejections are retried after restart; fatal CUDA errors require
restarting preparation in fresh processes.

`--compile-workers N` sets a positive CPU compiler process budget per host for
b12x kernel compilation and complete-forward compilation. Available RAM and
device memory can reduce it; local preparation ranks share the budget. Set
`[preparation] compile_workers = N` for a persistent default; the CLI flag
overrides that setting. Omitting both retains automatic sizing, including
shared-memory limits on DGX Spark.

Forward compilation allocates workers across each host after checking cached
forwards. Ranks without a worker lend missing forwards to other
ranks on that host; every serving rank binds and captures its full catalog.
Concurrency uses a 32 GiB host-RAM estimate per worker, plus device storage on
integrated GPUs. When that estimate admits no worker, one worker per host may
start under the 2 GiB minimum host allowance plus integrated device storage.
These allowances estimate compiler demand; actual peaks depend on the forward.
Linux cgroup-v2 memory limits also constrain the available RAM used for admission.

On integrated GPUs, kernel tuning is divided into memory-bounded jobs. The
terminal dashboard shows the active job number and total job count, with a
separate live display for each job. Redirecting output records plain kernel
progress milestones instead of the terminal dashboard.

`--tuning-gpus LIST` adds local GPU replicas for benchmarking b12x candidates.
The list begins with `--gpus` and continues in complete TP groups: for example,
`--gpus 0 --tuning-gpus 0-3 --compile-workers 24` prepares a TP1 core with
four tuning GPUs. Corresponding GPUs in each replica must match in model and
architecture and have enough free memory for the model and preparation storage.
Helpers exit and release their resources after tuning; serving TP size and capture
devices stay fixed. Serving ranks then compile and capture their forwards.
Both GPU lists use `CUDA_VISIBLE_DEVICES` ordinals. Kernel compilation runs in
CPU workers, independently of the number of tuning GPUs.

`--tuning-gpus` is local-only and cannot be combined with multi-host `--ranks`
preparation, whose ranks divide tuning candidates as described above. An explicit
`--compile-workers` budget applies separately on each host.

Four-row Kimi K3.1 verification on a sixteen-rank decode context group can
select KV records directly on their owning ranks. When FlashInfer provides an
eligible PCIe channel, preparation times this path against the measured global-ID
selection and its physical page mapping. Both use the same rank-major ordering of
FP32 score words and the same causal and page-table checks. Diagnostic calls that
request the global IDs continue to materialize them.

## Exporting runtime cores

Export publishes a directory entry in the shared model cache and prints its
path. In the examples below, replace `CACHE_ENTRY` with that path before running
`ignition convert`. Conversion requires an unused destination and does not append
a suffix. Do not delete an existing core merely to reuse its name. `MODEL` can also be a
supported repository ID or a local source-checkpoint directory. Ignition
downloads missing source weights, loads and tunes kernels, compiles forwards,
warms and captures execution variants, writes the core, and exits.
Compilation is enabled by default; `--no-compile` is for development.
The examples omit default settings. Configuration-file overrides still apply;
inspect `ignition export MODEL --help` and the printed preparation plan for the
resolved capacities. Select idle GPUs explicitly. Native serving listens on
`127.0.0.1:8000` unless configuration or `--host` / `--port` overrides it.
Add `--verbose` for per-phase detail or `--lock-gpu-clocks` to lock clocks during
autotuning.

### Re-exporting with cached weights

After an ordinary export, use `--reuse-weights` when rebuilding graphs with
the same checkpoint, TP size, architecture, and compatible weight layouts.
For a DeepSeek V4.1 TP4 export:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 --reuse-weights
flare-cli/target/release/flare run CACHE_ENTRY --gpus 0,1,2,3
```

Replace `CACHE_ENTRY` with the directory printed by this export. The command
uses the model's cached default version as its weight source and publishes
the resulting core as the default. Checkpoint loading, preparation, and
capture still run; compatible tuning and compilation caches remain reusable.
Use ordinary export after changing weight values or packing, or when no
compatible cached default exists. `--no-weights` instead hashes the live
weights and requires their exact payloads to be cached; it cannot be combined
with `--reuse-weights`.

## Nemotron 3.5 Bolt 74B-A9B 24GB

`nemotron-bolt-24gb` prepares
`nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB` on one SM120/SM121 GPU.
The recipe includes the C-RADIO encoder for still images. Video is not prepared. LiLiCorr uses the matching
`NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-LiLiCorr` checkpoint and defaults to
seven draft tokens with adaptive verification. Both checkpoints use the standard
Hugging Face hub cache (`~/.cache/huggingface/hub`), or `[paths].hub_cache` when configured.

This example limits preparation to eight concurrent requests and 64 target rows:

```sh
.venv/bin/ignition export nemotron-bolt-24gb --gpus 0 \
  --max-concurrency 8 --speculative-token-capacity 64
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/nemotron-bolt-images-lilicorr-c8.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/nemotron-bolt-images-lilicorr-c8.safetensors \
  --gpus 0
```

Use `--no-mtp` during preparation to omit the draft model. Mamba-2 prefill
uses b12x's packed selective scan; decode and speculative verification use
FlashInfer state updates. Continuation rows retain BF16 recurrent state,
convolution history, partial FP8 KV pages, and LiLiCorr context and rollback
records. Prefix reuse and speculative acceptance preserve that complete state
through the shared Helios cache contract. Image features enter causal prefill
and may cross chunk boundaries.

Shared experts overlap routing and routed experts for graph capacities through
64 rows. Larger capacities execute those branches serially. LiLiCorr's separately
scaled NVFP4 gate and up projections also overlap. Prepare with
`--no-stream-overlap` to place those projections and expert branches on the main stream.
Routing excludes padded target rows using the packed batch's valid-token count.
The 64-row speculative capacity covers eight requests with seven draft tokens each.
For concurrency 32 with seven draft tokens per request, use
`--speculative-token-capacity 256`.

## Qwen3.8 27B

`qwen3.8-27b` prepares `nvidia/Qwen3.8-27B-NVFP4` for text generation and Qwen
image requests on one GPU.
It uses the canonical Qwen3.5 dense decoder with tensor-scaled FP8 attention
projections and NVFP4 MLP and vocabulary weights. FP8 KV pages and Gated DeltaNet
continuations reside in device memory. The pinned BF16
`incoai/Qwen3.8-27B-DFlash2` draft consumes residual features from target layers
5, 19, 33, 47, and 61 before final normalization, shares the target embedding and
vocabulary head. The prepared noncausal proposal block contains the pending token
and the configured maximum draft count, supporting one through sixteen positions;
the checkpoint retains its declared eight-token block metadata. Speculation defaults
to seven draft tokens with adaptive packed verification capped at 128 physical
target rows and a 64-graph budget. Accepted GDN corrections commit into one
recurrent row per request. Five 2,048-token FP8 draft KV rings per continuation
track target consumption without lag and survive prefix snapshot/restore.
The recipe has no host-mapped tables.

Image preparation loads the snapshot's `model.visual.*` BF16 vision tower and
captures Qwen image graphs for 256, 1,024, 4,096, and 16,384 patches. Each
captured vision graph validates and sanitizes its patch window, encodes it, and
publishes image features into the shared `VisionState` feature arena through
`PreparedFeaturePublication`. Prefill replaces the embeddings at image-token
positions (token 248056) with the published rows. Each feature slot holds
16,384 BF16 vectors of width 5,120 (167,772,160 bytes, or 160 MiB).
`--image-concurrency` defaults to the smaller of four and `--max-concurrency`
and is configured on the command line. Fixed persistent vision storage declares
1,023,172,092 bytes (the 921,460,192-byte BF16 vision tower plus 101,711,900
bytes of float32 patch upload and handoff metadata), and each feature slot adds
167,772,160 bytes (1,694,260,732 bytes declared for four slots). Vision scratch
is released before graph capture; on DGX Spark GB10 (SM121) at concurrency 4,
a four-slot DFlash2 image export retains 25.15 GiB (27,000,832,000 bytes, 103
graphs) of fixed device storage versus 23.56 GiB (25,302,138,880 bytes, 99
graphs) for `--language-model-only` (+1,620.00 MiB).

`--language-model-only` omits the vision tower, image graphs, and vision
storage, producing the text-only catalog: no image frontend or three-axis prompt
positions are declared, the continuation row is 158,148,864 bytes (193,865,984
with DFlash2), and the tuning identity names `qwen38-dense.graph-inputs.v1`. An
image-enabled preparation stores a 256-byte larger row (158,149,120 bytes, or
193,866,240 with DFlash2) for the per-request rotary offset and names
`qwen38-dense.graph-inputs.v2` with the slot count and patch capacities. Because
default `qwen3.8-27b` and `qwen3.8-27b-qad` plans reserve image storage (for
four image slots on one 32 GiB SM120 GPU at four requests, fixed storage rises
from 27.64 GiB to 29.22 GiB), the planner refuses the default four-slot DFlash2
image plan with 31 GiB free on an RTX 5090. Use `--image-concurrency 1` for the
qualified profile below. `--language-model-only` retains the 27.64 GiB
text-only footprint, and lower `--max-concurrency` or `--no-mtp` can reduce
the memory requirement.
Combining `--language-model-only` with `--image-concurrency`, requesting image
preparation against a snapshot without `model.visual.*` weights, or requesting
image slots in `qwen3.8-27b` `ignition bench` is a usage error.

The decoder reads three-axis prompt positions from the frontend contract and
assigns the checkpoint's 11/11/10 interleaved sections to its 32 rotary
frequency pairs. A text-only preparation declares no prompt positions and rotates
every token at its own index. When a preparation declares three-axis positions,
each continuation row stores the offset between a request's rotary position and
its token index; decode, the DFlash2 draft, and snapshot/restore reuse that
offset, while KV page addressing keeps the token index.

Image export and serving with declared storage are qualified for `qwen3.8-27b`
on DGX Spark GB10 (SM121), including single-image, multi-image, and
restored-prefix image requests with DFlash2 enabled and disabled, and published
feature and prompt/decode logit comparison against the BF16-dequantized
Transformers reference.

On a 32 GiB RTX 5090 (SM120), the dense vision tower uses the Transformers
patch convolution and Torch variable-length FlashAttention. The compiled
configuration uses four request slots, one vision slot, a 2,048-token prefill
chunk, and DFlash2. Its core declares 95 graphs and 24.41 GiB of fixed device
mappings. Native serving is validated with a four-image prompt, image prefix
restoration, and four overlapping requests with one image request and three
text requests. Vision replay is checked against Transformers on the RTX 5090
at all four patch capacities. The image prompt feature and logit test
compares the RTX 5090 prepared path with the BF16 Transformers forward on GB10.
`docs/TODO.txt` tracks QAD image qualification and biased BF16 vision
projections on SM103.

```sh
.venv/bin/ignition export qwen3.8-27b --gpus 0 --max-concurrency 4 \
  --image-concurrency 1 --prefill-chunk-size 2048 --autotune-effort off
```

Prepare on the same GPU architecture as the serving device:

```sh
.venv/bin/ignition export qwen3.8-27b --gpus 0
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/qwen38-27b-tp1.safetensors
```

`qwen3.8-27b-qad` selects the pinned
`local-inference-lab/Qwen3.8-27B-NVFP4-QAD` checkpoint. Its calibrated NVFP4 MLPs,
MXFP8 GDN projections, BF16 full-attention and vocabulary weights, and trained
FP32 normalization weights retain their stored precision by default.
`--online-mxfp8` converts eligible BF16 target attention/MLP projections and
DFlash2 context, attention, and MLP projections to MXFP8 while loading. Existing
packed weights, normalization, grouped-convolution parameters, and candidate
selector weights are unchanged. With a BF16 checkpoint vocabulary head,
`--draft-head-quantization nvfp4` or `mxfp8` creates a separate proposal head;
the target vocabulary head retains BF16 precision. For example:

```sh
.venv/bin/ignition bench qwen3.8-27b-qad --online-mxfp8 --draft-head-quantization nvfp4 --gpus 0
```

Use `--mtp-draft-tokens N` to select zero through fifteen prepared draft tokens.
Width-one rounds retain draft context so adaptive verification can resume wider
rounds. The proposal block, GDN correction records, and convolution rollback
storage derive from the configured maximum verification width. Packed target
capacity remains independent of the logical request-by-width sampling capacity.
Planning reserves 193,866,240 continuation bytes per row for image-enabled
preparations (193,865,984 with `--language-model-only`), the supported
sixteen-position maximum; narrower preparations allocate their exact smaller
continuation layout.

For eight concurrent text-only requests on `qwen3.8-27b-qad` with fifteen drafts
and a 64-token packed target budget (omit `--language-model-only` only when
testing unqualified QAD image preparation):

```sh
.venv/bin/ignition export qwen3.8-27b-qad --gpus 0 --language-model-only \
  --max-concurrency 8 --prefill-chunk-size 4096 --mtp-draft-tokens 15 \
  --speculative-token-capacity 64 --speculative-graph-budget 64 \
  --online-mxfp8 --draft-head-quantization mxfp8
```

The recipe context capacity is 262144 tokens.
`--no-mtp` skips the draft download and omits its weights and state during preparation;
`flare run CORE --mtp-draft-tokens 0` selects the core's ordinary graphs.

For complete GPU graph round latency without core export, use:

```sh
.venv/bin/ignition bench qwen3.8-27b --gpus 0 --output /tmp/qwen38-rounds.json
```

This prepares only the selected benchmark graph catalog. Defaults cover request
batches 1, 2, and 4, verification width eight, and consumed contexts 512, 2,048,
8,192, and 16,384 tokens. Timing uses real prefilled contexts and restores full
cache and speculative state before each sample, outside CUDA event timing.
The [benchmark CLI](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#gpu-graph-latency-benchmark) defines workload
selection, repetitions, seeds, and the equal-weight latency score. Native
serving measurements use an exported core with `flare run`.

To time a complete Inductor-compiled prefill graph at one exact chunk size:

```sh
.venv/bin/ignition bench qwen3.8-27b --gpus 0 --prefill \
  --prefill-chunk-size 4096 --contexts 0 --output /tmp/qwen38-prefill.json
```

`--contexts` specifies consumed tokens preceding the timed chunk. Admission,
prefix preparation, and state restoration remain outside timing. DFlash2
context assimilation is included by default; add `--no-mtp` for target-only
prefill. This mode prepares no decode or speculative round graphs.

## Qwen3.8 Flash

Export Qwen with up to five MTP draft tokens per round:

```sh
.venv/bin/ignition export qwen3.8-flash --gpus 2
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/qwen38-tp1-mtp5.safetensors

.venv/bin/ignition export qwen3.8-flash --gpus 0,1
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/qwen38-tp2-mtp5.safetensors
```

The pinned checkpoint serves its trained context of 262144 tokens. A checkpoint
directory whose `config.json` carries the YaRN rotary parameters from the
[model card](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) serves `factor`
times that context, up to 1048576 tokens at `factor` 4.0. Copy or link the
pinned snapshot's files into a directory, set the block below under
`text_config`, leave `max_position_embeddings` at 262144, and export the
directory:

```json
"rope_parameters": {
  "mrope_interleaved": true,
  "mrope_section": [11, 11, 10],
  "rope_type": "yarn",
  "rope_theta": 10000000,
  "partial_rotary_factor": 0.25,
  "factor": 4.0,
  "original_max_position_embeddings": 262144
}
```

```sh
.venv/bin/ignition export /path/to/qwen38-yarn --gpus 0 --max-concurrency 8
```

The rotary tables take their frequencies and attention factor from the
installed Transformers YaRN implementation, and the plan report records the
scaled context and the rotary parameters. YaRN is static: the same scaled
frequencies apply to every prompt length, so a scaled core is a different
serving configuration from the native core at short prompts as well. The
recipe refuses a `rope_type` other than `default` or `yarn`, an
`original_max_position_embeddings` other than 262144, and a `factor` whose
context is not 64-aligned or exceeds 1048576. A scaled context is not
measured on SM103 and planning rejects it there; DFlash2 speculation also
rejects contexts above the pinned draft's 262144-token
`max_position_embeddings`.

Qwen defaults to 32 concurrent requests, five MTP draft tokens, and 128 target-token
rows, with explicit flags and configuration taking precedence. Verification is
packed: concurrent requests share the physical target-token budget across
ragged draft prefixes, with 21 packed graphs and 7 width-one graphs at the
default concurrency. A core's capacities are fixed at export.

`ignition export qwen3.8-flash --speculative-method dflash2` selects
[`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2)
at revision `a22a1744e85c17364dcc54a6a420af7135d4c7f6` instead of the checkpoint's
MTP module. Draft proposals use an eight-token block and up to seven verified
drafts; the default is five drafts and 128 target-token rows. The target
captures completed zero-based layers 5, 15, 25, 35, and 45 after averaging its four
hyperconnection streams. Five independent draft attention layers retain the last
2,048 accepted target positions. These rings are included in continuation
snapshots and restored with the target's GDN, QSA, PLE, and position state.
Mixed prefill and YaRN contexts above the pinned draft's 262,144-token
`max_position_embeddings` are rejected; separate prefill and verification graphs
retain the same target arithmetic. `--online-mxfp8` converts the draft's eligible BF16
projections, and `--draft-head-quantization nvfp4` or `mxfp8` prepares a separate
proposal vocabulary head. Target weights retain checkpoint precision.

`ignition export qwen3.8-flash --force-moe-decode-a16` prepares the NVFP4 target
routed experts as one packed W4A16 weight owner. Decode and speculative
verification use A16 at every row count; separate prefill graphs use calibrated
A4 from the checkpoint activation scales. The option requires SM120/121 and
rank-local intermediate width divisible by 64 (TP1/2); mixed prefill is rejected
because its prompt and decode rows share one expert call. Shared experts and MTP
retain their declared precision. Preparation records the resolved option in the
plan and `PreparationManifest`; compatible weight reuse requires the packed
layouts and activation scales prepared for that option.

`ignition export qwen3.8-flash --expert-scale-compression csf` (or `qwen4-35b-a3b`)
losslessly compresses NVFP4 routed-expert block scales on SM120/121 GPUs and
retains compressed CSF scales during loading with one shared per-rank scratch
buffer instead of expanding them into GPU memory. The option defaults to native
uncompressed scale loading, requires SM120/121 GPUs and NVFP4 routed experts,
cannot accompany `--tiered-moe-offload`, and is recorded in the plan,
`PreparationManifest`, and cache identity.

`ignition export qwen3.8-flash --gpus 0,1 --shard-hyperconnections` partitions
the 320-wide hyperconnection bottleneck across ranks, including target and MTP
final mixers. Each rank loads its down-projection rows and up-projection columns;
normalization and residual injection stay replicated. Partial gate logits round
to BF16 before transport, and the reduced BF16 logits feed sigmoid and the stream
mean. This changes reduction rounding relative to the replicated projection.
The option requires TP2 or TP4 and is recorded in the core's rebuild metadata.
Replicated execution is the default: the compute savings must outweigh the extra
10,240-element reduction per mixer and token. Changing the option requires a
fresh export; `--reuse-weights` requires matching prepared weight layouts.

Vision recipes accept `--image-concurrency N` on the command line, independently
of `--max-concurrency`, defaulting to `min(4, max_concurrency)`. Text-only
recipes do not accept `--image-concurrency`.
Helios reserves a feature slot when a request needs vision computation. Requests
whose image spans are already covered by a reused prefix checkpoint need no
feature slot. Requests needing a slot queue when those slots are occupied;
eligible requests continue to admit. A reserved slot remains owned until
request retirement, including completion of outstanding GPU work after cancellation.
The limit does not change images per request or the prepared patch capacities.
Changing it requires exporting the core again.
Cores with vision require the prepared feature-slot capacity and binding.
Images replay one at a time into bounded windows in the request's feature buffer.
Chunked prefill consumes each window before the buffer is reused. Combined image
tokens may exceed the buffer's capacity; each image must fit one window and a
captured patch capacity. HTTP body and total context limits also apply.
PNG, JPEG, static WebP, and non-animated GIF data URLs are accepted.

For Qwen3.8 Flash, each feature slot holds 16,384 BF16 vectors of width 2,560: 80 MiB per
rank. Four image slots therefore reserve 320 MiB even with 32 active request slots.

N-gram tables use indirect delivery exclusively: every graph consumes compact
GPU row buffers filled by Helios. Qwen PLE tables are stored once in the core.
Helios reads the 26.8 GiB table from disk by default, sharing the reader and
row cache across local GPUs;
`flare run --embedding-table-storage ram` keeps it in resident host memory.
The graph publishes GPU-produced lookup IDs before layer
0 and waits for row delivery at the layer-1 consumer. Disk and RAM delivery
use the same prepared model graphs; the flag selects table storage only.

## GLM 5.3 Flash

The GLM recipe supports one, two, or four GPUs, including TP1 on DGX Station.
Its logical context is 1,048,576 tokens; the default 4096-token prefill chunk
controls graph execution size independently of that context. The
`glm-5.3-flash` alias selects `nvidia/GLM-5.3-Flash-FP4-Local`.

`glm-5.3-flash-nvfp4` selects
`local-inference-lab/GLM-5.3-Flash-NVFP4@378ca54585c46542bad1f3cb3ed0d73ae51cdb62`.
It retains BF16 text and vision projections, calibrated NVFP4 target experts,
and MXFP8 draft experts. Target sampling retains the BF16 vocabulary head. The
draft layer proposes with an NVFP4 copy of that head, quantized at load;
verification uses the BF16 head.

This checkpoint is qualified on four SM120 GPUs at TP4 only: it exports with
every warmup and capture and serves, and its first-token log probabilities on
token-ID prompts differ from vLLM's by no more than two vLLM runs differ from
each other. GIF and JPEG image answers are less reliable than vLLM's. TP1, TP2,
SM103 and SM121 are not qualified; `docs/TODO.txt` lists the open checks. Its
MXFP8 draft experts require SM120 or
SM121. On SM103, preparation refuses them before any rank starts unless
speculation is disabled with `--no-mtp`. Its indexed weights total
198,042,331,512 bytes; split evenly across two GPUs they occupy 99,021,165,756
bytes (92.2 GiB) each, before replicated tensors and runtime allocations.

Routed-expert activation precision differs between the two checkpoints. On SM120
and SM121 the calibrated checkpoint's target experts, declared plain NVFP4, run
NVFP4 activations (A4) at every batch size, and its MXFP8 draft experts run
MXFP8 activations (A8). The NVIDIA checkpoint's target experts, declared with
compressed block scales, run 16-bit activations (A16) for decode with A4 launches
for prefill, and its draft experts run A16. A comparison between the two
checkpoints, or against another runtime, accounts for this difference. The
chat template's default reasoning effort is max, so a runtime that defaults to
another effort renders different prompts unless the request names the effort.

The NVIDIA alias annotates matching bundled template bytes locally. The
calibrated checkpoint's pinned bundled digest selects the canonical inference
template from `zai-org/GLM-5.3-Flash@46a050bec13002ad29ee795c16e61cf4fa3c4a9c`,
downloaded through the configured hub cache once, before any rank starts, so a
failed download is reported from the command line at every rank count. The
model author's template defines the prompts, and the canonical copy differs
from the checkpoint's bundled copy in one rendered way: a message with null
content, such as an assistant message that only calls tools, renders no text,
where the bundled copy writes the word `None` into the history. Tool results
render identically (the bundled copy matches them by scanning, the canonical
one by sorting). Unknown bundled bytes
are rejected with their digest. The template is not part of the checkpoint
snapshot, so downloading the checkpoint does not fetch it. An offline host needs
that revision in its hub cache before export. On a connected host, run

```sh
hf download zai-org/GLM-5.3-Flash chat_template.jinja \
    --revision 46a050bec13002ad29ee795c16e61cf4fa3c4a9c --cache-dir <hub cache>
```

and copy the resulting cache entries to the offline host's hub cache.

Projection formats follow each checkpoint's ModelOpt declarations. The NVIDIA
checkpoint uses MXFP8 for KDA Q/K/V, dense MLPs, and the vocabulary head;
block-FP8 with FP32 scales for MLA projections and shared experts; and BF16 for
recurrent gates, indexer projections, and MLA key/value absorption. Compatible
projections are fused within each precision group. Normalization retains BF16
or FP32 checkpoint weights. On the NVIDIA checkpoint, learned drafts use the
target MXFP8 vocabulary head.

Image preparation includes the checkpoint's replicated vision tower and native
image processor. The tower merges four patches into each image feature, with
captured capacities from 64 through 32,768 patches. Each feature slot holds an
8192-feature window; the shared scheduler reuses that window as image prompts
advance. `--image-concurrency` defaults to the smaller of four and text
concurrency. `--language-model-only` omits image weights and graphs.

### Prefill context transport

Context-parallel prefill builds each layer's global latent slab from every rank's
cache with one of two transports. Peer pull reads the peers' caches directly. The
ring packs each rank's latent records, gathers them in windows of 65,536 records
per rank through b12x's neighbor-only ring byte gather (a kernel run by eight CTAs
through the channel's peer-accessible staging banks, not a copy engine), and
scatters them into the slab. Peer pull is the default.

With one host, four ranks on SM120 GPUs, compiled forwards, and
`--autotune-effort default` or `audit`, the
"Tune prefill context transport" phase races the two transports. It runs after
child kernel tuning and before model-forward compilation and capture, and binds the
winner to every prefill gather. Both transports must reproduce exact latent bytes
and slab padding, and the winner must also reproduce them at a length the race never
times. The race scores each transport by its mean latency over gathers at 5
positions, 8,191 positions, and the full slab, so the longest context dominates the
choice. Every rank must select the same transport, or preparation fails. The
selected implementation and the race's record are reported under
`context_compositions` in preparation measurements.

Control. `--autotune-effort off`, eager forwards
(`--no-compile`), and `--no-context-parallel` prepare without the race and keep peer
pull. Other GPU architectures, other rank counts, and TP1 never run it, and
cross-host preparation keeps its RoCE gather. If the race fails, preparation stops
with its error; use one of the options above to prepare without it.

Costs. The race compiles and captures one trial forward per transport on every
preparation, as the Kimi candidate-selection race does; a cached selection skips
only the timing. The ring's staging and kernel plans exist whenever the race runs,
even if pull wins. When the ring is selected, each prefill forward allocates a
record window in its graph pool: 65,536 records of 528 bytes for each of the
context-parallel ranks, 132 MiB at four ranks. The ring runs
every window of the prepared slab whatever the context length, so its latency has a
floor proportional to the window count, one per 65,536 records per rank; for short
contexts peer pull is faster, and peer pull's latency grows with the context. The
private trial holds a full slab, the peer cache and a record window per GPU, in
addition to the model's memory, and is released before KV sizing.

Qualification. Qualified: TP4 on one host with four RTX PRO 6000 Blackwell GPUs
(SM120, PCIe Gen4 x16) in which `nvidia-smi topo -m` reports every GPU pair as NODE
(PCIe through host bridges, one NUMA node). There the race selects the ring, and a
TP4 core of `nvidia/GLM-5.3-Flash-FP4-Local` prepared with FlashInfer 598c8547
serves prompts of 258,000 tokens with the ring. Not qualified: TP2, GPUs
behind PCIe switches or in host-bridge arrangements other than this host's, SM121,
and loading cores prepared before the race existed.

Selection cache keys cover geometry and executable identities, as for every
collective race; they do not cover PCIe wiring. Both transports reproduce the same
bytes, so a winner cached under different wiring costs speed only, not
correctness. To race again after changing a host's wiring, delete the `preparation`
directory under `<kernel_cache>/b12x` (by default `~/.cache/flare/kernels/b12x/preparation`).
That discards every cached tuning selection kept there, and the next export tunes
again.

## DeepSeek V4.1 Flash

The `deepseek-v4.1-flash` alias selects `deepseek-ai/DeepSeek-V4.1-Flash-1017`
and supports TP3 and TP4 text generation, reasoning, DSML tool calls, and images
when the checkpoint contains its vision encoder.
TP3 partitions the 2304-wide routed and shared experts into 768-wide shards
without padding. Attention partitions whole output groups: padding eight groups
to nine gives each rank three groups and 24 heads. The last rank's extra group
has zero query and output weights; all checkpoint weights and scales remain
unchanged. Vocabulary shards contain 43136 rows each; the 128 extra gathered
logits are excluded before sampling. Engram's projection input columns divide its 24 heads evenly across three
ranks. Every host stores full Engram tables in checkpoint row order; local ranks
share table reads and bounded host caching. Graphs request canonical table rows,
and each rank selects its head columns for the partial projection before reduction.
Exports use the native DeepSeek V4.1 prompt encoder and include only the tokenizer
asset. Vision exports bind the atomic `<｜deepseek_image｜>` token as ID 129264,
which must agree with checkpoint `image_token_id`. Cores without explicit
prompt-encoder metadata use their tokenizer and Jinja template.
Sampling defaults are temperature 1.0 and top-p 1.0, following the
[model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017#minimal-inference).
Target vocabulary projections keep the checkpoint's BF16 weights and produce
FP32 logits for generation, prompt scoring, and cached-prefix resume. Proposal
head precision is configured separately with `--draft-head-quantization`.
Preparation losslessly compresses backbone and DSpark MXFP4 expert scales with
CSF by default. Compressed scales stay resident, with shared
expansion buffers reused by serial expert layers. Planning conservatively estimates
3% less resident weight storage; loading measures the actual allocation.
`--expert-scale-compression native` preserves native scales. MLA arithmetic defaults
to BF16; `--mla-compute-mode auto` lets b12x select arithmetic while preserving
packed KV storage.
DSpark is its learned draft method. Preparation defaults to seven draft tokens,
32 concurrent requests, a 4096-token prefill chunk, a 128-row physical target
capacity, and a budget of 64 packed round graphs. Positive-depth DSpark uses
packed GPU prefix selection automatically.
Each captured round contains proposal generation, GPU prefix allocation, target
verification, and accepted-state commit. Width-one graphs retain draft context
without generating proposals. Ordinary graphs remain available for native
`--mtp-draft-tokens 0`; `--no-mtp` omits draft weights during preparation.
Standalone proposal, verification, and joined wider speculative graphs are not
registered in the packed catalog. Image preprocessing preserves the checkpoint's
row-major patch layout and 1024-token image limit.

`--speculative-token-capacity` bounds physical target rows;
`--speculative-graph-budget` independently controls the number of packed rounds.
For each power-of-two request bucket `B`, the catalog retains capacities
`B + 1` and `min(token_capacity, B * (draft_tokens + 1))` when that interval is
nonempty. These endpoints preserve the smallest positive aggregate draft budget
and full-width verification wherever it fits. Width-one continuations cover
every request bucket independently and do not consume the packed graph budget.

Additional graphs refine the largest ratio between adjacent capacities across
all buckets. Each refinement inserts the integer nearest the geometric midpoint
that minimizes the larger resulting ratio. Equal ratios prefer smaller batches,
then smaller capacities. Comparing ratios gives each batch the same relative
resolution rather than assigning all graphs to the largest absolute row range.
At a fixed row cap, increasing the graph budget adds one distinct graph at a
time and preserves every graph already selected. Integer row capacities limit
the available resolution: larger budgets saturate at every valid capacity.
Budgets below the endpoint count fail before preparation; the default request
and token capacities require at least 12 packed graphs.

With seven drafts, 128 target rows, and a 64-graph budget, the catalog contains:

| Captured request capacity | Packed graphs | Minimum / maximum target rows |
|---|---:|---:|
| 1 | 7 | 2 / 8 |
| 2 | 10 | 3 / 16 |
| 4 | 12 | 5 / 32 |
| 8 | 12 | 9 / 64 |
| 16 | 14 | 17 / 128 |
| 32 | 9 | 33 / 128 |

These 64 combined packed rounds and six width-one continuations are separate
from ordinary decode, prefill, maintenance, and vision graphs. The persistent
preparation catalog prints every selected capacity. At batch 32, the 128-row
cap permits four target rows per request on average, while proposal generation
still produces seven drafts per request. Raising the row cap permits longer
aggregate verification prefixes; raising the graph budget improves resolution
within that cap and increases capture and retained graph resources.

The host owns admission, cohort membership, and cache reservations. The captured
round assigns prefixes from native proposal confidence and reports one terminal
completion. Native scheduling compares complete measured round cost and expected
emitted-token value across the packed and width-one candidates. Prefix limits
include output and context budgets, grammar constraints, and host-stop barriers.
Physical target padding executes at the captured row capacity.
Its 188.8 GiB of Engram tables are stored once in the core in checkpoint
row order. Every host needs the complete tables; local ranks share their
reader and host cache. Projection input columns are assigned round-robin by
hash head, so each TP4 rank computes two bigram, two trigram, and two four-gram
head contributions and reduces its partial projection before residual mixing.
Table rows and projection scales retain checkpoint precision.
Disk storage reads rows on demand through bounded direct-I/O staging;
`flare run --embedding-table-storage ram` loads the complete tables into
ordinary resident memory. Both modes copy compact rows into each rank's prepared
buffers and signal captured consumer events. Preparation appends the immutable
checkpoint spans without materializing the tables.
For disk storage, `--embedding-table-resident-scales` retains the original scale
bytes in RAM and removes scale reads on row-cache misses. This is enabled by
default on discrete GPUs and disabled when any selected GPU shares host memory.
Use `--no-embedding-table-resident-scales` to disable it explicitly. The scale
planes are shared across local ranks and add to the host's row-cache budget.
The loader reserves this memory before sizing KV storage.
Export with the recipe defaults on four available GPUs, then optionally create
a standalone packed file and serve it:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek41-tp4.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/deepseek41-tp4.safetensors \
  --gpus 0,1,2,3
```

For four DGX Sparks with one GPU per host, replace `--gpus 0,1,2,3` during
export with `--gpus 0 --ranks 4 --rendezvous 10.200.0.12:29630` and start an
`ignition join` process on each peer. Rank zero retains the checkpoint; peers
request their weight ranges during preparation. From a paired controller, use
`flare orbit run maxwell:/data/flare-runtime/deepseek41-tp4.safetensors --cluster sparks --gpus 0`
with a four-node `sparks` cluster. The prepared model uses RoCEnante collectives
across hosts. See [multi-host preparation and serving](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for
preparation authentication, orbit setup, and rank placement.

For three Sparks, use `--ranks 3` and join peer ranks 1 and 2. Launch the TP3
core with `flare orbit run NODE:CORE --nodes NODE,PEER1,PEER2 --gpus 0`,
listing hosts in preparation rank order.

On GB10, a TP3 core with 32 concurrent requests, four image slots, seven
DSpark drafts, BF16 MLA, and CSF expert scales occupies about 104.7 GiB per
rank before physical cache backing. Use `--memory-limit=-1G` when launching
this configuration to retain a 1 GiB reserve. The integrated-memory planner
also preserves its separate 5% system allowance and 2 GiB host allowance.
A 4 GiB reserve leaves insufficient memory for continuation rows. Disk-backed
Engram tables retain the default 1 GiB row cache per host.

`--image-concurrency` defaults to the smaller of four and `--max-concurrency`.
For example, add `--max-concurrency 64` during export to
prepare 64 text request slots while retaining four independent image feature slots.
The native server can lower text concurrency at load time. Engram histories
exclude image positions, so n-grams cannot cross an image boundary.

DeepSeek V4.1's logical cache pages cover 128 tokens across compressed latent and
index regions with different byte sizes. Continuation rows retain sliding
windows, pending compression state, partial pages, DSpark context windows, and the
last hidden state. Both use runtime-sized virtual ranges; exported cores
contain their layouts and capacity bounds without cache payloads.
Engram indexing runs in the graph over committed history and candidate tokens.
The three preceding tokens live in continuation state, including reused prefixes.
DSpark proposals, target verification, and accepted-state commit use the shared
native speculative contract; Helios contains no DSpark model implementation.

The optional preparation flags `--draft-head-quantization nvfp4` and
`--markov-head-quantization nvfp4` select independent NVFP4 copies of the draft
vocabulary head and Markov output projection. Both use BF16 activations; the
Markov kernel's BF16 output is widened to FP32 before bias addition. Target
verification retains the checkpoint head. Omitting these flags preserves the
checkpoint precision. Each selection requires tuning, capture, and core export;
it cannot change an existing core at serving time. The same options apply to
the DeepSeek V4 Flash recipe. Quantization changes proposal probabilities and can
change acceptance and throughput; measure both separately and together.

DeepSeek V4.1 also accepts `--draft-head-quantization mxfp8` for an E4M3
proposal head with one power-of-two scale per 32 weights. The recommended
default is checkpoint precision: omit `--draft-head-quantization` to select it.
Use `--draft-head-quantization mxfp8` when reducing draft projection bandwidth
is useful while retaining BF16 activations, target checkpoint weight storage,
and the checkpoint Markov projection. It retains a separate quantized copy in
addition to the target weights, using more GPU memory. The initial weight
estimate excludes the extra copy;
preparation reports the actual allocation and sizes cache backing after loading.
It changes the proposal distribution and seeded text;
verification must use the actual proposal probabilities. Rebuild the core
when changing this preparation option.

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --draft-head-quantization mxfp8
```

DeepSeek V4.1 also accepts `--markov-head-quantization fp8`. It stores the draft
Markov output weights as E4M3 values with one FP32 reconstruction scale per
vocabulary row. The flag is independent of `--draft-head-quantization`; omit it
to retain checkpoint precision. Both the fused batch-one and wider prepared
Markov paths form FP32 transition scores, and the proposal draw and retained
rejection distribution use those same scores. Target vocabulary weights remain
BF16 and target logits remain FP32. Row-scaled FP8 is lossy draft arithmetic,
so seeded text and acceptance may change. To prepare NVFP4 draft vocabulary
weights together with FP8 Markov weights while retaining the recipe's other
defaults, run from the repository root:

```sh
.venv/bin/ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8
```

Use an ordinary export when first changing either head's weight format.
`--reuse-weights` trusts the previous core's weight bytes, while
`--no-weights` requires the exact changed payloads to be cached already.

`--vocabulary-parallel-sampling` keeps DeepSeek V4.1 proposal and verification
probabilities on their vocabulary-owning GPUs. Only normalization statistics,
selected-token probabilities, and residual winners cross ranks. The default is
disabled. Single-host PCIe requires TP4 for this option because `DcpAllToAll`
has no TP3 gather; cross-host SM121 (GB10) deployments over RoCE support TP3,
TP4, and TP6.
The option requires positive learned draft depth and supports BF16 or
row-scaled FP8 Markov weights; NVFP4 Markov weights are unsupported. Target
vocabulary weights and logits retain BF16 and FP32 precision. Full softmax and
greedy targets are supported; top-k, top-p, and min-p filtering must remain
disabled, as in the recipe's default policy. Raw generation logprobs and grammar
constraints remain available. Block rejection changes seeded output relative to
the full-vocabulary serial sampler.

For a TP4, single-request configuration with seven drafts, run:

```sh
.venv/bin/python -m ignition export deepseek-v4.1-flash --gpus 0,1,2,3 \
  --max-concurrency 1 --mtp-draft-tokens 7 --speculative-token-capacity 8 \
  --prefill-chunk-size 4096 --expert-scale-compression native --mla-compute-mode bf16 \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8 \
  --vocabulary-parallel-sampling
```

Use a fresh weight export when first enabling this option: the Markov head's
stored vocabulary partition changes. Qualified: complete-model serving at TP4
with one concurrent request. Not qualified: higher concurrency.

## DeepSeek V4 Flash

DeepSeek V4 Flash uses `local-inference-lab/DeepSeek-V4-Flash-Vision-Exp-lossless-CSF`, including its
vision encoder and checkpoint-integrated DSpark model. The `deepseek-v4-flash`
alias prepares five draft tokens by default, with adaptive verification. It
accepts images within its image-token budget and has no offloaded embedding tables.
Exports use the native DeepSeek V4 prompt encoder, carry only the tokenizer asset,
and bind the atomic `<｜deepseek_image｜>` placeholder as token 129264.
Both native DeepSeek encoders default to thinking enabled and high effort, accept
`low`, `high`, `xhigh`, and `max`, and reject `drop_thinking`, assistant
continuation, and `add_generation_prompt=false`. DeepSeek V4 rejects numeric
effort. DeepSeek V4.1 also accepts integer scores from 1 through 100 in
`reasoning_effort` or `chat_template_kwargs.reasoning_effort`; these are prompt
hints rather than token budgets. See [reasoning controls](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/api.md#reasoning-sampling-and-usage)
for request examples and named-level mappings. System-prefix caching
derives reusable token prefixes from the official encoder's rendered conversations.
Cores that carry a Jinja template instead of prompt-encoder metadata render
with that template and require both tokenizer and template assets.
Use two or four available GPUs for preparation and serving:

```sh
.venv/bin/ignition export deepseek-v4-flash --gpus 0,1,2,3
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek4-tp4.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/deepseek4-tp4.safetensors \
  --gpus 0,1,2,3
```

The 160 GB checkpoint exceeds one DGX Spark's memory, so Spark serving runs
tensor-parallel across two or four hosts, one rank per host, reducing through
RoCEnante over their ConnectX-7 ports. One runtime carries the hidden and
prefill reductions, the vocabulary gathers, the DSpark Markov gather, and the
sampling broadcasts. Multi-host export requires the checkpoint in rank zero's
hub cache at the declared revision; it does not download. On rank zero, whose
preparation address is `10.200.0.12`:

```sh
.venv/bin/ignition export deepseek-v4-flash --ranks 2 \
  --rendezvous 10.200.0.12:29630 --gpus 0 --max-concurrency 16
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/deepseek4-spark-tp2.safetensors
```

On the peer:

```sh
.venv/bin/ignition join 10.200.0.12:29630 --rank 1 --ranks 2
```

Four Sparks use `--ranks 4` and join peer ranks 1 through 3. Serve through
`flare orbit run spark1:/data/flare-runtime/deepseek4-spark-tp2.safetensors --cluster sparks`,
following the [multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for preparation authentication
and rank placement. On GB10, a TP2 core with sixteen concurrent requests
and 8192-token chunks allocates 85.3 GiB per rank and, at the default 4 GiB
reserve, 14.4 GiB of KV cache. Image requests and four-Spark TP4 have not
been run on GB10.

V4 uses 256-token logical pages containing 64 C4 latent records with an FP8
retrieval index, or two C128 latent records with dense history attention. Each latent page
stores FP8/BF16 payloads followed by its own scale footer. Continuation rows
preserve the complete 128-token compression interval, C4 overlap, sliding
windows, partial pages, and DSpark context. Only accepted tokens update the
continuation state. Bidirectional image spans stay within one prefill chunk;
the scheduler shortens a preceding text chunk when necessary. Image preprocessing,
feature delivery, text execution, and output parsing all run natively in Helios.
Cores with 128-token V4 pages are incompatible and must be re-exported.

## MiMo V2.6 Pro MOPD

MiMo V2.6 Pro MOPD uses `XiaomiMiMo/MiMo-V2.6-Pro-MOPD` with checkpoint
MXFP4 experts, block-FP8 dense projections, and BF16 draft and vision weights.
The `mimo-v2.6-pro-mopd` alias prepares text, images,
and seven DFlash draft tokens with adaptive verification. Audio is not prepared.
The recipe supports two, four, or eight GPUs. This example selects eight:

```sh
.venv/bin/ignition export mimo-v2.6-pro-mopd --gpus 0-7
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/mimo-v26-pro-mopd-tp8.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/mimo-v26-pro-mopd-tp8.safetensors \
  --gpus 0,1,2,3,4,5,6,7
```

Global attention uses paged KV storage; continuation rows retain sliding-window
KV, partial pages, and accepted DFlash context. DFlash consumes selected target
layer features and predicts an eight-position block containing the pending
token and seven proposals. Helios uses the shared speculative execution contract;
draft modeling and state updates are captured by Ignition. The vision encoder
publishes compact image features for causal text prefill. Loading with
`--mtp-draft-tokens 0` selects ordinary execution without draft-state updates.
Image resize bounds and normalization come from the checkpoint's
`preprocessor_config.json` and are packaged for the native frontend.

## MiMo V2.6 Flash RL

MiMo V2.6 Flash RL uses `XiaomiMiMo/MiMo-V2.6-Flash-RL` at revision
`f657ba2f7d24c9adc5730675baaa2d34de878a49`, a 48-layer, 256-expert sibling of
MiMo V2.6 Pro MOPD with the same checkpoint formats, chat template, tokenizer,
and DFlash draft structure. Its global-attention layers store four KV heads and
its sliding-window layers eight, and its fused-QKV projections are stored as four
checkpoint shards, so the `mimo-v2.6-flash-rl` alias prepares two or four ranks.
The alias prepares text, images, and seven DFlash draft tokens with adaptive
verification; audio is not prepared. The API advertises the model as
`MiMo-V2.6-Flash-RL`.

The 173 GB checkpoint exceeds one DGX Spark's memory, so Spark serving runs
tensor-parallel across two hosts, one rank per host, reducing through RoCEnante
over their ConnectX-7 ports. Multi-host export requires the checkpoint, including
its `dflash/` directory, in rank zero's hub cache at the declared revision; it
does not download. The example prepares sixteen concurrent requests with
8192-token prefill chunks on two Sparks, following the
[multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for preparation authentication and rank
placement. `--lock-gpu-clocks` needs root or passwordless `sudo` for
`nvidia-smi` on both hosts; omit it otherwise. On rank zero, whose preparation
address is `10.200.0.12`:

```sh
.venv/bin/ignition export mimo-v2.6-flash-rl --ranks 2 \
  --rendezvous 10.200.0.12:29630 --gpus 0 --max-concurrency 16 \
  --prefill-chunk-size 8192 --native-dense-activations \
  --autotune-effort audit --lock-gpu-clocks
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/mimo-v26-flash-rl-spark-tp2.safetensors
```

On the peer:

```sh
.venv/bin/ignition join 10.200.0.12:29630 --rank 1 --ranks 2
```

A `[models."mimo-v2.6-flash-rl"]` section with `max_concurrency = 16` in the
[configuration file](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#33-configuration-file) makes that capacity the
host's default; the chunk size and tuning options are command-line flags.

Serve the core through `flare orbit run` with a two-node cluster whose
first node holds the core, or from both hosts directly:

```sh
flare orbit run spark1:/data/flare-runtime/mimo-v26-flash-rl-spark-tp2.safetensors \
  --cluster sparks --name mimo --host 0.0.0.0

./flare/target/release/flare run /data/flare-runtime/mimo-v26-flash-rl-spark-tp2.safetensors \
  --rank 0 --rendezvous maxwell:29800
./flare/target/release/flare run --rank 1 --rendezvous maxwell:29800
```

Orbit sends the peer its rank's data once over the ConnectX-7 link, about
88 GB, before loading starts.

On one host with two or four GPUs, select them with `--gpus` as for the Pro
checkpoint. On GB10, a TP2 core with sixteen concurrent requests and
8192-token chunks loads 93.9 GiB per rank and, at the default 4 GiB reserve,
9.9 GiB of KV cache. Image requests have not been qualified on GB10.

## Step-5 Preview

Step-5 Preview uses `stepfun-ai/Step-5-Preview-NVFP4`. The
`step5-preview-nvfp4` alias prepares text, images,
and three causal MTP draft tokens with adaptive verification on four, eight, or
sixteen GPUs. Checkpoint NVFP4
routed experts use W4A4. Routed experts declared BF16 in checkpoint metadata
are converted to NVFP4 during loading and use b12x W4A16 with BF16 activations;
the converted weights are retained in captured graphs and exported cores.
Shared, dense, and MTP MLP gate/up weights are packed and converted to MXFP8
during loading. Target-model projections select BF16 or quantized activations
through autotuning. MTP projections retain BF16 activations to bound rounding
error through the predictor feedback chain. Down and attention projections remain
BF16, with FP32 residual accumulation. Paged and sliding-window
K/V, including MTP windows, use FP8 E4M3 with unit descales;
sliding attention consumes live candidates in BF16 before committing them to FP8 history;
Q/K normalization and rotary computation retain their BF16 rounding before the
FP8 store. With CSF scales and shared scratch, the concurrency-16/MTP3 graph
catalog, including vision, fits on four RTX PRO 6000 Blackwell GPUs. This
memory-constrained example limits speculative target rows to 16 and selects
fixed-width serving, with width-one execution at batches that cannot fit wider
verification. The recipe defaults are concurrency 32, 128 target rows, and
adaptive verification:

```sh
.venv/bin/ignition export step5-preview-nvfp4 --gpus 0,1,2,3 \
  --max-concurrency 16 --no-mtp-adaptive-verification \
  --speculative-token-capacity 16 --expert-scale-compression csf
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/step5-tp4-mtp3-c16-fp8kv.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/step5-tp4-mtp3-c16-fp8kv.safetensors \
  --gpus 0,1,2,3
```

`--expert-scale-compression csf` compresses all Step-5 routed-expert block
scales losslessly during loading. Both checkpoint W4A4 experts and converted
W4A16 experts use CSF, retaining their activation modes. Serialized layers share
one pair of expansion buffers, whose contents are zero-initialized on export.
One transient loading pool reuses conversion scratch across layers and retires
after weight loading, retaining live weights for graph export. The separate
graph-capture pool remains alive. Vision, prefill, decode, and draft activations
reuse typed graph buffers. MTP feedback, sampling, metadata, and resume scratch
reuse a separate buffer pool across graph variants, with disjoint buffers within
each graph. Sequential predictors share their norm-concatenation output. Kernel
workspaces use the shared operator arena, with separate slices for overlapping
expert branches. Compiler-created intermediates use one shared CUDA graph pool.
The memory plan estimates 6% lower resident weight storage; actual memory depends
on encoded exceptions and is reported after loading. Larger concurrency requires
separate preparation and memory validation.

Sliding attention keeps a 512-token continuation window. Sparse attention uses
128-token logical pages containing FP8 keys and values and an FP8 retrieval
index for eight-token regions. Continuation rows also preserve partial index
regions and accepted MTP state. Accepted target tokens, hidden states, and embeddings
remain in continuation storage until the following round consumes them in three
packed predictor passes. Candidate KV never enters committed predictor windows.
Region scoring, selection, and attention use
b12x kernels. Attention output gating is fused into the direct output or split
merge store, preserving BF16 rounding of attention and sigmoid before their
product. SwiGLU clamps the gate after SiLU. Helios manages these resources
through the shared cache and speculative execution contracts. The perception encoder
prepares 504-pixel local crops and a 728-pixel overview. Serving defaults follow
the model card: temperature 1, top-p 0.95, no top-k filter, and neutral penalties.

One-shot TP reductions within the channel's byte capacity fuse the residual
update and zero-centered RMSNorm into the collective. A bounded resident grid
retains row ownership across ranks while processing multiple rows per block.
The collective preserves FP32 residual storage and BF16 normalized outputs.
Attention and dense MLP projections enter the fused
collective directly as BF16; routed MLP updates enter as FP32. Attention and dense
MLP reductions round to BF16 before residual addition; routed MLP reductions retain
FP32. MLP reductions consume the following layer's input-normalization weight.
The final target and predictor MLPs
retain their separate final residual update. DMA prefill and hierarchical
collectives use separate reduction and normalization kernels.

## Kimi K3

Kimi K3 uses the local `/data/models/Kimi-K3-MXFP4-CSF` checkpoint. The
`kimi-k3-mxfp4-csf` alias prepares text generation, reasoning, XTML tool calls,
and images on sixteen GPUs. It preserves MXFP4 experts
with compressed scales, BF16 projections, and FP32 KDA recurrent state.
Its 93-layer decoder combines KDA, unrotated latent attention, attention
residuals, and latent SiTU experts. Red Hat DSpark uses
`RedHatAI/Kimi-K3-speculator.dspark` revision
`38a88101e0d46bb22134b9da340f381b954d40d4`, downloaded to the Hugging Face hub
cache (or `[paths].hub_cache`), and defaults to seven draft tokens per round.
A target checkpoint may instead carry that draft in its `dspark/` directory;
`kimi-k3-dspark` selects this layout at `/data/kimi-k3-dspark`.
The `kimi-k3` alias selects `moonshotai/Kimi-K3` at revision
`2496450e92e425c886db095102a52a6682ca3970` from the Hugging Face hub; its
native MXFP4 block scales are compressed while loading.

For Kimi K3, `--online-mxfp8` converts KDA input, forget-gate, and output
projections; MLA latent/gate, query, and output projections; shared
expert gate/up and down projections; and both tensor-parallel layouts of the
MoE latent down projection and its latent up projection. Activations remain
BF16. MLA's batched key/value projections, routers, the first dense MLP,
embeddings, vocabulary head, and vision encoder retain checkpoint
precision. DSpark converts its context projection, attention outputs, and MLPs.
Shared and routed experts keep disjoint
kernel scratch when their execution overlaps.

This example limits concurrency to four and enables online MXFP8 conversion;
image concurrency follows the four-request limit:

```sh
.venv/bin/ignition export kimi-k3-mxfp4-csf --gpus 0-15 \
  --max-concurrency 4 --online-mxfp8
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/kimi-k3-mxfp4-csf-tp16-c4-images-redhat-dspark-7-mxfp8.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/kimi-k3-mxfp4-csf-tp16-c4-images-redhat-dspark-7-mxfp8.safetensors \
  --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

The draft consumes AttnRes mixtures entering target layers 24, 48, 72, 88,
and 92, before input normalization. Its five causal Qwen3 layers use
2,048-token BF16 key/value windows. An anchor followed by mask tokens produces
seven proposals; each preceding proposal conditions the Markov bias.
Ignition samples proposals and uses adaptive target verification widths,
without the draft's confidence head. The
[Red Hat model card](https://huggingface.co/RedHatAI/Kimi-K3-speculator.dspark)
reports eight-token probabilistic proposals with block rejection sampling,
which differs from this execution configuration. Only accepted target features
update draft windows; KDA verification commits the accepted recurrent prefix.
Loading with `--mtp-draft-tokens 0` selects ordinary execution; exporting with
`--no-mtp` excludes draft weights and state.

Target FP8 MLA latent records occupy 128-token pages.
With context parallelism across sixteen ranks, concurrency four, and a
4096-token prefill chunk, preparation backs ten logical KV pages. Kernel
tuning backs five continuation rows: one null row and four live rows.
Complete-forward warmup and capture also back four snapshot destinations.
Retaining CUDA graph handles for export does not expand this working set.
Native core loading sizes serving caches from available device memory;
in-process diagnostic serving limits admission to physically backed storage.
Continuation rows preserve KDA
convolution and recurrent state, DSpark key/value windows, partial latent pages, and the normalized
last hidden state. The MoonViT encoder publishes hidden-column-sharded features
for causal text prefill, with storage for 65,536 patches per active feature
window. Conversations can consume multiple windows through chunked prefill.
XTML encoding distinguishes protocol tokens from literal marker text.
Serving defaults follow the model card's agentic sampling recommendation:
temperature 1, top-p 1, no top-k filter, and neutral penalties. Reasoning is
always enabled; requests to disable thinking are ignored without an error.
Effort defaults to `max`; requests can select `low`, `high`, or `max` and
override sampling defaults. Preserve assistant reasoning in conversation history.

## Kimi K3.1 Pro

The `kimi-k3.1-pro` alias selects
[`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
revision `d9e99b0792a5e93b78ea9bea62a68167e36ddd9e` on sixteen GPUs on one host, or with
[one rank per host](#one-rank-per-host).
The recipe supports token-interleaved context parallelism across those sixteen ranks.
Its 93-layer decoder combines 69 KDA layers with 24 sparse latent-attention
layers, attention residuals, latent SiTU experts, and the MoonViT image encoder.
The checkpoint's native MXFP4 expert weights use losslessly compressed block
scales during preparation. The sparse indexer retains its BF16 checkpoint
projections and LayerNorm weights, including with `--online-mxfp8`.
`--online-mxfp8` converts only the fused target KDA inputs (`q_proj`, `k_proj`,
`v_proj`, `f_a_proj`, `g_proj`, and `b_proj`) by default. Other target projections and
DSpark and DFlash2 draft weights retain checkpoint precision. With DFlash2,
`--online-mxfp8-scope all` converts every eligible target and draft projection, including
attention output/latent projections, shared experts, and MoE latent projections. Omit the
flag to retain checkpoint precision for every projection.
Index queries and keys use neither RoPE nor Hadamard rotation. Head-gate
projection and normalization round in BF16. Query scales round upward to powers
of two; key scales use `max(absmax, 1e-4) / 448` in FP32.
MLA query/KV normalization and indexer LayerNorm use the checkpoint's
`rms_norm_eps` value of `1e-5`.

With compiled forwards, speculation enabled, and `--autotune-effort default` or
`audit`, preparation measures
two complete sparse-candidate exchanges for single-request decode and
verification. One gathers every rank's candidates on every rank; the other
sends each query's candidates to one owner, selects there, and broadcasts only
the selected IDs. Both preserve FP32 score words, cutoff ties and ID order.
The measurement includes packing, transport, selection and replication, and
binds one implementation per row capacity before model capture. The choice is
recorded under `candidate_compositions` in preparation measurements. Prefill
graphs below 4096 rows, multiple-request graphs, and
disabled autotuning retain the replicated exchange. Prefill graphs of 4096 rows
or more use neither exchange; they distribute index queries as described below.
No serving flag or runtime graph change is required.

With the default `--prefill-chunk-size 4096`, the 4096-token prefill graph
stages owner-encoded latent and index history locally, distributes index-query
rows across context ranks, and gathers final selected IDs once per layer.
Stored FP8 records and FP32 index scales are copied byte-for-byte, including
records written by the current chunk. Projection shapes, normalization and
weight formats are unchanged. Smaller captured prefill capacities read from the owning GPUs and also require
peer KV mappings at startup.

During preparation, eligible single-request sparse prefill slices also benchmark
publishing FP32 scores and int32 token IDs into one array per context rank.
Each owner reads complete rows, folds candidates in rank order, and returns
the selected IDs through the existing gather channel. A 128-query slice uses
2 MiB of peer-visible candidate storage per rank. The prepared graph uses the
measured winner between that exchange and gathering all candidates on every rank.

At a 1,048,576-token context limit, latent history contains 576 MiB per rank
and index history contains 132 MiB. These histories are invocation-local tensors.
Index scoring and selected-ID exchange finish before latent history is produced,
so Inductor can reuse their storage when their declared dependencies allow it.
Peer-visible staging and transport buffers remain persistent. The graph-pool
size depends on the compiled schedule and the complete captured graph catalog.
With `--prefill-chunk-size 2048`, a single-request prefill processes 128
queries at a time. Its existing 144 MiB selected-record workspace holds up to
262,144 logical tokens. The first slice copies the visible history into this
workspace when it fits. All slices then address those records by the indexer's
selected token IDs. Longer histories fill the same workspace from the selected
physical slots of each slice. The compiled history-copy regression in
`tests/recipes/test_kimi_prefill_histories.py` checks byte preservation across
page remapping, partial prefixes, empty rows, and repeated graph replay.

Target, draft, and vision forwards allocate activations, verification records,
and operator workspaces inside compilation. Inductor plans their lifetimes, and
serialized graph variants share one CUDA graph pool. Preparation releases
declaration examples and tuning workspace before compilation. Weights, request
state, recurrent and attention caches, completion frames, and image features
retain explicit storage across graph boundaries.

MoonViT attention rotates Q and K in the packed QKV projection and passes its
strided Q/K/V views directly to attention. Tuning fixtures preserve those views
in one private backing allocation, with a shared host seed for restoration.

Kimi K3.1 Pro uses the
[`Inferact/Kimi-K3.1-Pro-DSpark-preview`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark-preview)
draft at revision `6a2ef20a05efe88aabbf9ecaa12d020c3b0edf94`, downloaded into the
Hugging Face cache. A target checkpoint may carry the same draft format in its
`dspark/` directory. Kimi K3's Red Hat draft is incompatible. Export with
`--no-mtp` to omit draft weights and state. Images are enabled unless
`--language-model-only` is selected. The export command uses online MXFP8
projection conversion to leave more memory for preparation and serving caches.

```sh
ulimit -Sn 65536
.venv/bin/ignition export kimi-k3.1-pro --gpus 0-15 \
  --max-concurrency 8 --speculative-token-capacity 64 \
  --online-mxfp8 --autotune-effort default --compile-workers 16
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/kimi-k3.1-pro-tp16-c8-images-dspark.safetensors

./flare-cli/target/release/flare run \
  /data/flare-runtime/kimi-k3.1-pro-tp16-c8-images-dspark.safetensors \
  --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
```

Forward compilation is enabled. The 64-token speculative capacity accommodates
eight requests at verification width eight, including each pending token.
The separate packed speculative graph budget defaults to 64.

To use the five-layer grouped-query [Inferact DSpark draft](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark/tree/e4e6e6261e9f8b6d5f249f9627eb6b109d762d5f),
select `--speculative-method dspark`. The default uses the full-context preview draft described above.
Ignition loads the pinned grouped-query checkpoint from the Hub or an embedded `dspark/` directory.
Each grouped-query layer retains its 2,048-token sliding window in continuation state. The draft
uses the target embedding and vocabulary head when its checkpoint omits them.

```sh
ulimit -Sn 65536
.venv/bin/ignition export kimi-k3.1-pro --gpus 0-15 --max-concurrency 1 --image-concurrency 1 \
  --prefill-chunk-size 2048 --speculative-method dspark --mtp-draft-tokens 7 \
  --speculative-token-capacity 32 --speculative-graph-budget 16 --online-mxfp8 --online-mxfp8-scope all \
  --draft-head-quantization nvfp4 --markov-head-quantization fp8 --autotune-effort default
```

Both heads default to checkpoint BF16. The example keeps the target vocabulary projection in BF16
and prepares a separate NVFP4 draft head. Select `--draft-head-quantization mxfp8` for an MXFP8
draft head. The FP8 Markov option stores the complete row-scaled transition matrix on each rank
so the single-request sampler can compute consecutive proposals without a vocabulary exchange at
each position. With `--online-mxfp8-scope all` the grouped-query draft also converts its QKV and
accepted-context K/V projections.

Each sparse-attention layer stores 128 E4M3 latent records and 128 index records
per local page. Each index record contains 128 E4M3 values and one FP32 scale;
two 64-record index subpages share the latent page's logical allocation.
With sixteen-way context parallelism, a logical page covers 2,048 global tokens
and uses 2,174,976 bytes per rank across all attention layers. A continuation row
uses 30,275,328 bytes per rank, preserving KDA state, partial latent and index
pages, and the final normalized hidden vector. The declaration's weight estimate
uses Kimi K3's matching target layouts plus replicated indexer weights. Graph
memory remains a preparation planning allowance until graphs are captured.

Inferact's five-layer draft uses causal full-context MLA, even though the target
uses sparse attention. It consumes the residual block sums after zero-based
target layers 75, 79, 83, 87, and 91. These differ from the learned AttnRes
mixtures used by Kimi K3's draft. The target supplies the embedding and vocabulary
head. Seven proposal positions contain the pending token followed by masks;
the rank-512 Markov head conditions each sampled proposal on the preceding token.
The confidence head is not executed; serving chooses among the prepared target
verification widths using observed costs and acceptance.

Draft RoPE uses interleaved YaRN with factor 32, theta 1,000,000, and the original
32,768-position range. The checkpoint's explicit `attn_factor` cancels its YaRN
cosine/sine magnitude gain. The rotary gain is therefore one. Implementations
that omit `attn_factor` do not have the same rotary arithmetic.

Each draft layer stores accepted target context as 1,152-byte BF16 latent records,
interleaved across the sixteen context ranks. Proposal records use separate
scratch pages and causal attention; they never require speculative suffix pages
in the persistent draft cache. Only accepted target features populate that cache.
With seven drafts, logical pages use 2,912,256 bytes per rank and continuation
rows use 33,238,272 bytes, including KDA verification history and partial draft
pages. Prefix snapshots preserve the complete draft history. Loading a draft
core with `--mtp-draft-tokens 0` selects its ordinary generation graphs.

### One rank per host

Kimi K3.1 Pro also prepares with one rank per host over RoCEnante, on four, eight or sixteen hosts:
`ignition export --ranks N --rendezvous ADDR:PORT` on rank zero and `ignition join` on each peer, as the
[multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md)
describes. Kimi K3 does not: its dense latent-attention prefill reads peer caches through CUDA IPC.

Across hosts one RoCEnante runtime carries every exchange in rank-serial order on a switched fabric,
and context parallelism spans every rank:

- Hidden-state and expert reductions and the embedding, latent, vocabulary, draft-context and Markov
  gathers use the components of the one-host recipe, bound to that runtime. Reductions sum BF16 partial
  sums.
- A reduction of decode rows runs two-shot from the size `TWO_SHOT_BYTES` names for the rank count
  (`hyperflare_recipes/recipes/kimi31/dcp.py`): 32 KiB on sixteen ranks and 48 KiB on eight, in place
  of RoCEnante's 1 MiB. One-shot, every rank sends its rows to every peer, which sixteen ranks pay
  fifteen times: thirty-two rows of hidden states take 1.6 ms one-shot and 0.14 ms two-shot.
- Prefill rows exchange in parts sized for the transport (`hyperflare_recipes/components/collectives.py`).
  A reduction that would run as one pipelined two-shot reduce-scatters each part into row shards and
  gathers the shards back, and a column gather runs in chunks; a part's rows over all ranks fit half
  of the runtime's one-shot capacity, about a megabyte. The parts return the bits of the single
  exchange, and each chunked exchange is one operation of the compiled forward that launches one
  prepared plan for every part.
- Routed-expert layers gather each rank's latent-down and router shards as one packed row for every
  row count and select experts with the prepared general router. The fused PCIe route exchange of
  decode rows is not used.
- Sparse-attention decode and verification gather E4M3 query heads as BF16 byte pairs and combine
  partial outputs by weighted sums (`hyperflare_recipes/components/head_exchange.py`): the ranks gather
  their FP32 LSEs, each weights its partials by its share of every head's mass, and a reduce-scatter
  of the FP32 weighted partials over the heads leaves each rank its own head shard, rounded to BF16
  once. Rows reduce in parts of at most half of the runtime's one-shot capacity. The result
  equals the merge of all-gathered head packs, which carry fifteen times the bytes at sixteen ranks
  and remain for rows whose weighted partials exceed the reduce-scatter's capacity. The draft's
  attention combines the same way. Candidate selection uses the replicated fold.
- Every prefill graph gathers the request's visible index keys and latent records from every rank
  (`hyperflare_recipes/components/remote_history.py`). Each rank packs its local history, and a
  chunked column gather returns every rank's records in position order. A gate per chunk skips, on
  every rank alike, the chunks past the visible history, so a prefill graph exchanges the history its
  request can see and a larger `--context` adds only closed gates to each sparse-attention layer.
  Each rank scores its share of the chunk's queries over the gathered index history, the ranks
  gather the selected positions, and attention addresses the gathered records in place.
- Collectives do not overlap local work on the auxiliary stream. Pipelined prefill halves,
  `--row-shard-prefill`, `--enable-offload`, a `--dcp-size` below the rank count, `--roce-ring` and
  `--roce-chain` are rejected or unavailable.

Fabric on DGX Sparks. A Spark reaches its switch port through two ConnectX-7 functions behind
separate PCIe links. The transport gives every pair of ranks one rail when any rank offers one
device, and routes it over the narrowest subnet the pair shares. Sixteen Sparks are qualified with the
first function of every host in one subnet and the second functions of two groups of hosts in one
subnet for each group, one host offering only its first function: pairs inside a group then use the
second functions and pairs across groups the first, so each host's peers spread over both of its
PCIe links. For the gathers of a 4096-row prefill chunk that layout takes 7, 4 and 6 ms where one
function everywhere takes 25 to 59, 11 to 18 and 14 to 17 ms, and where both functions in common
subnets, which the transport stripes as two rails, take 29 to 95, 15 to 27 and 21 to 26 ms; the
reductions take 17 ms in all three.

A speculative draft must lie in the checkpoint directory as `dspark/` (or `dflash2/` for DFlash2),
because peers read checkpoints only through rank zero. Pass that directory as `MODEL`: a directory of
links to the snapshot's files beside the draft directory resolves to this recipe and keeps the
snapshot's placement.

Resources on DGX Sparks. A GB10 shares 121.7 GiB between the host and the GPU, and a rank holds 86 GiB of
weights with `--online-mxfp8`. Every part of a prefill exchange is a launch in every captured graph: at
`--max-concurrency 4 --speculative-token-capacity 32 --speculative-graph-budget 16`, 47 graphs hold
391,000 nodes and 285 MB a rank, and a rank keeps about 1.5 GiB of host memory for them from capture on.
During export rank zero also receives every peer's export manifest, 234 MB of JSON that lists every
span of the peer's weights, and the payloads its cache lacks, three peers at a time: it enters that
stage with 12 GiB available and keeps more than 10 GiB through it. Serving sizes its KV pages from the
memory that remains. `flare run --memory-limit=-12G` on every rank leaves each host about 12 GiB and,
with the sliding-window draft (`--speculative-method dspark`), 4,152 KV pages, 8.5 million KV tokens;
the full-context preview draft keeps its own records in every page and leaves 3,100 pages.

Qualification. Exercised on sixteen DGX Sparks (SM121) on two switches joined by an uplink, in the
fabric layout above, with the complete checkpoint and a draft carried in `dspark/`: export with
compiled forwards, default kernel tuning, `--max-concurrency 4 --speculative-token-capacity 32
--speculative-graph-budget 16 --online-mxfp8 --transfer-streams 1` (47 graphs, 38 forwards, 96 to 98
minutes, 56 of them loading weights through rank zero), and manual serving with `flare run` on every
host. Measured through the HTTP API with the recipe's default sampling and low reasoning effort, with
the sliding-window draft (`--speculative-method dspark`): single-request decode of 22 to 34 tokens per
second with 2.2 to 3.8 tokens per speculative round, 37 to 38 tokens per second across two requests
and 40 to 42 across four, cold prefill of 486 to 546 tokens per second at 21,000 to 300,000 prompt
tokens and of 422 over a prompt of 1,016,313 tokens, five of five planted facts retrieved from each of
prompts of 30,095, 117,668, 299,772 and 1,016,313 tokens, 56, 57 and 58 of 60 questions of a GSM8K
subset in three runs, and correct tool calls, JSON output, reasoning separation and three-image input. With the full-context preview draft the same build
decodes 20 to 30 tokens per second with 1.9 to 2.9 tokens per round, 33 across two requests and 37
across four, and prefills the same. The next token's top-20 log-probabilities differed between
decode and prefill by at most 0.13 at 320 to 21,000 prompt tokens, within what two starts of one
core differ by (0.13 to 0.16 for the first token after a cold prefill). A request's prefix-cache
checkpoints each retain 16 to 19 KV pages beside the page per 2,048 tokens it fills, so these prompts
with their checkpoints fill the pages, and the server evicts earlier checkpoints to continue. With one
pipelined exchange for each reduction and gather of a prefill chunk, one-shot reductions of decode
rows, one device a host for half the hosts and the preview draft, the same hosts prefilled 115 to 123
tokens per second and decoded 18 to 24, from 171,000 graph nodes and 3,754 KV pages. Not exercised:
DFlash2 drafts, prompt log-probabilities, and four and eight hosts with the complete checkpoint.
A copy of the checkpoint reduced to its first eight decoder layers runs the same path on four and on
sixteen Sparks in minutes, with either draft, and is how changes to this recipe are rehearsed; on
sixteen it prefills 6,100 to 6,600 tokens per second and decodes 154, 212 across two requests and 358
across four.
`tests/components/test_remote_history_roce_cuda.py` checks the gathered history, query heads,
routed-expert pairs and both head exchanges on two to sixteen hosts,
`tests/components/test_head_exchange_roce_cuda.py` compares the head exchanges at decode sizes, and
`tests/components/test_prefill_exchanges_roce_cuda.py` times each exchange of a prefill chunk as one
operation and in parts, checks that both return the same bits, and times and digests the reduction
of decode rows one-shot and two-shot.

### DFlash2 proposals

Select `--speculative-method dflash2` to use
[`RadixArk/Kimi-K3.1-Dflash2-Preview`](https://huggingface.co/RadixArk/Kimi-K3.1-Dflash2-Preview)
at revision `ea257b38a8ee755b65287bb8ccd0938b519ce26b`. Ignition downloads that
draft when needed, or loads the same format from the target's `dflash2/`
directory. Omitting the method keeps the Inferact DSpark configuration above.
Both methods require sixteen target/context ranks.

This exports a core with four request slots, four image slots, and a
4096-token prefill chunk:

```sh
ulimit -Sn 65536
.venv/bin/ignition export kimi-k3.1-pro \
  --gpus 0-15 --speculative-method dflash2 --mtp-draft-tokens 7 \
  --max-concurrency 4 --image-concurrency 4 --prefill-chunk-size 4096 \
  --speculative-token-capacity 32 --speculative-graph-budget 16 \
  --online-mxfp8 --autotune-effort default --compile-workers 32
```

DFlash2 consumes its checkpoint-declared AttnRes feature taps, applies grouped
block convolutions and a candidate selector, and uses block-causal MLA over
the declared sliding window. Accepted context records occupy a separate FP8
ring; speculative records remain in scratch. Rollback and prefix snapshots
therefore preserve the accepted window without committing rejected proposals.
These state and feature contracts differ from Inferact DSpark's residual-block
taps and full-context BF16 cache; the two draft formats are not interchangeable.
With seven drafts, each continuation row uses 35,450,112 bytes, including five
1024-token latent rings. Target cache pages retain their 2,174,976-byte size.

The body and shared target vocabulary head remain BF16 with the default
KDA-input-only online conversion. `--draft-body-quantization mxfp8` converts
eligible DFlash2 body context, attention latent/query/output, and MLP projections
independently of target conversion; it does not require `--online-mxfp8`.
`--online-mxfp8-scope all` also converts these body projections together with the
broader target conversion described above. Normalization, convolution,
candidate-selector, and absorbed key/value weights retain their precision.
An explicit `--draft-head-quantization mxfp8` or `nvfp4` prepares a separate
proposal-head copy; it does not convert the target head. Preparation rejects
body or head conversion for the Inferact DSpark draft. Quantized draft weight
storage and the effect on acceptance must be evaluated for the workload. The
example keeps the BF16 body and head.

Qualified by checkpoint-backed numerical tests: MLA attention and
accepted-context projection. To validate TP16 graph replay of the draft body and
vocabulary projection against eager execution, run `tools/kimi31_draft_probe.py`;
it executes the selector hidden projection without checking its values or
forming selector shortlists. Not qualified: complete speculative rounds,
acceptance quality, and native core serving.

Serving defaults follow the
[model card](https://huggingface.co/moonshotai/Kimi-K3.1-Pro#3-evaluation-results):
temperature 1, top-p 0.95, no top-k filter, and neutral penalties. Reasoning effort
defaults to `max`, with `low`, `high`, and `max` request values. Preserve assistant
reasoning in conversation history.

## MiniMax M3.1 Flash

The `minimax-m3-1-flash` alias selects
[`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)
at revision `9e7ebacac350497ad4a1272a2e817639bf11561c`. Preparation uses four
SM120/SM121 GPUs, MXFP8 projections, NVFP4 routed experts, and FP8 target,
indexer, and DSpark caches. Sampling defaults are temperature 1.0 and top-p
0.95, following the model card.

DSpark defaults to 32 concurrent requests, five draft tokens,
a 128-row physical target capacity, a 64-graph packed budget, and GPU causal
prefix allocation. Each packed graph generates proposals, allocates prefixes,
verifies the admitted tokens, and commits accepted state. Width-one graphs
preserve draft context. `--speculative-token-capacity` and
`--speculative-graph-budget` control the same shared catalog geometry described
under DeepSeek V4.1.

Ignition applies `hyperflare_recipes/recipes/minimax_m3/assets/chat_template.patch.json`
to the downloaded checkpoint template. The annotated result preserves the pinned upstream template byte for byte after removing message
marks. It retains the upstream adaptive-thinking behavior and XML tool syntax.
Vision preparation includes temporal patch duplication and spatial patch
merging; `--language-model-only` omits the vision encoder. Optional
`--expert-scale-compression csf` losslessly compresses expert scales and shares
their expansion scratch across routed layers. Planning retains the native
weight budget for this encoding; loading reports its actual allocation.

```sh
.venv/bin/ignition export minimax-m3-1-flash --gpus 0-3
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/minimax-m3.1-flash-tp4.safetensors
flare-cli/target/release/flare run /data/flare-runtime/minimax-m3.1-flash-tp4.safetensors --gpus 0,1,2,3
```

## Inkling 2 Small NVFP4

The `inkling-2-small-nvfp4` alias selects the local checkpoint
`/data/models/Inkling-2-Small-NVFP4`. Preparation requires four SM120 GPUs on
one host, or four SM121 GPUs with one rank per host, and the bundled DSpark
weights in `mtp.safetensors`. Target experts retain the
checkpoint's static NVFP4 scales, with A4 activations for prefill and A16
activations for decoding and speculative verification. DSpark uses MXFP8
feed-forward projections and BF16 attention and recurrent state. Target and
draft attention use b12x. The pinned FlashInfer dependency provides relative
bias, private paged-attention tails, and explicit expert activation selection.

The recipe declares a 1048576-token context, a default of eight concurrent
requests (maximum 32), 4096-token prefill chunks, and seven draft tokens per
round. Adaptive packed verification defaults to a 128-token capacity (at most
64 packed target rows at the default eight-request concurrency) and a 64-graph
budget, plus width-one graphs that preserve DSpark context. The vision encoder
accepts padded 20-pixel
patches, merges each 2-by-2 group, and supports four images per request and
four concurrent image requests. Native TMLv0 encoding and parsing provide
reasoning, tool calls, and structured responses. Sampling defaults are
temperature 1.0 and top-p 1.0; the prompt encoder defaults to reasoning effort
0.9 when the request does not specify one.

Export with default tuning and Torch compilation:

```sh
ulimit -Sn 65536
.venv/bin/ignition export /data/models/Inkling-2-Small-NVFP4 \
  --gpus 0,1,2,3 --max-concurrency 8 --image-concurrency 4 \
  --prefill-chunk-size 4096 --mtp-draft-tokens 7 \
  --speculative-token-capacity 64 --speculative-graph-budget 64 \
  --autotune-effort default
```

Pass the printed `Exported cache entry` path to `flare run`:

```sh
flare-cli/target/release/flare run CACHE_ENTRY --gpus 0,1,2,3 \
  --mtp-draft-tokens 7
```

On four RTX PRO 6000 Blackwell Max-Q GPUs, this configuration compiled and
captured all 130 graphs and passed native text, eight-request concurrency,
streaming, prefix reuse and branching, tool, structured-response, and multi-image
tests at the default reasoning effort. The captured graph pool uses 1580 MiB
per GPU. Native loading used 85.72 GiB per GPU and allocated 1761280 aggregate
KV-token slots. Admission is bounded by that shared pool as well as the declared
per-request context limit. A raw completion
with 1048575 repeated input tokens and one generated token passed the context
capacity check; an over-limit prompt was rejected. Run the default-effort
serving checks with:

```sh
FLARE_RUN_CUDA_TESTS=1 FLARE_INKLING2_TEST_URL=http://127.0.0.1:8000 \
  .venv/bin/python -m pytest tests/server/test_inkling2.py -k default-effort -q
```

Each rank holds a quarter of the 344 GB checkpoint, so four-host DGX Spark
serving runs one rank on each of four GB10 (SM121) hosts, reducing through
RoCEnante over their ConnectX-7 ports. Ranks on one host reduce FP32 partial
sums; ranks on separate hosts round each partial sum to BF16 before the
reduction, because RoCEnante reduces BF16. One runtime carries the hidden
reductions, the vocabulary gathers of FP32 logits as BF16 column pairs, the
sampling and log-probability gathers, and the sampling broadcasts. Multi-host
export requires the checkpoint directory on rank zero only; peers read their
tensor ranges from it.

The 32-request, 8192-token configuration was qualified on four DGX Sparks
(the recipe defaults `--speculative-token-capacity` to 128, matching this
export). On rank zero, whose preparation address is `10.200.0.13`, with
`[memory] reserve = "4G"`:

```sh
ulimit -Sn 65536
.venv/bin/ignition export /data/models/Inkling-2-Small-NVFP4 \
  --ranks 4 --rendezvous 10.200.0.13:29630 --gpus 0 \
  --max-concurrency 32 --image-concurrency 4 \
  --prefill-chunk-size 8192 --mtp-draft-tokens 7 \
  --speculative-token-capacity 128 --speculative-graph-budget 64 \
  --autotune-effort default
```

On each peer, with its rank from 1 through 3:

```sh
.venv/bin/ignition join 10.200.0.13:29630 --rank 1 --ranks 4
```

Serve with `flare run CACHE_ENTRY --rank 0 --rendezvous 10.200.0.13:29800
--gpus 0 --mtp-draft-tokens 7 --memory-limit=-0G` on rank
zero and `flare run --rank R --rendezvous 10.200.0.13:29800 --gpus 0` with the
same serving options on each peer. `--memory-limit=-0G` replaces the exported
4 GiB reserve, so the cache takes everything outside the integrated-memory
allowances, which leave about 8 GiB available on each host. Follow the
[multi-host guide](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for preparation authentication, rank
placement, and publisher acceptance. Hosts that share a switch need neither
`--roce-ring` nor `--roce-chain`.

Disk: rank zero holds the complete core, 351 GB for this configuration. Each
peer needs about 87 GB for the payloads it prepares and another 87 GB for the
rank core it receives when serving; the prepared payloads can be removed after
export. Drop the page cache on every host before export and before serving so
cached checkpoint and peer rank-core files do not exhaust unified memory.

On four DGX Sparks (GB10, SM121, 121 GiB each) joined by a switch, with one
pair also cabled directly, this configuration compiled and captured all 152
graphs in 1 h 26 min. The lowest available memory during export was 11.5 GiB on
rank zero and 12.5 to 13.1 GiB on the peers; the captured graph pool uses
2840 MiB per rank. Native loading used 90.1 to 90.2 GiB per rank and, with
`--memory-limit=-0G`, allocated a 16.5 GiB cache: 3,252,224 KV-token slots and
106 shared snapshot slots, limited by memory, leaving 7.8 to 8.3 GiB available
per host after loading and at least 7.6 GiB during 32 concurrent requests. With
the exported 4 GiB reserve the cache is 12.4 GiB, 2,392,064 KV-token slots and
78 snapshot slots, with 12.0 to 12.5 GiB available. The service passed the
seven default-effort tests of `tests/server/test_inkling2.py`, 32 concurrent
requests, streaming, and an 18,832-token prompt with a 2048-token output limit,
with no change in the RoCE loss counters. A core without drafting and vision,
prepared for one request with 512-token chunks, loaded 82.9 GiB per rank and
passed text, streaming, and a 7,150-token prompt. Not run: single-host SM120
preparation after the multi-host changes or at 32 concurrent requests,
effort-zero tests on Sparks, `--roce-ring`, `--roce-chain`, and a numerical
comparison of BF16 cross-host reductions against single-host FP32 output.

## Inkling 2 Mini

The `inkling-2-mini` alias selects
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/ed40e7da625f594fc9c4990f5f66be24873c22d7)
at revision `ed40e7da625f594fc9c4990f5f66be24873c22d7`.
The `tml-d24-varloop-research` alias selects
[`thinkingmachines/TML-d24-varloop-research`](https://huggingface.co/thinkingmachines/TML-d24-varloop-research/tree/657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2)
at revision `657b53ba5da7baefe9ff15dca5cd25f5bd3dbaa2`, which shares the same
looped geometry, quantization map, vision tower, and DSpark drafter while
recording `loop_config.is_varloop: true` and serving as `TML-d24-varloop-research`.
Both public checkpoints declare `Inkling2LoopForConditionalGeneration` and
`model_type: inkling2_loop`.
Mini reads its per-layer NVFP4/MXFP8 formats from `hf_quant_config.json`.
The recipe targets one SM120 or SM121 GPU (`inkling-2-mini` is qualified on
GB10 SM121 and RTX PRO 6000 Blackwell Max-Q Workstation Edition SM120;
`tml-d24-varloop-research` is qualified on RTX PRO 6000 Blackwell Max-Q
Workstation Edition SM120 only, and is untested on GB10) and prepares text,
vision, and the bundled DSpark drafter.
`--language-model-only` omits vision; `--no-mtp` omits drafting.

Mini stores 24 target layers. Layers 6 through 17 execute three times, for 48
layer visits. Each visit owns separate KV and short-convolution histories in
the continuation contract. Every repeated core pass starts from the prelude's
residual state and blends messages from the previous pass through fused
cross-pass routing and low-rank message-gate kernels. Sliding-window KV ring
staging/retention and attention-residual mixture-normalization also execute as
fused Triton kernels. Prefix restore preserves all three passes' histories.
The Rust runtime uses the existing continuation and paged-KV storage contracts.

The vision encoder retains its BF16 weights and projects merged patches to
Mini's 2304-channel text width. DSpark retains the three-layer BF16 sidecar by
default, mixes target taps at unfolded visits 5, 23, 41, and the final
normalized output, and proposes up to seven tokens. Optional
`--draft-head-quantization` (`nvfp4` or `mxfp8`) and
`--markov-head-quantization` (`nvfp4`) quantize the DSpark proposal heads
during preparation while leaving target weights unchanged. Draft KV and
recurrent context are part of the shared continuation contract. Mixed exports
include both speculative and plain graphs, selected at load with
`--mtp-draft-tokens 7` or `--mtp-draft-tokens 0`.

Expert layers 0 through 19 retain NVFP4 weights and four-or-six activation
quantization with complete per-token maxima. Layers 20 through 23 retain
MXFP8 weights and nearest E4M3 activations with upward-rounded UE8M0 block
scales. Both formats apply route weights before intermediate BF16 rounding
and quantization. Attention, dense projections, and routing use prepared
FlashInfer/b12x operations; the expert arithmetic is prepared Triton code.
All kernels are captured before export and replay without Python in Helios.

Export the pinned release and serve it on a Spark:

```sh
.venv/bin/ignition export inkling-2-mini --gpus 0 \
  --max-concurrency 8 --prefill-chunk-size 8192 --autotune-effort default \
  --compile-workers 6
flare-cli/target/release/flare run CACHE_ENTRY --gpus 0 \
  --prefix-cache-memory 2G --embedding-table-storage ram \
  --mtp-draft-tokens 7
```

`CACHE_ENTRY` is the path printed by export. The recipe declares a
1,048,576-token logical context; available shared cache memory also bounds
admission. Mini's sampling defaults are temperature 1, top-p 1, no top-k
filter, and neutral penalties. TMLv0 prompt encoding defaults to reasoning
effort 0.9.

On one GB10 SM121 GPU, an exported `inkling-2-mini` native core at Mini's
declared defaults (concurrency 8, 8192-token prefill chunks, 64 speculative
target rows) passes all six service tests in `tests/server/test_inkling2_mini.py`
with drafting disabled and with seven fixed drafts (`tml-d24-varloop-research`
is untested on GB10). On one RTX PRO 6000 Blackwell Max-Q Workstation Edition
SM120 GPU with pinned FlashInfer `994df9c4`, both `inkling-2-mini` and
`tml-d24-varloop-research` pass the checkpoint CUDA unit suites
(`test_inkling2_kernels_cuda.py`, `test_inkling2_mini.py`, and
`test_inkling2_dspark_cuda.py`), and exported native cores at Mini's declared
defaults pass the six-test plain-decode and fixed-draft suites and the
five-test adaptive-draft suite with positive draft acceptance (service runs
measured against `NVIDIA/hyperflare-inference` revision `b9cac839`).
The tests cover text, streamed reasoning, tools, request isolation, prefix restore
and branching above 8192 tokens, four ordered images across a prefill boundary,
image-prefix reuse, and four concurrent image requests. Fixed-depth drafting
accepts proposed tokens; plain decoding reports zero draft rounds. Adaptive
selection passes the five text, tool, image, and cache tests and accepts drafts
over the suite. Its per-request draft-count assertion is omitted because the
scheduler can choose plain decoding for an individual request.
The lookup test scales its output allowance with prefill capacity so reasoning
can inspect the record list before natural EOS. The image-prefix test first
captures a long system-message anchor to calibrate prefill and snapshot costs,
then requires retention of the image prompt's endpoint. Sequential and concurrent
image requests both allow 2048 output tokens and require natural EOS.

Snapshot and branch-restore tests preserve every visit's state bytes exactly at
consumed endpoints 127, 128, 129, 1025, 4122, 8191, 8192, and 8193, with stable CUDA
allocator counters. DSpark checks cover compiled checkpoint save/restore,
accepted-context updates, recurrent proposal distributions, and combined target
and draft snapshot transfers. The scheduler's timing probes can change decode
capacity within a request, so seeded complete generations can differ across
requests. Against independent vLLM at revision `c25af149`, compiled native Flare
selects the same highest-probability token for 15 short prefixes and 14 prefixes
between 8259 and 8515 tokens, with maximum top-token log-probability differences
of 0.0615 and 0.303, respectively (the long prefixes include reasoning
transitions). On GB10 via `qualify/inkling2_mini_logits.py`, compiled native
Flare with the fused Triton ring, residual, and loop kernels agrees with
compiled native Flare at `c25af149` on 15/15 short prefixes (16 to 512 tokens;
maximum top-token log-probability difference 0.239, mean 0.0959) and 14/14 long
prefixes crossing the 8192-token prefill chunk boundary (8259 to 8506 tokens;
maximum 0.130, mean 0.0431).

NVFP4 and MXFP8 expert checks cover 1, 4, 8, 32, 128, 4096, and 8192 tokens.
At revision `c25af149`, the six-shape synthetic benchmark through 8192 rows
differs from independent vLLM expert fixtures by at most 3.93e-7 relative L2;
`PreparedSiTUExperts` with per-shape tile selection produces 0.0 relative L2
difference against `c25af149` on both NVFP4 and MXFP8 checkpoint experts across
1 to 8192 tokens. Changed-input CUDA graph replay and compiled-forward
save/restore pass for both formats.

On GB10, Mini vision passes native replay for uncompiled, traced, and AOT
forwards at patch capacities 64 and 256, including padded inputs, publication
of image features, and invalid-upload rejection. At revision `c25af149`,
independent vLLM features for five image sizes from 1×1 to 640×320 differ by at
most 0.0326 relative L2; on the same images, vLLM differs from canonical
Transformers eager attention by at most 0.0352, and Flare differs by at most
0.0312. Tests retain the vision suite's canonical-backend spread bounds and
exact replay checks.

Run checkpoint and service qualification separately:

```sh
FLARE_RUN_CUDA_TESTS=1 \
FLARE_INKLING2_MINI_SNAPSHOT=/data/models/Inkling-2-Mini \
FLARE_INKLING2_MINI_REFERENCE=/tmp/mini-experts-reference.safetensors \
  .venv/bin/python -m pytest tests/recipes/test_inkling2_mini.py \
    tests/recipes/test_inkling2_kernels_cuda.py -q
FLARE_INKLING2_MINI_TEST_URL=http://127.0.0.1:8000 \
FLARE_INKLING2_MINI_TEST_DRAFTS=7 \
  .venv/bin/python -m pytest tests/server/test_inkling2_mini.py -q
```

Generate the expert reference file in the vLLM environment containing the
Inkling 2 implementation:

```sh
python qualify/inkling2_mini_reference.py --checkpoint /data/models/Inkling-2-Mini \
  --output /tmp/mini-experts-reference.safetensors
```

The service test requires
an exported core running through `flare run` with prefix-cache retention enabled.
For the draft-acceptance check, serve with `--mtp-draft-tokens 7
--no-mtp-adaptive-verification`, or set the test variable to `0` and serve
with `--mtp-draft-tokens 0`. Omit the draft-count test variable when checking
adaptive selection.
`qualify/inkling2_mini_logits.py` collects next-token probabilities for the same
JSON list of token-ID prefixes on either server, independently of chat rendering.
Generate independent vision features with `qualify/inkling2_mini_vision_reference.py`
in the vLLM environment. Set `FLARE_INKLING2_MINI_VISION_REFERENCE` to its
output and run `tests/recipes/test_inkling2_vision.py`. Native replay tests
require the Heliopause `qualification` Cargo feature. The draft and cache
checks are in `tests/components/test_inkling2_dspark_cuda.py` and
`tests/recipes/test_inkling2_mini.py` with the Mini snapshot variable above.

For expert-kernel iteration, run the component benchmark without preparing a
model catalog or exporting a core:

```sh
.venv/bin/python scripts/benchmark_inkling2_mini_experts.py \
  --snapshot /data/models/Inkling-2-Mini --layers 0 20 \
  --rows 1 4 8 32 128 8192 --seeds 0 1 2 --output /tmp/mini-experts.jsonl
```

The benchmark loads one layer at a time, uses seeded Gaussian BF16 activations,
and selects routes through checkpoint router weights outside timing. CUDA event
samples cover route packing, activation quantization, the two expert projections,
route-weighted SiTU, and the expert sum. Each sample starts with a cold L2 cache.
Repeated replay must preserve outputs and CUDA allocator counters. Add
`--reference PATH` to compare each selected layer and shape with fixtures from
`qualify/inkling2_mini_reference.py`; its `--rows` must include every benchmark
shape. Add `--compile` to compile only the expert operation with Inductor.
The default captures direct Triton launches and PyTorch reductions. Neither mode
measures attention, drafting, complete decoder rounds, or service throughput.
`--autotune-effort` selects b12x tuning during model preparation; Mini's custom
expert Triton configurations require separate measurement and numerical checks.

## Muse Spark Open

The `muse-spark-open-nvfp4` alias selects
[`meta-models/Muse-Spark-Open-816B-A42B-NVFP4`](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B-NVFP4)
at revision `4239e4db19376904f2e82c167e78f70abb5455fe`. Text preparation uses
eight SM120 GPUs, checkpoint NVFP4 experts, FP8 E4M3 KV storage, a 262144-token
context, four concurrent requests, and 4096-token prefill chunks. Target and draft
queries and attention outputs use BF16. Image, audio, and video are not prepared.

DFlash2 drafting uses
[`nvidia/Muse-Spark-Open-816B-A42B-DFlash2`](https://huggingface.co/nvidia/Muse-Spark-Open-816B-A42B-DFlash2)
at revision `fbec887a79866e9ecff6c57adfd9fd02aa3cadea`. Preparation downloads
its configuration and weights into the configured Hugging Face hub cache. The
five-layer BF16 draft uses eight-token blocks with seven proposed tokens, target
features from layers 3, 19, 31, 47, and 59, and 2048-token sliding attention.
Target and draft histories use unit-scale FP8 E4M3 storage. The default adaptive
verification catalog uses width-one and width-eight graphs with per-request
prefixes of one through eight tokens and 32 packed target-token rows.
`--mtp-draft-tokens N` selects zero through seven proposals;
`--no-mtp-adaptive-verification` fixes the verification width. `--no-mtp` skips
the draft download, weights, state, and speculative graphs.

At tensor parallelism eight, draft weights occupy 1,596,065,024 bytes per rank,
including replicated convolution and candidate-selection tensors and fused context
projections. Each continuation row occupies 27,525,120 bytes with draft history
or 24,903,680 bytes with `--no-mtp`; each 128-token paged KV block occupies
524,288 bytes. These cache sizes exclude transient graph scratch.

Sampling follows the checkpoint model card: temperature 1.0, top-p 1.0, and
top-k disabled. The checkpoint generation configuration's top-k 64 is not the
recommended inference default. Reasoning effort accepts `low`, `medium`,
`high`, and `xhigh`, with `xhigh` as the template default. Set
`reasoning_effort` or `chat_template_kwargs.reasoning_effort` explicitly to
override it.

Ignition applies `hyperflare_recipes/recipes/muse_spark/assets/chat_template.patch.json`
to the downloaded checkpoint template. The annotated result preserves the canonical checkpoint bytes when message marks are removed.
Native recipient headers route `self` messages to reasoning, `commentary` and
`user` messages to visible content, and tool recipients through ATEM function
calls. `<|eom|>` separates messages within a generated turn; `<|eot|>` and
`<|end_of_text|>` end generation. Tool arguments in request history are normalized
to JSON objects before rendering. Caller content and header attributes retain
the canonical control-sequence escaping.

```sh
.venv/bin/ignition export muse-spark-open-nvfp4 --gpus 0-7 --prompt-logprobs
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/muse-spark-tp8.safetensors
flare-cli/target/release/flare run /data/flare-runtime/muse-spark-tp8.safetensors --gpus 0,1,2,3,4,5,6,7
```

## Gemma 4

The Gemma 4 recipe prepares text generation on one, two, or four GPUs with a
262144-token context, four concurrent requests, and 4096-token prefill chunks.
The recipe declares no image input. Its aliases select these pinned checkpoints:

| Alias | Checkpoint repository |
|---|---|
| `gemma-4-e2b` | `google/gemma-4-E2B-it` |
| `gemma-4-e4b` | `google/gemma-4-E4B-it` |
| `gemma-4-12b` | `google/gemma-4-12B-it` |
| `gemma-4-26b-a4b` | `google/gemma-4-26B-A4B-it` |
| `gemma-4-31b` | `google/gemma-4-31B-it` |
| `gemma-4-e4b-nvfp4` | `unsloth/gemma-4-E4B-it-NVFP4` |
| `gemma-4-12b-nvfp4` | `unsloth/gemma-4-12b-it-NVFP4` |
| `gemma-4-26b-a4b-nvfp4` | `nvidia/Gemma-4-26B-A4B-NVFP4` |
| `gemma-4-31b-nvfp4` | `nvidia/Gemma-4-31B-IT-NVFP4` |

Speculation defaults to five draft tokens with adaptive rectangular
verification; `--mtp-draft-tokens N` selects zero through seven. The draft is
Google's matching `google/gemma-4-*-it-assistant` checkpoint at a revision pinned
in `hyperflare_recipes/recipes/gemma4/config.py`, downloaded into the Hugging Face hub
cache. A target checkpoint may instead carry the draft in its `assistant/`
directory. `--no-mtp` omits the draft. Sampling defaults are temperature 1.0,
top-p 0.95, and top-k 64.

```sh
.venv/bin/ignition export gemma-4-12b --gpus 0
```

## Storage and graph capacities

Gemma 4 and Muse Spark default to four concurrent requests. Gemma 4's speculative
target-token capacity is the larger of padded concurrency and draft count plus
one, giving six rows at its default settings. Muse Spark declares 32 packed
target-token rows for seven DFlash2 drafts at concurrency four. Other recipes
default to 32 concurrent requests, with speculative recipes declaring 128 target-token rows independently
of concurrency.
Explicit flags and configuration override these defaults; a core's capacities
are fixed at export. Memory planning rejects capacities that do not fit the
selected GPUs.

| Recipe | Draft tokens | Verification layout | Speculative graphs at default concurrency | Maximum drafts at batch 32 |
|---|---:|---|---:|---:|
| Qwen3.8 Flash | 5 | Packed | 21 packed + 7 width-one | Up to 5, sharing 128 rows across requests |
| GLM 5.3 | 5 | Rectangular | 27 | 3 |
| Step-5 | 3 | Rectangular | 21 | 3 |
| DeepSeek V4, MiniMax M3.1 | 5 | Packed | 64 packed + 6 width-one | Up to 5, sharing 128 rows across requests |
| DeepSeek V4.1, MiMo V2.6 Pro, Kimi K3, Kimi K3.1 Pro, Nemotron Bolt, Qwen3.8 27B | 7 | Packed | 64 packed + 6 width-one | Up to 7, sharing 128 rows across requests |
| Gemma 4 | 5 | Rectangular | 7 at concurrency 4 | Not prepared at default concurrency |
| Muse Spark | 7 | Packed | 49 packed + 3 width-one at concurrency 4 | Not prepared above concurrency 4 |

The 128-row rectangular catalogs cover full draft depth through batch 16.
Gemma 4's six-row default covers five drafts at batch 1 and one at batch 2,
with width-one execution at batch 4. The counts include
width-one speculative graphs and exclude ordinary decode, prefill, maintenance,
and vision graphs. Capturing full rectangular depth at batch 32 requires 192 rows
for five drafts or 256 rows for seven drafts, set with
`--speculative-token-capacity`. Every packed recipe's round graph count is bounded
independently by `--speculative-graph-budget`.

Every model export prints a VRAM inventory for each rank after final publication,
including exports without `--verbose`. Heliopause measures device usage and core
allocator mappings; Ignition attributes retained ranges to checkpoint tensors,
graph temporaries, I/O and persistent state, communication buffers,
kernel globals, and allocator slack. Owner fields and defining source locations
identify the largest consumers in each category. Aliased ranges count once;
shared storage displays representative tensor owners.

Preparation-only storage is separate from fixed core storage. Cache figures
count physically backed pages, not their virtual serving capacity. Mapped host
storage and imported peer mappings are listed outside local VRAM totals. PyTorch
allocated and reserved bytes overlap the attributed storage. Cubin data sizes are
not resident code sizes: graph executable overhead, kernel code, other driver
allocations, and other processes remain in the unattributed device-usage remainder.
The returned `RuntimeCore.memory_inventory` contains every attributed source
group; console output shows the largest five per category. Source locations name
owning classes or closures, not allocation stack traces.

Ignition commands accept `--config PATH`; the default configuration is
`~/.config/flare/config.toml`. Storage locations are configured with
`[paths] hub_cache`, `kernel_cache`, and `core_cache`; `[memory] reserve`
leaves GPU memory available for other processes during preparation and serving.
Ignition additionally budgets 1 GiB for warm-up and capture, plus 128 KiB per
effective prefill token above 4096, including mixed prompt/decode rows.
Preparation KV backing covers a prefill chunk plus boundary pages per captured request row, unless an
explicit preparation page count is supplied programmatically. Continuation
backing covers the null row, live request and verification rows, and snapshot
destinations used during preparation. Planned prefix-cache slots remain virtual;
they do not require physical backing during export. The memory report separates
the declared continuation extent from `preparation_state_rows` and
`preparation_state_bytes` where those extents differ. Both caches retain their
full virtual extents in the core. Helios
sizes its caches after uploading the selected graphs, keeping a separate 64 MiB
driver margin.
At core load time, `flare run --kv-cache-limit context` bounds the shared
KV pool by one prepared context; `concurrency` uses one context per selected
active request, and the default `memory` fills the available budget. Runtime
`--memory-limit` accepts an occupied size (`30G`), free reserve (`-30G`), or
fraction of total device memory (`0.8`). It replaces the exported serving
reserve and includes model resources as well as caches. Both flags apply at
core load time without another export. See
[runtime memory limits](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#runtime-memory-limits) for rounding,
minimum capacities, and integrated-memory accounting. These flags do not
affect preparation's memory policy.

Before compilation and capture, preparation prints a persistent graph catalog
with counts, batch and prefill capacities, logical widths, physical target rows,
and draft depths, including when `--verbose` is omitted.
Ignition captures power-of-two
batch capacities through the concurrency limit
and width one at every bucket. Rectangular speculative and verification shapes
require `batch * width <= speculative_token_capacity`; the preparation flag
`--speculative-token-capacity` defaults to 128 physical target rows except for
Gemma 4's derived capacity and Muse Spark's 32 rows. Packed recipes use the
shared capacity selection
described under DeepSeek V4.1 rather than rectangular `batch * width` shapes.
Flare can reduce concurrency at load time. Rectangular catalogs permit smaller
positive draft limits; packed catalogs require their captured positive depth or
zero. Prefill capacity stays prepared.
With `--mixed-prefill`, Qwen also captures mixed prompt/decode graphs: every
prompt bucket at width one and one balanced prompt bucket at each wider
verification depth, for each batch capacity of at least two. The ordinary and
draft-state-maintaining catalogs remain distinct. Mixed capture is disabled by
default and independent of the MTP flags.
See [mixed graph coverage](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/scheduling-runtime-design.md).

## Serving runtime cores

Load an exported `.safetensors` core directly with the native CLI:

```sh
./flare-cli/target/release/flare run /data/flare-runtime/qwen38-tp2-mtp5.safetensors \
  --gpus 0,1
curl --fail http://127.0.0.1:8000/health
```

Select a subset of a core's captured execution capacities:

```sh
./flare-cli/target/release/flare run /data/flare-runtime/qwen38-tp1-mtp5.safetensors \
  --gpus 2 --max-concurrency 2 --mtp-draft-tokens 3 \
  --no-mtp-adaptive-verification
```

`--mtp-draft-tokens N` limits each round to N drafts plus its pending input.
`--mtp-draft-tokens 0` selects ordinary prefill, decode, and prefix-cache graphs
without draft execution or draft-state updates. Speculative exports omit these
ordinary graphs by default to reduce preparation resources and core graph count;
cores exported without `--include-no-mtp` reject native `--mtp-draft-tokens 0`.
Ignition's `--include-no-mtp` additionally constructs, tunes, compiles, and
captures the MTP-disabled execution mode; it requires positive draft depth and
rejects `--no-mtp`. Adaptive width-one rounds retain draft state so
later rounds can resume speculation. Ignition's `--no-mtp` excludes the draft model
during preparation. `--mtp-adaptive-verification` selects among the loaded
widths; `--no-mtp-adaptive-verification` selects the fixed width where captured,
with width-one execution available at larger batch capacities. Omitted flags
use the core's serving defaults. Limits cannot exceed captured capacity;
missing required batch/width combinations fail before GPU initialization.
Concurrency three requires the batch-four bucket. Only selected graphs and
required kernel functions are loaded. Weights, MTP weights, and transport buffers
retain their prepared layouts. Continuation rows and KV pages occupy separate
fixed virtual ranges with declared maximum extents. Helios backs those ranges
according to selected concurrency, verification width, and available GPU memory;
reducing execution state leaves more physical memory for KV pages.

The selected GPU count must match the core, and each GPU must match its
rank's architecture and memory requirements. Flare serves all ranks in one
process with one execution thread per rank. Its dashboard runs on an
interactive terminal. Use `--api-key-file PATH` to supply a serving API key;
exported cores do not contain the key. Stop Flare with Ctrl-C or SIGTERM
so native replay drains before CUDA resources are released.

## DGX Spark

DGX Spark's GB10 is SM121 and shares physical DRAM with the CPU. Prepare an
SM121 core on Spark; an SM120 core does not satisfy the architecture
check. GPU weights, KV, registered host buffers, resident embedding tables,
compiler workers, and the OS compete for that memory. Set `[memory] reserve`
for host activity as well as driver headroom; `reserve = "4G"` leaves four GiB
outside the model's cache budget. RAM embedding tables load before cache
sizing. Disk embedding tables use bounded staging and can retain their scale
planes in RAM with `--embedding-table-resident-scales`. The loader accounts for
resident scales and the optional row cache before sizing KV, for both PLE and
Engram cores. Disk tables default to a 1 GiB host-RAM row cache per Spark;
`--embedding-table-cache-size` overrides it, and `0` disables it.

Spark's NVML interface does not report VRAM capacity. Ignition identifies an
integrated device through CUDA and uses Linux `MemAvailable`, capped by CUDA's
device total, for planning. Qwen preparation and Helios use the same available
RAM budget when allocating weights and caches; swap is not GPU capacity.
CUDA free-memory queries exclude reclaimable page cache on GB10. Compiler worker
budgets account for both CPU and GPU allocations in shared RAM. Helios sizes
its caches independently after loading.
VMM allocations and registered host mappings remain distinct CUDA
memory types despite sharing DRAM; do not dereference a device allocation on
the CPU or replace system-scope synchronization with volatile accesses. See
[NVIDIA's Spark CUDA guidance](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html).

A model too large for one Spark runs tensor-parallel across two, three, or four Sparks,
one rank per host, reducing through b12x RoCEnante over their ConnectX-7 ports:
`ignition export --ranks N --rendezvous ADDR:PORT` on rank zero with
`ignition join` on each peer writes one core on rank zero, and
`flare orbit run NODE:CORE --cluster NAME` serves it from any machine,
starting every rank through its host's `flare agent`. See
[serving across DGX Sparks](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/multi-host.md) for agent installation, pairing,
and failures.

## Core and development serving

Export a core, then launch the native server:

```sh
.venv/bin/ignition export qwen3.8-flash --gpus 0,1
.venv/bin/ignition convert CACHE_ENTRY --form packed --output qwen.safetensors
flare-cli/target/release/flare run qwen.safetensors --gpus 0,1
```

To test a serving-only Rust change, rebuild Flare and load an existing compatible
core. Re-export when changing prepared kernels, capacities, or the core
format. Export publishes a cache entry and takes no destination;
`ignition convert --output` destinations must not already exist.

Use `.venv/bin/ignition export --help` for preparation flags and
`flare-cli/target/release/flare run --help` for serving flags. See [the runtime core design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/runtime-core-design.md)
for resource ownership and [the CLI design](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md) for configuration.

For fault diagnosis, `ignition debug-serve` hands prepared graphs directly to
Helios without exporting a core. Its native path requires Heliopause's
`qualification` Cargo feature. All debug modes, including `--direct` and
`--eager`, are unsuitable for actual serving or apples-to-apples performance
comparisons against other runtimes; use an exported core with `flare run`.
Select idle devices explicitly; see [the debug launch example](https://github.com/NVIDIA/hyperflare-inference/blob/main/docs/cli-design.md#development-without-core-export)
for the extension build and diagnostic commands.
