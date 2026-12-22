# LLM.md — Hanzo Engine

Canonical project memory for AI agents (`CLAUDE.md`, `AGENTS.md`, `QWEN.md`, `GEMINI.md` symlink here). Record significant discoveries here; never create stray summary files.

## What this is

**Hanzo Engine** is Hanzo AI's native Rust inference engine (LLM, vision, audio, speech, music, 3D, diffusion, embeddings) serving the `/v1` inference plane.

- **Library (`hanzo-engine/`)**: core inference + canonical `hanzo_engine::{InferenceEngine, EmbeddingEngine, infer, embed}` registry consumed by EVM precompiles `0x0201`/`0x0202`.
- **CLI (`hanzo-cli/` -> `hanzo-engine`)**: `serve`, `run`, `bench`, `tune`, `from-config`, `doctor`, `zen`, `train`, `quantize`, `calibrate`. Links `hanzo-server-core` in-process.
- **Server (`hanzo-server/` -> `hanzo-server`, packaged as `hanzoai`)**: legacy subcommand server.
- **Other crates**: `hanzo-server-core` (`/v1` HTTP routing & `auto_profile`), `hanzo` (Rust API), `hanzo-pyo3` (Python), `hanzo-quant`, `hanzo-paged-attn`, `hanzo-vision`, `hanzo-audio`, `hanzo-llm-mcp`, `hanzo-router`, `hanzo-train`, `hanzo-worlds`, `hanzo-receipt`, `hanzo-kv-fabric`, `hanzo-tokenizer`, `hanzo-sandbox`, `hanzo-code-exec`.
- **Tensor framework**: our fork `hanzoai/ml` (`hanzo-ml`, `hanzo-nn`, `hanzo-transformers`, `hanzo-flash-attn{,-v3}`, `hanzo-metal-kernels`, `hanzo-kernel`).

## Brand & licensing rules

- **One name**: Hanzo Engine. Never describe it as an "LLM gateway" or "OpenAI-compatible proxy"; OpenAI/Anthropic wire formats are a feature. HTTP paths are **`/v1/...`** only (never `/api/`; CLI UI uses `/ui/v1/*`, gated by `hanzo.yml` `v1-only`).
- **Provenance & licenses**: `LICENSE` is MIT naming the original author first, then `Hanzo AI, Inc.` — never remove the first line. `LICENSE-APACHE` + `NOTICE` are required for vendored GPU kernels (Apache-2.0 §4(d)). Brand sweeps skip `LICENSE`, `LICENSE-APACHE`, `NOTICE`, `tools/upstream-map.sh`, and per-file ported headers.

## Zero-flag / zero-env auto-profile & unified-memory admission

Bare `hanzo-engine serve -m <model>` requires **zero `--flags` and zero `ENGINE_*` env vars** across CUDA, ROCm, Vulkan, Metal, and CPU (`hanzo-server-core/src/auto_profile.rs`, `hanzo-engine/src/utils/memory_admission.rs`):

- **Physical-RAM admission (`memory_admission.rs`)**: cross-process `flock(2)` ledger (`/run/hanzo/memory-admission.json`, fallback `XDG_RUNTIME_DIR` / tmp). Counts physical RAM only (never swap), enforces `infra_reserve` + `host_budget_bytes` + `max_concurrent_large_models` (default 1 peer PID), deduplicates `MAP_SHARED` PLE/shard inodes, applies ISQ weight scaling (`isq_weight_ratio`), and excludes this process's own ancestor `hanzod`/`luxd`/`zood` `job:<JOB_ID>` lease while keeping sibling/peer leases fail-closed.
- **Headroom-aware DFlash 2 auto-discovery (`auto_profile.rs`)**: probes `memory_admission::probe_unified_memory_headroom` (same `infra_reserve`, ISQ primary estimate, peer leases, own-job exclusion). Auto-enables `zen7-dflash2` when `headroom >= drafter_bytes + 4 GiB`; when tight, logs `INFO` and auto-skips optional DFlash so the primary model boots cleanly with zero `ENGINE_DFLASH=0`. Explicit `--no-dflash` forces off; explicit `--dflash <path>` fails closed with `ERR_UNIFIED_MEMORY_ADMISSION_DENIED` when `headroom < drafter_bytes`.
- **Auto-configured `max_seqs`, `kv_cache`, `paged_attn`, graphs**:
  - `max_seqs`: derived from `AutoHardwareProfile::recommended_max_seqs` (CPU 4, iOS 2, Metal/Ampere/Arc B580 8, Blackwell/Ada/Strix Halo 16, Instinct 32..128) and clamped on tight unified memory (`<16 GiB` headroom -> `<=8`, `<8 GiB` -> `<=4`). Explicit `--max-seqs` always wins.
  - `kv_cache`: `Auto` (full precision) by default; auto-promotes to `Q4` for `ctx >= 128K`, `total_tokens >= 256K`, or tight unified headroom (`<8 GiB`), and `Q3` for `total_tokens >= 1M`.
  - `paged_attn`: ON by default for CUDA, ROCm, NCCL, discrete Vulkan; auto-enabled on Metal/unified Vulkan only when DFlash attaches with headroom; OFF on CPU and Unlimited QSA Sliding Window.
  - Decode graphs (`CUDA`/`ROCm`/`Vulkan`), `SparseKvTierConfig`, and long-context `LSA` are default-ON.

## Essential commands

```bash
cargo check -p hanzo-engine --no-default-features --features metal
cargo test -p hanzo-engine -p hanzo-quant -p hanzo-vision -p hanzo-server-core
cargo fmt --all -- --check
cargo clippy --workspace --tests --examples -- -D warnings

# Zero-flag serving
hanzo-engine serve -m <model_id_or_path>
hanzo-engine run -m <model_id_or_path> -i "prompt"
```

- **ROCm unified APUs (Strix Halo `gfx1151`)**: run with `HSA_XNACK=1` so managed allocations page into the unified GTT pool instead of the small VRAM carve-out.
- **CI & releases**: canonical CI runs on Hanzo Factory via root `hanzo.yml` + `.hanzo/workflows/` (`ghcr.io/hanzoai/engine`). GitHub is a mirror only.

## Architecture & core invariants

- **Pipelines & loading**: all models implement `Pipeline` (`hanzo-engine/src/pipeline/mod.rs`) via `Loader` (`loader.rs`). Respect `VarBuilder::pp` prefix scoping and `model.safetensors.index.json`.
- **Decode graphs (`pipeline/cuda_graph.rs`, `pipeline/rocm_graph.rs`)**: `model_supports_decode_graph` invariant — only variants whose decode RoPE reads the device `metadata.rope_positions` buffer are graph-safe; host-offset RoPE or per-forward mRoPE must stay eager.
- **Flash prefill (`using_flash_attn`)**: default ON for dense safetensors prefill; GGUF/quantized models stay eager via `CausalMaskConfig::gguf()`.
- **Hybrid prefill (`pipeline::prefill_forwards`)**: on hybrid GDN+attention models, every forward batch must contain either all-new (offset 0) or all-continuing rows of equal chunk length, and `bind_recurrent_slots` binds slots per forward.
- **Zen 7 (`models/quantized_zen6`, `models/zen6::manifest`, `models/qsa.rs`)**:
  - Public name `zen7` (`NormalLoaderType::Zen6`; legacy `zen6` accepted on load only via `legacy.rs`).
  - Both native safetensors (`Zen6Loader`) and GGUF (`pipeline/gguf.rs`) build `models/quantized_zen6::ModelWeights`. `manifest` derives every tensor's name, dtype, shape, and `Role::{Device,Host}` from config and fails closed on drift.
  - Routed experts stay packed NVFP4; dense side layers are block FP8; layer-1 PLE n-gram table is `Role::Host` mmap'd (never charged to KV budget; read each shard from its header offset).
  - QSA sparse attention + YaRN M-RoPE share one forward across both doors (`--rope-yarn-factor F` extends GGUF metadata; size paged KV with `--pa-context-len`).
  - MTP head (`models/quantized_zen6_mtp.rs`) keeps full-sequence KV; `--prompt-lookup-ngram N --gamma G` extends drafts for greedy batches.
  - Native NVFP4 converter: `hanzo-quant::modelopt` / `hanzo-nvfp4` (`amax`, `shard`, `finish`, `parity`, `table-parity`).
- **Qwen3.5/3.6 GDN & `hanzo-kernel`**: `models/gdn.rs` routes through fused per-backend kernels (portable f32 scalar scan is the CPU/Vulkan oracle). `hanzo-kernel` lowers `#[kernel(targets(...))]` across CUDA/ROCm/Vulkan/Metal/WebGPU/CPU.
- **Qwen3-VL GGUF**: `qwen3vl`/`qwen3vlmoe` text backbones reuse `quantized_qwen3`/`quantized_qwen3_moe` (text-only; mmproj vision projector is safetensors `Qwen3VLLoader` only).
- **CUDA MoE exact lane (`src/cuda/exact/route.cu`, `cuda::lane::Lane`)**: built without `--use_fast_math`; gate GEMMs use cuBLAS `GemmEx` with 32 MiB workspace (`lane::CUBLAS = 13.1.1`) and capture-safe side-stream fork/join (`cuda::branch`).

## Modalities & specialized surfaces

- **Embeddings (`/v1/embeddings`)**: exact-length bucketing by default (see Embedding batching below), Matryoshka `dimensions` truncation + re-normalization, refuses unreadable modalities with 422. Supports Qwen3-Embedding and EmbeddingGemma 2 (`embedding_models/embedding_gemma2.rs`; never F16).
- **Audio & Music**: ASR (`/v1/audio/transcriptions`), TTS (`/v1/audio/speech`), ACE-Step music (`/v1/audio/music`, `SpeechLoaderType::AceStep`).
- **Video & Animation**: WAN (`/v1/videos`), MuseTalk lip-sync (`/v1/animate`, `--arch musetalk`).
- **3D & World Models**: Pixal3D / TRELLIS (`/v1/3d`, `diffusion_models/pixal3d/`, sparse SLAT + FlexiCubes -> GLB), Oasis-500M (`diffusion_models/oasis/`), LLaDA dLLM (`models/llada.rs`), `hanzo-worlds` (`POST /v1/worlds/{world}/inference`, host-owned policy & admissibility behind `x-org-id`).
- **Request-local `session_memory`**: native Zen path only (`HANZO_MEMORY_CONTROLLER`), ephemeral 32-dim residual / quantized activation bank (`off|fast|hmem|gate|combined`, plus `probe` on dev profiles), reported in `timings.run.session_memory`.
- **Request surface (`hanzo-server-core/src/controls.rs`)**: pure validation shared across Chat, Completions, Responses, Messages; defaults from `defaults.rs`; OpenAI error envelope except `/v1/messages` (Anthropic).
- **GGUF tokenization**: preserves combining marks and atomic infill/repo delimiters; set `HANZO_TOKENIZER_GGUF` + `HANZO_TOKENIZER_JSON` for offline reference regression.

### Embedding batching and attention

- `/v1/embeddings` sends one sequence per input. The scheduler groups equal lengths by default.
  CPU and CUDA BERT with a pad id and CPU Qwen3 can group short prompts in 16-token buckets
  up to 64 tokens when pooling comes first. Pad only to the longest member. XLM-R needs its configured pad id
  because zero is a real token. Qwen3 hides right padding causally. Pool each real prefix before
  applying the remaining sentence-transformers modules to the batch.
- CUDA BERT uses the fused last-axis softmax for inference. For one sequence, cuBLAS reads
  interleaved heads directly. Multiple sequences need contiguous heads because the stride
  changes at the sequence boundary. Projections of at least 64 rows use a cuBLASLt bias
  epilogue with FP32 compute when available. On discrete CUDA devices word tables of at
  least 256 MiB live on the host. Only the selected rows move to the GPU.
- CPU BERT and full causal Qwen3 attention use `embedding_models/cpu_attention.rs`. A 2,503-token
  input with 16 heads would materialize 100 million scores per layer. Parallelize over heads and
  64 query rows, normalize in FP32 and reuse each tile for the value product. Each GEMM inside
  that parallel loop runs single-threaded. Sliding-window Qwen3 stays on the regular SDPA path.

## Observability, provenance, pinned models & router

- **Measured identity (`GET /v1/learning/identity`, `pipeline/measured.rs`)**: every opened weight/config/tokenizer/adapter/drafter file is hashed from its pinned open FD (`hanzo_quant::pinned`); files replaced mid-load fail closed; network/FUSE files >1 GiB or mmapped weights are refused. `POST /v1/chat/completions` emits `served_identity`; `usage.run` / `timings.run` emit `input_ids_sha256`, `output_ids_sha256`, `sampling_sha256`, `identity_sha256`, `runtime_state`.
- **Training provenance (`hanzo-train/src/provenance.rs`)**: emits canonical provenance receipts with measured SHA-256 and ML-DSA-65 attestation.
- **Verification receipts (`hanzo-receipt/`)**: `hanzo.verification-receipt/1` is the single contract; regenerate fixtures with `cargo run -p hanzo-receipt --example write_corpus`.
- **Health & metrics (`observe.rs`, `handlers.rs`, `engine/ledger.rs`)**: lock-free atomics; `/health` returns 503 if engine exits or overstays phase (30s idle, 300s decode, 1800s prefill); `serve_api:` INFO lines feed `scripts/bench_serve.py`.
- **License (`license.rs`)**: verifies against `HANZO_LICENSE_PUBKEY` (production key in Hanzo KMS `/engine/LICENSE_SIGNING_KEY`).
- **Pinned Zen models (`hanzo_engine::zen`)**: compiled-in `catalog.json` (commit + per-file size/SHA-256 + MIT/Apache-2.0 license gate); `-m zen:<id>` / `-m zen:auto` verifies offline and hardlinks into `<cache>/hanzo-zen/<pin>/`, failing closed on any drift.
- **`hanzo-router`**: `RoutePolicy` trait, `pick_agent` session/prefix placement, 15s SSE keep-alive pings, org-scoped `cache_salt` injection, `/v1/models` liveness probes, loopback listener by default.

## Optional environment variable namespaces

No env vars are required for standard operation. Optional overrides are strictly namespaced:
- **`ENGINE_*`**: optional runtime overrides (`ENGINE_KV_CACHE_DTYPE`, `ENGINE_DFLASH`, `ENGINE_LSA`, `ENGINE_SPARSE_KV_TIER`, `ENGINE_CUDA_GRAPHS`, `ENGINE_ZEN6_CUDA_GRAPHS`, `ENGINE_ROCM_GRAPHS`, `ENGINE_VK_GRAPHS`, `ENGINE_FLASH_PREFILL`, `ENGINE_ADMIN_APPS`, `ENGINE_ALLOW_LOCAL_MEDIA`, `ENGINE_INSTANCE_ID`, `ENGINE_NO_NCCL`, etc.), falling back silently to legacy `HANZO_*` only when unset.
- **`ML_*`**: `hanzo-ml` kernel/DSL policies (`ML_DSL_POLICY`, `ML_*_IMPL`, `ML_VK_POOL_CAP_GB`).
- **`HANZO_*`**: cloud auth & KMS license (`HANZO_API_KEY`, `HANZO_ENGINE_LICENSE_TOKEN`, `HANZO_ENGINE_LICENSE_FILE`) and job identity (`HANZO_JOB_ID` / `JOB_ID`).

## Code style & pitfalls

- **Comments**: default to none; explain *why* only (hidden constraint, invariant, spec). One-line ASCII only; no multi-paragraph `///` banners or task/PR references.
- **Magic values**: hoist to named `const`s (and `pub const` across module boundaries).
- **Shape**: wrap 6+ args in a small context struct; no unnecessary shims or fallbacks.
- **Commits**: conventional (`feat(crate):`, `fix(crate):`, `docs:`). Always run `cargo check` / `cargo test` before finishing; never leave TODOs.
- **Pitfalls**:
  - `torch.bucketize(right=True)` maps to `binary_search_by` `Ok(i) => i + 1` (bisect_right), `Err(i) => i`.
  - Causal Conv1d left padding is `effective_kernel_size - stride`, not `(kernel_size - 1) * dilation`.
  - Benchmark harnesses: `scripts/bench_http.py`, `scripts/bench_serve.py`, `scripts/bytes_per_token.py`.
