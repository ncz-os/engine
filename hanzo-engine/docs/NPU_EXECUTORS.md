# NPU Executors

NPU executors let the Hanzo engine serve `/v1/embeddings` from accelerator graphs compiled for vendor NPUs, with a common `GraphExecutor` trait so Intel OpenVINO, AMD XDNA, Qualcomm Hexagon, and Apple ANE can plug in later.

## Trait: `GraphExecutor`

`hanzo-engine/src/npu/executor.rs` defines:

- `name()` — canonical executor kind string used in manifests (`cix-zhouyi`, `mock`).
- `tier()` — execution tier/level (mirrored conceptually from mnemos-embedkit adapters).
- `probe() -> ProbeStatus` — cheap, side-effect-free availability check.
- `is_reentrant()` — true only if concurrent `run` calls are safe; otherwise the engine serializes through one lock.
- `load(&GraphBundle)` — load compiled graph buckets.
- `shapes() -> &[BucketSpec]` — compiled `(batch, seq, hidden_dim, file_name)` buckets.
- `run(input_ids, attention_mask, bucket) -> Vec<f32>` — return `[batch, seq, hidden]` last hidden states.
- `close()` — release runtime context.

`NpuEmbeddingModel` tokenizes with the engine tokenizer, selects the smallest fitting bucket, pads while honoring the attention mask, runs the executor, applies masked mean pooling, optionally L2-normalizes, and runs a startup cosine self-check.

## Building a model from a directory

`hanzo_engine::npu::build_model_from_dir(model_dir)` reads `<model_dir>/npu-manifest.toml`, resolves the executor named by the manifest (probing it first; if the probe fails, return an error that names the executor and the probe reason), loads the tokenizer from `tokenizer_path`, loads the graph bundle into the executor, and runs the startup self-check when a reference is present.

The `cix-zhouyi` executor requires the `cix-npu` cargo feature (`cargo build --features cix-npu`) and the vendor runtime library specified by `HANZO_NPU_CIX_LIB` or the system loader.

## Manifest

Model directories include `npu-manifest.toml`:

```toml
model_id = "example-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "cix-zhouyi"
numerics = "cix-zhouyi-v3-w8a8"
hidden_dim = 768
max_seq_len = 512

[[graphs]]
batch = 1
seq = 8
dtype = "f16"
file_name = "graph_1_8.cix"

[[graphs]]
batch = 1
seq = 512
dtype = "f16"
file_name = "graph_1_512.cix"

[self_check]
sentence = "reference sentence"
expected = [0.1, 0.2, 0.3, 0.4]
cosine_gate = 0.98
```

Fields:

- Required: `model_id`, `tokenizer_path`, `executor`, `numerics`, `graphs`, `hidden_dim`.
- Optional with defaults: `normalize` defaults true; `max_seq_len` defaults 512; `pooling` is optional (set `"graph"` when the compiled graph returns a pooled vector per row, otherwise masked mean pooling is applied to per-token states); `self_check` is optional.
- `max_seq_len` must be less than or equal to the largest compiled sequence bucket.
- `self_check.cosine_gate` must be in `(0, 1]`.

## Adding Another Platform

Implement `GraphExecutor` behind a cargo feature:

1. Load the vendor runtime at runtime via `dlopen`/`libloading`; no link-time dependency.
2. Define `#[repr(C)]` tensor/job structs matching the vendor ABI.
3. Implement `probe()` to return `Unavailable` with a clear reason when the vendor library is missing.
4. Implement `run()` with a 5-second job timeout.
5. Add unit tests that do not require hardware (struct sizes, missing-library errors, probe false).
6. Add an `#[ignore]` hardware test documented here.
7. Register the executor kind string in `hanzo-engine/src/npu/model.rs:create_executor`.

## OpenVINO (Intel NPU, iGPU, CPU)

Build with `--features openvino-npu`; the OpenVINO C library is found at run time (`LD_LIBRARY_PATH` or `OPENVINO_INSTALL_DIR`).
Export a graph with `scripts/export_openvino_embedding.py MODEL.onnx TOKENIZER.json OUT_DIR --seq 128`.
One model directory holds one fixed shape; `HANZO_NPU_OV_DEVICE` selects the device (default `NPU`).

Future targets: AMD XDNA, Qualcomm Hexagon, Apple ANE.

## Numerics Fingerprint Rule

Vectors from different numerics classes must never be mixed. The manifest `numerics` field records the class (for example `cix-zhouyi-v3-w8a8`); The server does not serve NPU models yet; when it does, it must report this class and refuse to mix classes in one response. CIX w8a8 is about 0.992 cosine against FP32; FP32/FP16 paths are 0.9999+.

## Hardware Tests

CIX: `cargo test -p hanzo-engine --features cix-npu -- --ignored cix_hardware` on a Sky1 board with the NPU driver. Build the reference bucket graphs, set `HANZO_NPU_CIX_LIB` to the vendor `libnoe.so`, place `.cix` graph files in the model directory, and run `build_model_from_dir()`.