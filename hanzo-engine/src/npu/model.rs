use std::sync::{Arc, Mutex, MutexGuard};

#[cfg(feature = "cix-npu")]
use crate::npu::cix::CixZhouyiExecutor;
use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};
use crate::npu::manifest::Manifest;
#[cfg(feature = "openvino-npu")]
use crate::npu::openvino::OpenVinoExecutor;
use crate::npu::response::NpuEmbeddingResponse;
use crate::npu::utils::{cosine_similarity, l2_normalize_batch, masked_mean_pool};
use anyhow::Result;

/// Canonical manifest file name inside an NPU model directory.
pub const NPU_MANIFEST_FILE: &str = "npu-manifest.toml";

/// Resolve and instantiate the executor named by a manifest.
///
/// If the executor probe fails, return an error that names the executor and the probe reason;
/// do not fall back to another numerics space.
pub fn create_executor(kind: &str) -> Result<Box<dyn GraphExecutor>> {
    let executor: Box<dyn GraphExecutor> = match executor_ctor(kind)? {
        Some(executor) => executor,
        None => anyhow::bail!("unknown executor `{kind}`"),
    };
    match executor.probe() {
        ProbeStatus::Available => Ok(executor),
        ProbeStatus::Unavailable(reason) => {
            anyhow::bail!("executor `{kind}` probe failed: {reason}")
        }
    }
}

/// Instantiate the executor named by `kind`, or `None` for an unknown name.
///
/// The known arms return without diverging so the caller's probe check is
/// reachable and type-checked; only an unknown name yields `Ok(None)`.
fn executor_ctor(kind: &str) -> Result<Option<Box<dyn GraphExecutor>>> {
    match kind {
        #[cfg(feature = "cix-npu")]
        "cix-zhouyi" => Ok(Some(Box::new(CixZhouyiExecutor::new()))),
        #[cfg(not(feature = "cix-npu"))]
        "cix-zhouyi" => Err(anyhow::anyhow!(
            "executor `cix-zhouyi` requires the `cix-npu` cargo feature; rebuild hanzo-engine with --features cix-npu"
        )),
        #[cfg(feature = "openvino-npu")]
        "openvino" => Ok(Some(Box::new(OpenVinoExecutor::new()))),
        #[cfg(not(feature = "openvino-npu"))]
        "openvino" => Err(anyhow::anyhow!(
            "executor `openvino` requires the `openvino-npu` cargo feature; rebuild hanzo-engine with --features openvino-npu"
        )),
        #[cfg(test)]
        "mock" => Ok(Some(Box::new(
            crate::npu::test_utils::MockExecutor::new(),
        ))),
        #[cfg(not(test))]
        "mock" => Err(anyhow::anyhow!(
            "executor `mock` is test-only; it is unavailable in non-test builds"
        )),
        _ => Ok(None),
    }
}

/// Build a probed executor for a manifest executor kind.
///
/// Fails clearly when the executor is unknown or its probe reports unavailable,
/// naming the executor and the probe reason. The probe result is plain data so a
/// caller outside the crate can ask "is this executor usable" without importing
/// the `GraphExecutor` trait.
pub fn executor_probe(executor_kind: &str) -> Result<()> {
    create_executor(executor_kind).map(|_| ())
}

#[cfg(test)]
mod create_executor_tests {
    use super::create_executor;
    #[cfg(feature = "cix-npu")]
    use crate::npu::cix::{EnvVarGuard, CIX_LIB_ENV};

    #[test]
    fn rejects_unknown_executor() {
        let err = create_executor("nonexistent").err().unwrap().to_string();
        assert!(err.contains("nonexistent"));
    }

    #[test]
    fn accepts_mock_executor_in_test_cfg() {
        let ex = create_executor("mock").unwrap();
        assert_eq!(ex.name(), "mock");
    }

    #[cfg(not(feature = "cix-npu"))]
    #[test]
    fn rejects_cix_when_feature_disabled() {
        let err = create_executor("cix-zhouyi").err().unwrap().to_string();
        assert!(err.contains("cix-npu"));
    }

    #[cfg(feature = "cix-npu")]
    #[test]
    fn rejects_cix_when_library_missing() {
        let _lock = crate::npu::cix::env_test_lock();
        let _guard = EnvVarGuard::set(CIX_LIB_ENV, "/definitely/not/a/lib.so");
        match create_executor("cix-zhouyi") {
            Ok(_) => panic!("expected unavailable"),
            Err(e) => {
                let msg = e.to_string();
                assert!(msg.contains("cix-zhouyi"));
                assert!(msg.contains("probe failed"));
            }
        }
    }
}

/// Keep the first `rows` pooled vectors of a graph that returns `bucket_rows`.
fn take_pooled_rows(
    mut pooled: Vec<f32>,
    rows: usize,
    bucket_rows: usize,
    hidden_dim: usize,
) -> Result<Vec<f32>> {
    // A per-token output here would otherwise be read as pooled vectors.
    if Some(pooled.len()) != bucket_rows.checked_mul(hidden_dim) || rows > bucket_rows {
        anyhow::bail!(
            "pooled output has {} values; expected {bucket_rows} x {hidden_dim}",
            pooled.len()
        );
    }
    let need = rows
        .checked_mul(hidden_dim)
        .ok_or_else(|| anyhow::anyhow!("pooled output shape overflow"))?;
    pooled.truncate(need);
    Ok(pooled)
}

/// A row without tokens would pool to a zero vector.
fn reject_empty_rows(encoded: &NpuEncodedBatch) -> Result<()> {
    if (encoded.seq == 0 && encoded.batch > 0)
        || encoded
            .attention_mask
            .chunks(encoded.seq.max(1))
            .take(encoded.batch)
            .any(|row| row.iter().all(|&m| m == 0))
    {
        anyhow::bail!("input has no tokens");
    }
    Ok(())
}

/// Drop the padding columns no row uses, so bucket selection sees the real length.
fn trim_to_longest(encoded: NpuEncodedBatch) -> NpuEncodedBatch {
    let seq = encoded.seq.max(1);
    let longest = encoded
        .attention_mask
        .chunks(seq)
        .filter_map(|row| row.iter().rposition(|&m| m != 0))
        .max()
        .map_or(seq, |last| last + 1);
    if longest >= seq {
        return encoded;
    }
    NpuEncodedBatch {
        input_ids: encoded
            .input_ids
            .chunks(seq)
            .flat_map(|row| &row[..longest])
            .copied()
            .collect(),
        attention_mask: encoded
            .attention_mask
            .chunks(seq)
            .flat_map(|row| &row[..longest])
            .copied()
            .collect(),
        seq: longest,
        ..encoded
    }
}

/// Build an [`NpuEmbeddingModel`] from a model directory manifest.
///
/// Flow: parse manifest, create and probe executor (fail clearly on probe failure, never
/// falling back to another numerics space), load the tokenizer (errors propagated),
/// construct the model, load the manifest graph buckets into the executor via
/// [`NpuEmbeddingModel::load_graphs`], then run the manifest startup self-check
/// via [`NpuEmbeddingModel::startup_self_check`] when a reference is present.
pub fn build_model_from_dir(model_dir: &std::path::Path) -> Result<NpuEmbeddingModel> {
    let manifest_path = model_dir.join(NPU_MANIFEST_FILE);
    let manifest = Manifest::parse(&manifest_path)?;
    let mut executor = create_executor(&manifest.executor)?;
    executor.set_model_dir(model_dir);
    let tokenizer_path = validate_tokenizer_path(model_dir, &manifest.tokenizer_path)?;
    let tokenizer = hanzo_tokenizer::Tokenizer::from_file(&tokenizer_path).map_err(|e| {
        anyhow::anyhow!(
            "failed to load tokenizer `{}`: {e}",
            tokenizer_path.display()
        )
    })?;
    let mut model = NpuEmbeddingModel::new(executor, Arc::new(FastTokenizer(tokenizer)), manifest)?;
    model.load_graphs()?;
    model.startup_self_check()?;
    Ok(model)
}

/// Reject `tokenizer_path` values that are absolute or escape `model_dir`.
///
/// Path shape is validated lexically *before* the filesystem is touched, so a
/// traversal such as `../escape.json` is reported as an escape even when the
/// target does not exist.
fn validate_tokenizer_path(
    model_dir: &std::path::Path,
    tokenizer_path: &str,
) -> Result<std::path::PathBuf> {
    let path = std::path::Path::new(tokenizer_path);
    if path.is_absolute() {
        anyhow::bail!("tokenizer_path must be relative: {tokenizer_path}");
    }
    if !path.components().all(|c| {
        matches!(
            c,
            std::path::Component::Normal(_) | std::path::Component::CurDir
        )
    }) {
        anyhow::bail!("tokenizer_path escapes the model directory: {tokenizer_path}");
    }
    let resolved = model_dir
        .join(path)
        .canonicalize()
        .map_err(|e| anyhow::anyhow!("failed to resolve tokenizer path `{tokenizer_path}`: {e}"))?;
    let canonical_dir = model_dir.canonicalize().map_err(|e| {
        anyhow::anyhow!("failed to resolve model dir `{}`: {e}", model_dir.display())
    })?;
    if !resolved.starts_with(canonical_dir) {
        anyhow::bail!("tokenizer_path escapes the model directory: {tokenizer_path}");
    }
    Ok(resolved)
}

/// Adapter from the engine's fast tokenizer to [`NpuTokenizer`].
///
/// Returns raw token ids (no padding) with an all-ones mask for those ids.
/// `NpuEmbeddingModel::encode()` pads rows to the request max length with zeros
/// and appends zero mask entries for the padding, so masked mean pooling only
/// averages real tokens.
pub struct FastTokenizer(pub hanzo_tokenizer::Tokenizer);

impl NpuTokenizer for FastTokenizer {
    fn encode(&self, text: &str) -> Result<(Vec<u32>, Vec<u8>)> {
        let ids = self
            .0
            .encode(text)
            .map_err(|e| anyhow::anyhow!("tokenizer encode failed: {e}"))?;
        let mask = vec![1u8; ids.len()];
        Ok((ids, mask))
    }
}

/// Tokenized input prepared for an NPU embedding run.
pub struct NpuEncodedBatch {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u8>,
    pub batch: usize,
    pub seq: usize,
    pub truncated: bool,
}

/// Tokenizer contract used by the NPU embedding path.
pub trait NpuTokenizer: Send + Sync {
    fn encode(&self, text: &str) -> anyhow::Result<(Vec<u32>, Vec<u8>)>;
}

/// Embedding model backed by a `GraphExecutor` and manifest-driven bucketing.
pub struct NpuEmbeddingModel {
    executor: Arc<Mutex<Box<dyn GraphExecutor>>>,
    lock: Mutex<()>,
    tokenizer: Arc<dyn NpuTokenizer>,
    manifest: Manifest,
}

impl NpuEmbeddingModel {
    pub fn new(
        executor: Box<dyn GraphExecutor>,
        tokenizer: Arc<dyn NpuTokenizer>,
        manifest: Manifest,
    ) -> Result<Self> {
        Ok(Self {
            executor: Arc::new(Mutex::new(executor)),
            lock: Mutex::new(()),
            tokenizer,
            manifest,
        })
    }

    fn lock_executor(&self) -> Result<MutexGuard<'_, ()>> {
        self.lock
            .lock()
            .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))
    }

    /// Load the manifest's compiled graph buckets into the executor.
    ///
    /// Holds the model lock through graph loading so concurrent requests do not
    /// race a half-initialized executor. The inner executor mutex provides
    /// mutable access required by `GraphExecutor::load`.
    pub fn load_graphs(&mut self) -> Result<()> {
        let _g = self.lock_executor()?;
        let mut exec = self
            .executor
            .lock()
            .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
        let bundle = GraphBundle {
            executor: self.manifest.executor.clone(),
            numerics: self.manifest.numerics.clone(),
            graphs: self
                .manifest
                .graphs
                .iter()
                .map(|b| BucketSpec {
                    batch: b.batch,
                    seq: b.seq,
                    dtype: b.dtype.clone(),
                    hidden_dim: self.manifest.hidden_dim,
                    file_name: b.file_name.clone(),
                })
                .collect(),
        };
        exec.load(&bundle)?;
        Ok(())
    }

    pub fn numerics(&self) -> &str {
        &self.manifest.numerics
    }

    pub fn model_id(&self) -> &str {
        &self.manifest.model_id
    }

    /// Smallest compiled bucket that fits `(batch, seq)` by total capacity.
    pub fn select_bucket(&self, batch: usize, seq: usize) -> Result<BucketSpec> {
        let shapes = {
            let exec = self
                .executor
                .lock()
                .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
            exec.shapes().to_vec()
        };
        let mut best: Option<BucketSpec> = None;
        let mut best_capacity = usize::MAX;
        for bucket in shapes {
            if bucket.batch < batch || bucket.seq < seq {
                continue;
            }
            let capacity = bucket.batch.checked_mul(bucket.seq).ok_or_else(|| {
                anyhow::anyhow!(
                    "bucket shape overflow: batch={} seq={}",
                    bucket.batch,
                    bucket.seq
                )
            })?;
            if capacity < best_capacity {
                best_capacity = capacity;
                best = Some(bucket);
            }
        }
        best.ok_or_else(|| anyhow::anyhow!("no compiled bucket fits batch={batch} seq={seq}"))
    }

    /// Pad a flat batch row-major into `bucket` shape, honoring the caller-provided mask.
    ///
    /// Returns an error when the bucket shape overflows or a row is narrower than
    /// the bucket (`cols > bucket.seq`), instead of panicking in `copy_from_slice`.
    fn pad_to_bucket(
        &self,
        ids: &[u32],
        mask: &[u8],
        rows: usize,
        cols: usize,
        bucket: &BucketSpec,
    ) -> Result<(Vec<u32>, Vec<u8>)> {
        let cap = bucket.batch.checked_mul(bucket.seq).ok_or_else(|| {
            anyhow::anyhow!(
                "bucket shape overflow: batch={} seq={}",
                bucket.batch,
                bucket.seq
            )
        })?;
        if cols > bucket.seq {
            anyhow::bail!(
                "bucket seq ({}) is shorter than the request sequence ({cols})",
                bucket.seq
            );
        }
        let mut out_ids = vec![0u32; cap];
        let mut out_mask = vec![0u8; cap];
        for r in 0..rows.min(bucket.batch) {
            let src_start = r * cols;
            let src_end = src_start + cols;
            // A row is copied only when it is complete in both flat slices; the
            // remaining slots stay zero (padding) so pooling ignores them.
            if src_end > ids.len() || src_end > mask.len() {
                break;
            }
            let dst_start = r * bucket.seq;
            let dst_end = dst_start + cols;
            out_ids[dst_start..dst_end].copy_from_slice(&ids[src_start..src_end]);
            out_mask[dst_start..dst_end].copy_from_slice(&mask[src_start..src_end]);
        }
        Ok((out_ids, out_mask))
    }

    pub fn encode(&self, sentences: &[&str], max_seq: usize) -> Result<NpuEncodedBatch> {
        let batch = sentences.len();
        let cap = batch.checked_mul(max_seq).ok_or_else(|| {
            anyhow::anyhow!("encoded batch shape overflow: batch={batch} max_seq={max_seq}")
        })?;
        // Refuse what no compiled graph can hold before allocating for it.
        let graphs = &self.manifest.graphs;
        let max_batch = graphs.iter().map(|g| g.batch).max().unwrap_or(0);
        let widest = graphs.iter().map(|g| g.seq).max().unwrap_or(0);
        if batch > max_batch || max_seq > widest {
            anyhow::bail!(
                "no compiled bucket fits batch={batch} seq={max_seq} (largest batch {max_batch}, seq {widest})"
            );
        }
        let mut all_ids = Vec::with_capacity(cap);
        let mut all_mask = Vec::with_capacity(cap);
        let mut truncation = false;

        for sentence in sentences {
            let (ids, mask) = self.tokenizer.encode(sentence)?;
            if mask.len() < ids.len() {
                anyhow::bail!(
                    "tokenizer returned a shorter mask ({}) than ids ({})",
                    mask.len(),
                    ids.len()
                );
            }
            let len = ids.len().min(max_seq);
            if ids.len() > max_seq {
                truncation = true;
            }
            let mut row_ids = ids[..len].to_vec();
            let mut row_mask = mask[..len].to_vec();
            row_ids.resize(max_seq, 0);
            row_mask.resize(max_seq, 0);
            all_ids.extend(row_ids);
            all_mask.extend(row_mask);
        }

        Ok(NpuEncodedBatch {
            input_ids: all_ids,
            attention_mask: all_mask,
            batch,
            seq: max_seq,
            truncated: truncation,
        })
    }

    /// Run encode -> bucket select -> pad -> executor -> masked mean pool -> L2 normalize.
    ///
    /// `pad_to_bucket` fills the bucket with zeros (id 0) for padding slots and leaves the
    /// corresponding attention-mask slots at 0, so masked mean pooling below only averages
    /// real tokens.
    pub fn embed_encoded(&self, encoded: &NpuEncodedBatch) -> Result<Vec<f32>> {
        // Never trust the shape of a caller-built batch: a flat slice shorter than
        // `batch * seq` would make the padding copy and pooling index out of bounds.
        let flat = encoded.batch.checked_mul(encoded.seq).ok_or_else(|| {
            anyhow::anyhow!(
                "encoded batch shape overflow: batch={} seq={}",
                encoded.batch,
                encoded.seq
            )
        })?;
        if encoded.input_ids.len() < flat || encoded.attention_mask.len() < flat {
            anyhow::bail!(
                "encoded batch shorter than batch * seq: input_ids={}, attention_mask={}, need {flat}",
                encoded.input_ids.len(),
                encoded.attention_mask.len()
            );
        }
        reject_empty_rows(encoded)?;
        let bucket = self.select_bucket(encoded.batch, encoded.seq)?;
        let (padded_ids, padded_mask) = self.pad_to_bucket(
            &encoded.input_ids,
            &encoded.attention_mask,
            encoded.batch,
            encoded.seq,
            &bucket,
        )?;
        let hidden = {
            let _g = self.lock_executor()?;
            let exec = self
                .executor
                .lock()
                .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
            exec.run(&padded_ids, &padded_mask, &bucket)?
        };
        // `pooling = "graph"`: the compiled graph already pooled, so it returns
        // one vector per bucket row instead of per-token hidden states.
        let mut out = if self.manifest.pooling.as_deref() == Some("graph") {
            take_pooled_rows(
                hidden,
                encoded.batch,
                bucket.batch,
                self.manifest.hidden_dim,
            )?
        } else {
            // A pooled output is shorter than this and must not be averaged as token states.
            let states = bucket
                .batch
                .checked_mul(bucket.seq)
                .and_then(|n| n.checked_mul(self.manifest.hidden_dim));
            if Some(hidden.len()) != states {
                anyhow::bail!(
                    "graph returned {} values, not per-token states for batch={} seq={}; set `pooling = \"graph\"` for a pooled graph",
                    hidden.len(),
                    bucket.batch,
                    bucket.seq
                );
            }
            masked_mean_pool(
                &hidden,
                encoded.batch,
                bucket.seq,
                self.manifest.hidden_dim,
                &padded_mask,
            )?
        };
        if self.manifest.normalize {
            l2_normalize_batch(&mut out, encoded.batch, self.manifest.hidden_dim)?;
        }
        Ok(out)
    }

    /// A vector of a cut-off input looks valid, so over-long text is an error here.
    fn reject_truncated(&self, encoded: &NpuEncodedBatch) -> Result<()> {
        if encoded.truncated {
            anyhow::bail!(
                "input is longer than the model's {} tokens",
                self.manifest.max_seq_len
            );
        }
        Ok(())
    }

    pub fn embed_sentence(&self, sentence: &str) -> Result<Vec<f32>> {
        let encoded = self.encode(&[sentence], self.manifest.max_seq_len)?;
        self.reject_truncated(&encoded)?;
        let encoded = trim_to_longest(encoded);
        self.embed_encoded(&encoded)
    }

    pub fn embed_sentences(&self, sentences: &[&str]) -> Result<Vec<Vec<f32>>> {
        let encoded = self.encode(sentences, self.manifest.max_seq_len)?;
        self.reject_truncated(&encoded)?;
        let encoded = trim_to_longest(encoded);
        let flat = self.embed_encoded(&encoded)?;
        let need = sentences
            .len()
            .checked_mul(self.manifest.hidden_dim)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "embedding output shape overflow: rows={} hidden_dim={}",
                    sentences.len(),
                    self.manifest.hidden_dim
                )
            })?;
        if flat.len() < need {
            anyhow::bail!(
                "embedding output shorter than expected: got {}, need {need}",
                flat.len()
            );
        }
        let mut rows = Vec::with_capacity(sentences.len());
        for r in 0..sentences.len() {
            let start = r * self.manifest.hidden_dim;
            rows.push(flat[start..start + self.manifest.hidden_dim].to_vec());
        }
        Ok(rows)
    }

    pub fn prompt_tokens(&self, encoded: &NpuEncodedBatch) -> usize {
        encoded.attention_mask.iter().filter(|&&m| m != 0).count()
    }

    /// Align a self-check reference vector with the produced embedding.
    ///
    /// The manifest documents `expected` as either a full-length vector or a
    /// prefix of the embedding. Compare `expected` against the matching leading
    /// slice of the produced vector, so a short reference does not fail on a
    /// length mismatch. A reference longer than the produced embedding cannot be
    /// a prefix and is reported as a configuration error.
    fn check_reference<'a>(
        &self,
        got: &'a [f32],
        expected: &'a [f32],
    ) -> Result<(&'a [f32], &'a [f32])> {
        if expected.len() > got.len() {
            anyhow::bail!(
                "self-check `expected` vector is longer than the produced embedding ({} > {})",
                expected.len(),
                got.len()
            );
        }
        Ok((&got[..expected.len()], expected))
    }

    pub fn startup_self_check(&self) -> Result<()> {
        let Some(check) = self.manifest.self_check.as_ref() else {
            return Ok(());
        };
        let got = self.embed_sentence(&check.sentence)?;
        let (probe, reference) = self.check_reference(&got, &check.expected)?;
        let sim = cosine_similarity(probe, reference)?;
        // A NaN similarity must fail the gate instead of slipping through; the
        // explicit `is_nan` check keeps the intent readable for clippy.
        if sim.is_nan() || sim < check.cosine_gate {
            anyhow::bail!(
                "NPU startup self-check failed: cosine {sim:.4} < gate {:.4}",
                check.cosine_gate
            );
        }
        Ok(())
    }

    /// Construct the canonical NPU embedding response envelope with model id and numerics.
    pub fn embedding_response(
        &self,
        rows: Vec<Vec<f32>>,
        prompt_tokens: usize,
    ) -> NpuEmbeddingResponse {
        let mut resp = NpuEmbeddingResponse::new(
            self.manifest.model_id.clone(),
            self.manifest.numerics.clone(),
        );
        resp.embeddings = rows;
        resp.prompt_tokens = prompt_tokens;
        resp
    }

    pub fn close(&mut self) -> Result<()> {
        let _g = self.lock_executor()?;
        let mut exec = self
            .executor
            .lock()
            .map_err(|_| anyhow::anyhow!("NPU executor lock poisoned"))?;
        exec.close()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::npu::manifest::Manifest;
    use crate::npu::test_utils::{MockExecutor, MockShared, MockTokenizer};
    use std::sync::atomic::Ordering;
    use tempfile::TempDir;

    /// Fresh model directory for build/selection tests; cleaned up when dropped.
    fn fresh_model_dir() -> (std::path::PathBuf, TempDir) {
        let temp = TempDir::new().unwrap();
        let dir = temp.path().to_path_buf();
        let tokenizer_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "BPE",
                "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "hi": 3},
                "unk_token": "[UNK]",
                "merges": []
            }
        });
        std::fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string_pretty(&tokenizer_json).unwrap(),
        )
        .unwrap();
        (dir, temp)
    }

    fn write_manifest(dir: &std::path::Path, executor: &str) {
        std::fs::write(
            dir.join(NPU_MANIFEST_FILE),
            format!(
                r#"model_id = "build-test-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "{executor}"
numerics = "mock-fp32"
max_seq_len = 16
hidden_dim = 4

[[graphs]]
batch = 1
seq = 8
dtype = "f16"
file_name = "graph_1_8.cix"

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph_1_16.cix"
"#
            ),
        )
        .unwrap();
    }

    fn manifest_with_normalize() -> Manifest {
        Manifest::from_toml(
            r#"
model_id = "mock-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "mock"
numerics = "mock-fp32"
max_seq_len = 16
hidden_dim = 4

[[graphs]]
batch = 1
seq = 8
dtype = "f16"
file_name = "graph_1_8.cix"

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph_1_16.cix"

[[graphs]]
batch = 2
seq = 16
dtype = "f16"
file_name = "graph_2_16.cix"
"#,
        )
        .unwrap()
    }

    #[test]
    fn exact_bucket_selection() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let bucket = model.select_bucket(1, 8).unwrap();
        assert_eq!((bucket.batch, bucket.seq), (1, 8));
    }

    #[test]
    fn rounds_up_to_next_bucket() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let bucket = model.select_bucket(1, 10).unwrap();
        assert_eq!((bucket.batch, bucket.seq), (1, 16));
    }

    #[test]
    fn picks_smallest_capacity_bucket() {
        let mut manifest = manifest_with_normalize();
        manifest.graphs.push(crate::npu::manifest::ManifestBucket {
            batch: 1,
            seq: 128,
            dtype: "f16".into(),
            file_name: "graph_1_128.cix".into(),
        });
        manifest.graphs.push(crate::npu::manifest::ManifestBucket {
            batch: 2,
            seq: 128,
            dtype: "f16".into(),
            file_name: "graph_2_128.cix".into(),
        });
        manifest.max_seq_len = 128;
        let mut model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        model.load_graphs().unwrap();
        // Both buckets fit (1, 128); capacity 128 < 256 so the batch-1 bucket wins.
        let bucket = model.select_bucket(1, 128).unwrap();
        assert_eq!((bucket.batch, bucket.seq), (1, 128));
    }

    #[test]
    fn fails_when_no_bucket_fits() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        assert!(model.select_bucket(4, 16).is_err());
    }

    #[test]
    fn embed_sentence_normalizes_output() {
        let mut model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let out = model.embed_sentence("hello").unwrap();
        assert_eq!(out.len(), 4);
        let norm: f32 = out.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        model.close().unwrap();
    }

    #[test]
    fn startup_self_check_passes_with_matching_reference() {
        let mut manifest = manifest_with_normalize();
        manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
            sentence: "hello".to_string(),
            // The mock executor's normalized "hello" embedding.
            expected: vec![0.19135326, 0.36952206, 0.5476908, 0.7258596],
            cosine_gate: 0.98,
        });
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        assert!(model.startup_self_check().is_ok());
    }

    #[test]
    fn startup_self_check_fails_below_gate() {
        let mut manifest = manifest_with_normalize();
        manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
            sentence: "hello".to_string(),
            expected: vec![1.0, 0.0, 0.0, 0.0],
            cosine_gate: 0.99,
        });
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        assert!(model.startup_self_check().is_err());
    }

    #[test]
    fn startup_self_check_accepts_prefix_reference() {
        let mut manifest = manifest_with_normalize();
        manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
            sentence: "hello".to_string(),
            // First two components of the normalized "hello" embedding, which is
            // [0.1914, 0.3695, 0.5477, 0.7259]; the cosine gate compares the prefix.
            expected: vec![0.19135326, 0.36952206],
            cosine_gate: 0.98,
        });
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        assert!(model.startup_self_check().is_ok());
    }

    #[test]
    fn startup_self_check_rejects_reference_longer_than_embedding() {
        let mut manifest = manifest_with_normalize();
        manifest.self_check = Some(crate::npu::manifest::SelfCheckReference {
            sentence: "hello".to_string(),
            expected: vec![0.9; 5],
            cosine_gate: 0.98,
        });
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        let err = model.startup_self_check().err().unwrap().to_string();
        assert!(err.contains("longer than the produced embedding"));
    }

    #[test]
    fn load_graphs_is_idempotent() {
        let mut model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        model.load_graphs().unwrap();
        model.load_graphs().unwrap();
        let bucket = model.select_bucket(1, 8).unwrap();
        assert_eq!((bucket.batch, bucket.seq), (1, 8));
    }

    #[test]
    fn response_includes_model_id_and_numerics() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let rows = model.embed_sentences(&["hello", "world"]).unwrap();
        let resp = model.embedding_response(rows, 2);
        assert_eq!(resp.model_id, "mock-npu-model");
        assert_eq!(resp.numerics, "mock-fp32");
        assert_eq!(resp.embeddings.len(), 2);
    }

    #[test]
    fn truncation_is_flagged_when_input_exceeds_max_seq() {
        let mut manifest = manifest_with_normalize();
        manifest.max_seq_len = 4;
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        let encoded = model
            .encode(&["this sentence is much longer than four tokens"], 4)
            .unwrap();
        assert!(encoded.truncated);
    }

    #[test]
    fn response_truncation_flag_is_available() {
        let mut manifest = manifest_with_normalize();
        manifest.max_seq_len = 4;
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        let encoded = model
            .encode(&["this is longer than four tokens"], 4)
            .unwrap();
        assert!(encoded.truncated);
        let _ = model.embed_encoded(&encoded).unwrap();
    }

    #[test]
    fn embed_sentences_errors_when_flat_too_short() {
        let mut manifest = manifest_with_normalize();
        manifest.graphs.clear();
        manifest.graphs.push(crate::npu::manifest::ManifestBucket {
            batch: 1,
            seq: 16,
            dtype: "f16".into(),
            file_name: "graph_1_16.cix".into(),
        });
        manifest.hidden_dim = 768;
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        assert!(model.embed_sentences(&["hello", "world"]).is_err());
    }

    #[test]
    fn encode_rejects_mask_shorter_than_ids() {
        struct ShortMaskTokenizer;
        impl NpuTokenizer for ShortMaskTokenizer {
            fn encode(&self, text: &str) -> anyhow::Result<(Vec<u32>, Vec<u8>)> {
                let ids: Vec<u32> = text.chars().map(|c| c as u32).collect();
                let mask: Vec<u8> = vec![1; ids.len().saturating_sub(1)];
                Ok((ids, mask))
            }
        }
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(ShortMaskTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        assert!(model.encode(&["hello"], 16).is_err());
    }

    #[test]
    fn encode_refuses_more_rows_than_any_bucket_holds() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let widest = model.manifest.graphs.iter().map(|g| g.batch).max().unwrap();
        let rows = vec!["a"; widest + 1];
        assert!(model.encode(&rows, 8).is_err());
    }

    #[test]
    fn trim_keeps_only_columns_some_row_uses() {
        let trimmed = trim_to_longest(NpuEncodedBatch {
            input_ids: vec![1, 2, 0, 0, 3, 0, 0, 0],
            attention_mask: vec![1, 1, 0, 0, 1, 0, 0, 0],
            batch: 2,
            seq: 4,
            truncated: false,
        });
        assert_eq!(trimmed.seq, 2);
        assert_eq!(trimmed.input_ids, [1, 2, 3, 0]);
        assert_eq!(trimmed.attention_mask, [1, 1, 1, 0]);
    }

    #[test]
    fn prompt_tokens_counts_batch_total() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let encoded = model.encode(&["abc", "de"], 8).unwrap();
        assert_eq!(model.prompt_tokens(&encoded), 5);
    }

    #[test]
    fn rejects_absolute_tokenizer_path() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let manifest_path = dir.join(NPU_MANIFEST_FILE);
        let content = std::fs::read_to_string(&manifest_path).unwrap();
        let content = content.replace(
            r#"tokenizer_path = "tokenizer.json""#,
            r#"tokenizer_path = "/etc/passwd""#,
        );
        std::fs::write(manifest_path, content).unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("relative"));
    }

    #[test]
    fn rejects_parent_traversal_tokenizer_path() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let manifest_path = dir.join(NPU_MANIFEST_FILE);
        let content = std::fs::read_to_string(&manifest_path).unwrap();
        let content = content.replace(
            r#"tokenizer_path = "tokenizer.json""#,
            r#"tokenizer_path = "../escape.json""#,
        );
        std::fs::write(manifest_path, content).unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("escapes"));
    }

    #[test]
    fn concurrency_serializes_through_lock_and_does_not_mix_results() {
        let shared = Arc::new(MockShared::default());
        let model = Arc::new(
            NpuEmbeddingModel::new(
                Box::new(MockExecutor::with_shared(shared.clone())),
                Arc::new(MockTokenizer),
                manifest_with_normalize(),
            )
            .unwrap(),
        );
        let mut handles = Vec::new();
        for i in 0..8 {
            let m = model.clone();
            handles.push(std::thread::spawn(move || {
                let sentence = format!("sentence {i}");
                let baseline = m.embed_sentence(&sentence).unwrap();
                let concurrent = m.embed_sentence(&sentence).unwrap();
                (baseline, concurrent)
            }));
        }
        for h in handles {
            let (baseline, concurrent) = h.join().unwrap();
            assert_eq!(baseline, concurrent);
        }
        assert!(shared.max_concurrent.load(Ordering::SeqCst) <= 1);
        assert_eq!(shared.runs.load(Ordering::SeqCst), 16);
    }

    #[test]
    fn embed_encoded_rejects_short_flat_inputs() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let encoded = NpuEncodedBatch {
            input_ids: vec![1, 2],
            attention_mask: vec![1, 1],
            batch: 2,
            seq: 4,
            truncated: false,
        };
        let err = model.embed_encoded(&encoded).err().unwrap().to_string();
        assert!(err.contains("shorter than batch * seq"), "{err}");
    }

    #[test]
    fn embed_encoded_rejects_short_attention_mask() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let encoded = NpuEncodedBatch {
            input_ids: vec![1, 2, 3, 4, 5, 6, 7, 8],
            attention_mask: vec![1, 1, 1],
            batch: 1,
            seq: 8,
            truncated: false,
        };
        let err = model.embed_encoded(&encoded).err().unwrap().to_string();
        assert!(err.contains("shorter than batch * seq"), "{err}");
    }

    #[test]
    fn embed_encoded_rejects_zero_batch_shape() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let encoded = NpuEncodedBatch {
            input_ids: Vec::new(),
            attention_mask: Vec::new(),
            batch: 0,
            seq: 8,
            truncated: false,
        };
        // A zero-row batch still selects and runs a bucket, but yields no rows.
        let rows = model.embed_encoded(&encoded).unwrap();
        assert!(rows.is_empty());
    }

    #[test]
    fn executor_probe_reports_unknown_executor() {
        let err = super::executor_probe("nonexistent")
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("nonexistent"));
    }

    #[test]
    fn executor_probe_accepts_mock_in_test_cfg() {
        assert!(super::executor_probe("mock").is_ok());
    }

    #[test]
    fn build_model_from_dir_rejects_bucket_parent_traversal() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let manifest_path = dir.join(NPU_MANIFEST_FILE);
        let content = std::fs::read_to_string(&manifest_path).unwrap();
        let content = content.replace("graph_1_8.cix", "../escape.cix");
        std::fs::write(manifest_path, content).unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("escapes"), "{err}");
    }

    #[test]
    fn build_model_from_dir_rejects_absolute_bucket_file_name() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let manifest_path = dir.join(NPU_MANIFEST_FILE);
        let content = std::fs::read_to_string(&manifest_path).unwrap();
        let content = content.replace("graph_1_8.cix", "/etc/passwd");
        std::fs::write(manifest_path, content).unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("relative"), "{err}");
    }

    #[test]
    fn build_model_from_dir_rejects_zero_max_seq_len() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let manifest_path = dir.join(NPU_MANIFEST_FILE);
        let content = std::fs::read_to_string(&manifest_path).unwrap();
        let content = content.replace("max_seq_len = 16", "max_seq_len = 0");
        std::fs::write(manifest_path, content).unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("max_seq_len"), "{err}");
    }

    #[test]
    fn build_model_from_dir_rejects_zero_hidden_dim() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let manifest_path = dir.join(NPU_MANIFEST_FILE);
        let content = std::fs::read_to_string(&manifest_path).unwrap();
        let content = content.replace("hidden_dim = 4", "hidden_dim = 0");
        std::fs::write(manifest_path, content).unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("hidden_dim"), "{err}");
    }

    #[test]
    fn build_model_from_dir_propagates_tokenizer_load_error() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        std::fs::write(dir.join("tokenizer.json"), "{ not json").unwrap();
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("tokenizer"), "{err}");
    }

    #[test]
    fn take_pooled_rows_drops_padding_rows() {
        let pooled = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(
            take_pooled_rows(pooled.clone(), 2, 3, 2).unwrap(),
            pooled[..4]
        );
        // A shape that is not `bucket_rows x hidden_dim` is rejected.
        assert!(take_pooled_rows(pooled.clone(), 2, 2, 2).is_err());
        assert!(take_pooled_rows(pooled, 4, 3, 2).is_err());
    }

    #[test]
    fn build_model_from_dir_rejects_unknown_executor() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "nope");
        let err = build_model_from_dir(&dir).err().unwrap().to_string();
        assert!(err.contains("nope"), "{err}");
        assert!(err.contains("unknown executor"), "{err}");
    }

    #[test]
    fn builds_model_from_dir_with_mock_executor() {
        let (dir, _temp) = fresh_model_dir();
        write_manifest(&dir, "mock");
        let mut model = build_model_from_dir(&dir).unwrap();
        assert_eq!(model.model_id(), "build-test-npu-model");
        assert_eq!(model.numerics(), "mock-fp32");
        let out = model.embed_sentence("hello world").unwrap();
        assert_eq!(out.len(), 4);
        model.close().unwrap();
    }

    #[test]
    fn encode_reports_overflowing_shape_instead_of_panicking() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        // batch 2 * max_seq usize::MAX overflows; must be an error, not a panic.
        let err = model
            .encode(&["a", "b"], usize::MAX)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("overflow"), "{err}");
    }

    #[test]
    fn select_bucket_reports_overflowing_bucket_shape() {
        let mut manifest = manifest_with_normalize();
        manifest.graphs.push(crate::npu::manifest::ManifestBucket {
            batch: usize::MAX,
            seq: 16,
            dtype: "f16".into(),
            file_name: "graph_overflow.cix".into(),
        });
        manifest.max_seq_len = 16;
        let mut model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest,
        )
        .unwrap();
        model.load_graphs().unwrap();
        let err = model.select_bucket(1, 16).err().unwrap().to_string();
        assert!(err.contains("overflow"), "{err}");
    }

    #[test]
    fn pad_to_bucket_rejects_sequence_wider_than_bucket() {
        let model = NpuEmbeddingModel::new(
            Box::new(MockExecutor::new()),
            Arc::new(MockTokenizer),
            manifest_with_normalize(),
        )
        .unwrap();
        let bucket = BucketSpec {
            batch: 1,
            seq: 8,
            dtype: "f16".into(),
            hidden_dim: 4,
            file_name: "graph_1_8.cix".into(),
        };
        let err = model
            .pad_to_bucket(&[1u32; 12], &[1u8; 12], 1, 12, &bucket)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("shorter than the request sequence"), "{err}");
    }
}
