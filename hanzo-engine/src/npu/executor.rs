use serde::{Deserialize, Serialize};

/// A compiled execution bucket from an NPU executor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BucketSpec {
    pub batch: usize,
    pub seq: usize,
    pub dtype: String,
    /// Hidden dimension of the compiled graph.
    pub hidden_dim: usize,
    /// Graph file name inside the model directory.
    pub file_name: String,
}

/// Metadata for a compiled graph bundle shipped with an NPU model directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphBundle {
    pub executor: String,
    pub numerics: String,
    pub graphs: Vec<BucketSpec>,
}

/// Lightweight capability probe. Must be cheap, side-effect free, and safe to call repeatedly.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeStatus {
    Available,
    Unavailable(String),
}

impl ProbeStatus {
    pub fn is_available(&self) -> bool {
        matches!(self, Self::Available)
    }
}

/// A low-level compiled graph executor for a single NPU backend.
pub trait GraphExecutor: Send + Sync {
    /// Canonical executor kind name used in manifests (e.g. `cix-zhouyi`).
    fn name(&self) -> &'static str;

    /// Execution tier/level mirrored conceptually from mnemos-embedkit adapters.
    fn tier(&self) -> &'static str;

    /// Cheap, side-effect-free probe.
    fn probe(&self) -> ProbeStatus;

    /// True if concurrent `run` calls are safe without an external lock.
    fn is_reentrant(&self) -> bool;

    /// Optional warmup before serving requests.
    fn warmup(&self) -> anyhow::Result<()> {
        Ok(())
    }

    /// Load all compiled graphs from the provided bundle.
    fn load(&mut self, bundle: &GraphBundle) -> anyhow::Result<()>;

    /// Point the executor at the model directory that holds its compiled graph files.
    ///
    /// Executors that resolve graph files relative to a model directory (for example
    /// `cix-zhouyi`) override this so `run` does not fall back to the process cwd.
    fn set_model_dir(&mut self, _dir: &std::path::Path) {}

    /// Compiled buckets available after `load`.
    fn shapes(&self) -> &[BucketSpec];

    /// Run one batched forward pass and return `[batch, seq, hidden]` last hidden states.
    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> anyhow::Result<Vec<f32>>;

    /// Close/relinquish any runtime context.
    fn close(&mut self) -> anyhow::Result<()>;
}
