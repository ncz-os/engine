use std::path::Path;

use serde::{Deserialize, Serialize};

/// Canonical numerics fingerprint class identifier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericsFingerprint(String);

impl NumericsFingerprint {
    pub fn new(raw: impl Into<String>) -> Self {
        Self(raw.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for NumericsFingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ManifestBucket {
    pub batch: usize,
    pub seq: usize,
    pub dtype: String,
    pub file_name: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SelfCheckReference {
    pub sentence: String,
    /// Expected normalized vector, either full-length or a prefix.
    pub expected: Vec<f32>,
    #[serde(default = "default_cosine_gate")]
    pub cosine_gate: f64,
}

fn default_cosine_gate() -> f64 {
    0.98
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub model_id: String,
    pub tokenizer_path: String,
    #[serde(default)]
    pub pooling: Option<String>,
    /// L2-normalize outputs. Defaults to true because the documented embedding path is normalized.
    #[serde(default = "default_normalize")]
    pub normalize: bool,
    pub executor: String,
    pub numerics: String,
    pub graphs: Vec<ManifestBucket>,
    #[serde(default)]
    pub self_check: Option<SelfCheckReference>,
    /// Hidden dimension used by the pooling/normalization path and NPU executors.
    pub hidden_dim: usize,
    /// Default max sequence length used when a request does not specify one.
    #[serde(default = "default_max_seq_len")]
    pub max_seq_len: usize,
}

fn default_normalize() -> bool {
    true
}

fn default_max_seq_len() -> usize {
    512
}

/// A compiled graph file name must be a plain relative path inside the model
/// directory; absolute paths and `..` traversal escape the model directory.
fn validate_relative_file_name(file_name: &str) -> anyhow::Result<()> {
    let path = Path::new(file_name);
    if path.is_absolute() {
        anyhow::bail!("bucket `file_name` must be relative: {file_name}");
    }
    if !path.components().all(|c| {
        matches!(
            c,
            std::path::Component::Normal(_) | std::path::Component::CurDir
        )
    }) {
        anyhow::bail!("bucket `file_name` escapes the model directory: {file_name}");
    }
    Ok(())
}

/// Largest sequence length or hidden width a manifest may declare.
const MAX_DIM: usize = 65_536;
/// Largest compiled batch a manifest may declare.
const MAX_BATCH: usize = 1_024;
/// Largest number of compiled graphs in one manifest.
const MAX_GRAPHS: usize = 64;
/// Largest manifest file read.
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;

impl Manifest {
    pub fn parse(path: &Path) -> anyhow::Result<Self> {
        let len = std::fs::metadata(path)?.len();
        if len > MAX_MANIFEST_BYTES {
            anyhow::bail!("manifest is {len} bytes; the limit is {MAX_MANIFEST_BYTES}");
        }
        let raw = std::fs::read_to_string(path)?;
        let parsed: Self = toml::from_str(&raw)?;
        parsed.validate()?;
        Ok(parsed)
    }

    pub fn from_toml(raw: &str) -> anyhow::Result<Self> {
        let parsed: Self = toml::from_str(raw)?;
        parsed.validate()?;
        Ok(parsed)
    }

    fn validate(&self) -> anyhow::Result<()> {
        if self.model_id.trim().is_empty() {
            anyhow::bail!("manifest `model_id` is required");
        }
        if self.tokenizer_path.trim().is_empty() {
            anyhow::bail!("manifest `tokenizer_path` is required");
        }
        if self.executor.trim().is_empty() {
            anyhow::bail!("manifest `executor` is required");
        }
        if self.numerics.trim().is_empty() {
            anyhow::bail!("manifest `numerics` fingerprint is required");
        }
        if self.graphs.is_empty() {
            anyhow::bail!("manifest must declare at least one compiled graph bucket");
        }
        if self.graphs.len() > MAX_GRAPHS {
            anyhow::bail!("manifest declares more than {MAX_GRAPHS} graphs");
        }
        if !matches!(self.pooling.as_deref(), None | Some("graph" | "mean")) {
            anyhow::bail!("manifest `pooling` must be \"graph\" or \"mean\"");
        }
        if self.hidden_dim == 0 {
            anyhow::bail!("manifest `hidden_dim` must be > 0");
        }
        if self.max_seq_len == 0 {
            anyhow::bail!("manifest `max_seq_len` must be > 0");
        }
        if self.hidden_dim > MAX_DIM || self.max_seq_len > MAX_DIM {
            anyhow::bail!("manifest `hidden_dim` and `max_seq_len` must be <= {MAX_DIM}");
        }
        let mut max_bucket_seq = 0;
        for bucket in &self.graphs {
            // Bounded so that a bad manifest is an error, not an oversized allocation.
            if bucket.batch > MAX_BATCH || bucket.seq > MAX_DIM {
                anyhow::bail!("bucket batch must be <= {MAX_BATCH} and seq <= {MAX_DIM}");
            }
            if bucket.batch == 0 {
                anyhow::bail!("bucket batch must be > 0");
            }
            if bucket.seq == 0 {
                anyhow::bail!("bucket seq must be > 0");
            }
            if bucket.dtype.trim().is_empty() {
                anyhow::bail!("bucket `dtype` is required");
            }
            if bucket.file_name.trim().is_empty() {
                anyhow::bail!("bucket `file_name` is required");
            }
            validate_relative_file_name(&bucket.file_name)?;
            max_bucket_seq = max_bucket_seq.max(bucket.seq);
        }
        if self.max_seq_len > max_bucket_seq {
            anyhow::bail!(
                "manifest `max_seq_len` ({}) exceeds the largest compiled seq bucket ({max_bucket_seq})",
                self.max_seq_len
            );
        }
        if let Some(check) = &self.self_check {
            if check.sentence.trim().is_empty() {
                anyhow::bail!("self-check `sentence` is required");
            }
            if check.expected.is_empty() {
                anyhow::bail!("self-check `expected` vector is required");
            }
            if !(check.cosine_gate > 0.0 && check.cosine_gate <= 1.0) {
                anyhow::bail!(
                    "self-check `cosine_gate` must be in (0, 1], got {}",
                    check.cosine_gate
                );
            }
        }
        Ok(())
    }

    pub fn numerics_fingerprint(&self) -> NumericsFingerprint {
        NumericsFingerprint::new(self.numerics.clone())
    }

    pub fn default_cosine_gate(&self) -> f64 {
        self.self_check
            .as_ref()
            .map(|c| c.cosine_gate)
            .unwrap_or(0.98)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_manifest() {
        let raw = r#"
model_id = "test-npu-model"
tokenizer_path = "tokenizer.json"
normalize = true
executor = "cix-zhouyi"
numerics = "cix-zhouyi-v3-w8a8"
max_seq_len = 512
hidden_dim = 768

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
"#;
        let manifest = Manifest::from_toml(raw).unwrap();
        assert_eq!(manifest.model_id, "test-npu-model");
        assert_eq!(manifest.graphs.len(), 2);
        assert_eq!(manifest.max_seq_len, 512);
        assert_eq!(manifest.hidden_dim, 768);
    }

    #[test]
    fn rejects_missing_fields() {
        let raw = r#"
model_id = ""
"#;
        assert!(Manifest::from_toml(raw).is_err());
    }

    #[test]
    fn rejects_empty_graphs() {
        let raw = r#"
model_id = "test"
tokenizer_path = "tokenizer.json"
executor = "cix-zhouyi"
numerics = "fp32"
hidden_dim = 4
graphs = []
"#;
        assert!(Manifest::from_toml(raw).is_err());
    }

    #[test]
    fn rejects_invalid_cosine_gate() {
        let raw = r#"
model_id = "test"
tokenizer_path = "tokenizer.json"
executor = "cix-zhouyi"
numerics = "fp32"
hidden_dim = 4
max_seq_len = 16

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph.cix"

[self_check]
sentence = "hello"
expected = [1.0]
cosine_gate = 1.5
"#;
        assert!(Manifest::from_toml(raw).is_err());
    }

    #[test]
    fn rejects_max_seq_larger_than_largest_bucket() {
        let raw = r#"
model_id = "test"
tokenizer_path = "tokenizer.json"
executor = "cix-zhouyi"
numerics = "fp32"
hidden_dim = 4
max_seq_len = 32

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph.cix"
"#;
        assert!(Manifest::from_toml(raw).is_err());
    }

    #[test]
    fn rejects_zero_max_seq_len() {
        let raw = r#"
model_id = "test"
tokenizer_path = "tokenizer.json"
executor = "cix-zhouyi"
numerics = "fp32"
hidden_dim = 4
max_seq_len = 0

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "graph.cix"
"#;
        let err = Manifest::from_toml(raw).err().unwrap().to_string();
        assert!(err.contains("max_seq_len"));
    }

    #[test]
    fn rejects_absolute_bucket_file_name() {
        let raw = r#"
model_id = "test"
tokenizer_path = "tokenizer.json"
executor = "cix-zhouyi"
numerics = "fp32"
hidden_dim = 4
max_seq_len = 16

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "/etc/passwd"
"#;
        let err = Manifest::from_toml(raw).err().unwrap().to_string();
        assert!(err.contains("relative"));
    }

    #[test]
    fn rejects_parent_traversal_bucket_file_name() {
        let raw = r#"
model_id = "test"
tokenizer_path = "tokenizer.json"
executor = "cix-zhouyi"
numerics = "fp32"
hidden_dim = 4
max_seq_len = 16

[[graphs]]
batch = 1
seq = 16
dtype = "f16"
file_name = "../escape.cix"
"#;
        let err = Manifest::from_toml(raw).err().unwrap().to_string();
        assert!(err.contains("escapes"));
    }
}
