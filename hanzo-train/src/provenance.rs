//! Measured checkpoint identity, canonical training provenance receipts, and
//! optional FIPS 204 ML-DSA-65 chain-ready attestations.
//!
//! Every saved checkpoint emits `provenance_receipt.json` alongside the adapter
//! weights. Base-model digests are always measured from the actual bytes of the
//! loaded safetensors/GGUF shards and canonical metadata files (fail-closed,
//! never trusting filenames or declared strings) using the exact same canonical
//! folding rule as `hanzo-engine`'s `/v1/learning/identity`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use chrono::{SecondsFormat, Utc};
use hanzo_ml::{DType, Device};
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, MlDsa65, Seed, Signature, SigningKey, VerifyingKey,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::LoraConfig;

/// Canonical schema version for emitted training provenance receipts.
pub const PROVENANCE_RECEIPT_SCHEMA: &str = "hanzo.train.provenance_receipt/v1";

/// Filename written alongside `adapter_model.safetensors` and `adapter_config.json`.
pub const PROVENANCE_RECEIPT_FILENAME: &str = "provenance_receipt.json";

/// Domain separator for `receipt_sha256` canonical hashing.
const RECEIPT_HASH_DOMAIN: &[u8] = b"HANZO_TRAIN_PROVENANCE_RECEIPT_HASH_V1";

/// Domain separator for FIPS 204 ML-DSA-65 attestation signatures.
pub const MLDSA65_ATTESTATION_DOMAIN: &str = "HANZO_TRAIN_PROVENANCE_RECEIPT_V1";

/// FIPS 204 ML-DSA-65 public key size in bytes.
pub const MLDSA65_PUBLIC_KEY_BYTES: usize = 1952;

/// FIPS 204 ML-DSA-65 signature size in bytes.
pub const MLDSA65_SIGNATURE_BYTES: usize = 3309;

/// Canonical metadata filenames folded alongside weight shards, matching
/// `hanzo-engine/src/models/zen7_adapters.rs::CANONICAL_META_FILES`.
pub const CANONICAL_META_FILES: &[&str] = &["config.json", "tokenizer.json", "tokenizer_config.json"];

/// Compile-time engine git commit SHA captured by `build.rs`.
pub const ENGINE_COMMIT: &str = match option_env!("HANZO_ENGINE_BUILD_GIT_SHA") {
    Some(v) => v,
    None => "unknown",
};

/// Compile-time engine dirty-tree flag captured by `build.rs`.
pub const ENGINE_GIT_DIRTY: &str = match option_env!("HANZO_ENGINE_BUILD_GIT_DIRTY") {
    Some(v) => v,
    None => "unknown",
};

const STREAM_CHUNK_BYTES: usize = 1024 * 1024;

/// Returns true iff `s` is a valid 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Stream a regular file through SHA-256 and return its 64-character lowercase hex digest.
///
/// Fails closed if `path` does not exist or is not a regular file.
pub fn sha256_file_streaming(path: impl AsRef<Path>) -> Result<String> {
    let path = path.as_ref();
    let meta = fs::metadata(path)
        .with_context(|| format!("failed to stat `{}` for SHA-256 measurement", path.display()))?;
    ensure!(
        meta.is_file(),
        "refusing to hash non-regular path `{}`",
        path.display()
    );
    let mut file = File::open(path)
        .with_context(|| format!("failed to open `{}` for SHA-256 measurement", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Canonical base-checkpoint digest fold, byte-for-byte identical to
/// `hanzo-engine/src/models/zen7_adapters.rs::fold_canonical` and
/// `/v1/learning/identity`'s `base_model_sha256`.
pub fn fold_canonical(files: &[(String, String)]) -> String {
    let mut sorted: Vec<&(String, String)> = files.iter().collect();
    sorted.sort();
    let mut outer = Sha256::new();
    for (name, digest) in sorted {
        outer.update(name.as_bytes());
        outer.update(b"\0");
        outer.update(digest.as_bytes());
        outer.update(b"\n");
    }
    hex::encode(outer.finalize())
}

fn is_weight_filename(name: &str) -> bool {
    (name.ends_with(".safetensors") && name != "adapters.safetensors") || name.ends_with(".gguf")
}

/// Measure `base_model_sha256` from the exact files a loader opened.
///
/// Fail-closed invariants:
/// - Every path must be an existing regular file.
/// - At least one weight shard (`.safetensors` or `.gguf`) must be present.
/// - Every file's actual bytes are hashed (never trusting filenames or declared strings).
pub fn measure_base_files(files: &[PathBuf]) -> Result<String> {
    ensure!(
        !files.is_empty(),
        "cannot measure base_model_sha256 from an empty file list (fail-closed)"
    );

    let mut unique: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut has_weight_file = false;

    for path in files {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow::anyhow!("invalid non-UTF8 filename `{}`", path.display()))?;
        if is_weight_filename(name) {
            has_weight_file = true;
        }
        if let Some(prev) = unique.insert(name.to_string(), path.clone()) {
            if prev != *path {
                bail!(
                    "conflicting duplicate canonical filename `{name}`: `{}` vs `{}`",
                    prev.display(),
                    path.display()
                );
            }
        }
    }

    ensure!(
        has_weight_file,
        "base_model_sha256 measurement requires at least one .safetensors or .gguf weight shard (fail-closed)"
    );

    let mut named_digests = Vec::with_capacity(unique.len());
    for (name, path) in unique {
        let digest = sha256_file_streaming(&path)?;
        named_digests.push((name, digest));
    }
    Ok(fold_canonical(&named_digests))
}

/// Measure `base_model_sha256` over a local checkpoint directory containing weight shards
/// (`*.safetensors` excluding `adapters.safetensors`, `*.gguf`) and canonical metadata files
/// (`config.json`, `tokenizer.json`, `tokenizer_config.json`).
pub fn measure_checkpoint_dir(dir: impl AsRef<Path>) -> Result<String> {
    let dir = dir.as_ref();
    ensure!(
        dir.is_dir(),
        "checkpoint directory `{}` does not exist",
        dir.display()
    );
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name.contains(".bak") {
            continue;
        }
        if is_weight_filename(name) || CANONICAL_META_FILES.contains(&name) {
            paths.push(path);
        }
    }
    measure_base_files(&paths)
}

/// Execution hardware summary recorded inside a [`TrainingProvenanceReceipt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct HardwareFingerprint {
    pub arch: String,
    pub os: String,
    pub device: String,
    pub dtype: String,
    pub cpu_threads: usize,
    pub hostname: String,
}

impl HardwareFingerprint {
    pub fn detect(device: &Device, dtype: DType) -> Self {
        let device_str = match device {
            Device::Cpu => "cpu".to_string(),
            Device::Cuda(_) => "cuda".to_string(),
            Device::Metal(_) => "metal".to_string(),
            #[cfg(feature = "rocm")]
            Device::Rocm(_) => "rocm".to_string(),
            #[cfg(feature = "vulkan")]
            Device::Vulkan(_) => "vulkan".to_string(),
        };
        let cpu_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let hostname = std::env::var("HOSTNAME")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                fs::read_to_string("/etc/hostname")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or_else(|| "unknown".to_string());
        Self {
            arch: std::env::consts::ARCH.to_string(),
            os: std::env::consts::OS.to_string(),
            device: device_str,
            dtype: format!("{dtype:?}"),
            cpu_threads,
            hostname,
        }
    }
}

/// Optional post-quantum FIPS 204 ML-DSA-65 chain-ready attestation envelope
/// binding a training receipt to a provider signing key and optional chain ID.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct MlDsa65Attestation {
    pub algorithm: String,
    pub domain: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chain_id: Option<u64>,
    pub signer_pubkey_hex: String,
    pub signature_hex: String,
}

fn attestation_signing_payload(receipt_sha256: &str, chain_id: Option<u64>) -> Vec<u8> {
    let mut out = Vec::with_capacity(MLDSA65_ATTESTATION_DOMAIN.len() + 1 + 64 + 9);
    out.extend_from_slice(MLDSA65_ATTESTATION_DOMAIN.as_bytes());
    out.push(0);
    out.extend_from_slice(receipt_sha256.as_bytes());
    match chain_id {
        Some(id) => {
            out.push(1);
            out.extend_from_slice(&id.to_be_bytes());
        }
        None => out.push(0),
    }
    out
}

/// Canonical provenance receipt emitted alongside every saved `hanzo-train` checkpoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "utoipa", derive(utoipa::ToSchema))]
pub struct TrainingProvenanceReceipt {
    pub schema: String,
    pub base_model_sha256: String,
    pub adapter_sha256: String,
    pub adapter_config_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset_sha256: Option<String>,
    pub engine_commit: String,
    pub engine_version: String,
    pub steps: usize,
    pub loss_curve: Vec<f32>,
    pub trainable_params: usize,
    pub lora_config: LoraConfig,
    pub hardware: HardwareFingerprint,
    pub timestamp_utc: String,
    pub receipt_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attestation: Option<MlDsa65Attestation>,
}

/// Inputs required to construct a [`TrainingProvenanceReceipt`].
#[derive(Clone, Debug)]
pub struct ProvenanceReceiptInput {
    pub base_model_sha256: String,
    pub adapter_sha256: String,
    pub adapter_config_sha256: String,
    pub dataset_sha256: Option<String>,
    pub steps: usize,
    pub loss_curve: Vec<f32>,
    pub trainable_params: usize,
    pub lora_config: LoraConfig,
    pub hardware: HardwareFingerprint,
}

fn push_len_prefixed(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn normalize_sha256(field: &str, value: &str) -> Result<String> {
    let lower = value.trim().to_ascii_lowercase();
    ensure!(
        is_valid_sha256_hex(&lower),
        "invalid {field}: expected 64 lowercase hex characters, got `{value}`"
    );
    Ok(lower)
}

impl TrainingProvenanceReceipt {
    /// Construct a canonical, integrity-hashed provenance receipt. Fails closed on
    /// invalid/missing digests or non-finite loss values.
    pub fn build(input: ProvenanceReceiptInput) -> Result<Self> {
        let base_model_sha256 = normalize_sha256("base_model_sha256", &input.base_model_sha256)?;
        let adapter_sha256 = normalize_sha256("adapter_sha256", &input.adapter_sha256)?;
        let adapter_config_sha256 =
            normalize_sha256("adapter_config_sha256", &input.adapter_config_sha256)?;
        let dataset_sha256 = match input.dataset_sha256 {
            Some(ref d) => Some(normalize_sha256("dataset_sha256", d)?),
            None => None,
        };
        for (i, &loss) in input.loss_curve.iter().enumerate() {
            ensure!(
                loss.is_finite(),
                "non-finite loss value at loss_curve[{i}]: {loss}"
            );
        }

        let mut receipt = Self {
            schema: PROVENANCE_RECEIPT_SCHEMA.to_string(),
            base_model_sha256,
            adapter_sha256,
            adapter_config_sha256,
            dataset_sha256,
            engine_commit: ENGINE_COMMIT.to_string(),
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            steps: input.steps,
            loss_curve: input.loss_curve,
            trainable_params: input.trainable_params,
            lora_config: input.lora_config,
            hardware: input.hardware,
            timestamp_utc: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
            receipt_sha256: String::new(),
            attestation: None,
        };
        receipt.receipt_sha256 = receipt.compute_receipt_sha256()?;
        Ok(receipt)
    }

    /// Deterministically compute `receipt_sha256` over every provenance field
    /// (excluding `receipt_sha256` itself and the detached `attestation` envelope).
    pub fn compute_receipt_sha256(&self) -> Result<String> {
        let mut h = Sha256::new();
        push_len_prefixed(&mut h, RECEIPT_HASH_DOMAIN);
        push_len_prefixed(&mut h, self.schema.as_bytes());
        push_len_prefixed(&mut h, self.base_model_sha256.as_bytes());
        push_len_prefixed(&mut h, self.adapter_sha256.as_bytes());
        push_len_prefixed(&mut h, self.adapter_config_sha256.as_bytes());
        match &self.dataset_sha256 {
            Some(ds) => {
                h.update([1u8]);
                push_len_prefixed(&mut h, ds.as_bytes());
            }
            None => h.update([0u8]),
        }
        push_len_prefixed(&mut h, self.engine_commit.as_bytes());
        push_len_prefixed(&mut h, self.engine_version.as_bytes());
        h.update((self.steps as u64).to_be_bytes());
        h.update((self.loss_curve.len() as u64).to_be_bytes());
        for &loss in &self.loss_curve {
            ensure!(loss.is_finite(), "non-finite loss value in loss_curve");
            // Normalize -0.0 to +0.0 for canonical bit representation.
            let norm = if loss == 0.0 { 0.0f32 } else { loss };
            h.update(norm.to_bits().to_be_bytes());
        }
        h.update((self.trainable_params as u64).to_be_bytes());
        h.update((self.lora_config.rank as u64).to_be_bytes());
        let alpha_norm = if self.lora_config.alpha == 0.0 {
            0.0f64
        } else {
            self.lora_config.alpha
        };
        h.update(alpha_norm.to_bits().to_be_bytes());
        h.update((self.lora_config.target_modules.len() as u64).to_be_bytes());
        for m in &self.lora_config.target_modules {
            push_len_prefixed(&mut h, m.as_bytes());
        }
        push_len_prefixed(&mut h, self.hardware.arch.as_bytes());
        push_len_prefixed(&mut h, self.hardware.os.as_bytes());
        push_len_prefixed(&mut h, self.hardware.device.as_bytes());
        push_len_prefixed(&mut h, self.hardware.dtype.as_bytes());
        h.update((self.hardware.cpu_threads as u64).to_be_bytes());
        push_len_prefixed(&mut h, self.hardware.hostname.as_bytes());
        push_len_prefixed(&mut h, self.timestamp_utc.as_bytes());
        Ok(hex::encode(h.finalize()))
    }

    /// Attach a deterministic FIPS 204 ML-DSA-65 attestation envelope derived from a
    /// 32-byte signing seed and optional chain ID (e.g. `Some(36963)` for Hanzo mainnet).
    pub fn sign_mldsa65(&mut self, seed: &[u8; 32], chain_id: Option<u64>) -> Result<()> {
        let recomputed = self.compute_receipt_sha256()?;
        ensure!(
            self.receipt_sha256 == recomputed,
            "refusing to sign tampered receipt: stored receipt_sha256 != recomputed"
        );
        let sk = SigningKey::<MlDsa65>::from_seed(&Seed::from(*seed));
        let expanded = sk.expanded_key();
        let pubkey_hex = hex::encode(expanded.verifying_key().encode());
        let payload = attestation_signing_payload(&self.receipt_sha256, chain_id);
        let sig = expanded
            .sign_deterministic(&payload, b"")
            .map_err(|_| anyhow::anyhow!("ML-DSA-65 deterministic signing failed"))?;
        self.attestation = Some(MlDsa65Attestation {
            algorithm: "ML-DSA-65".to_string(),
            domain: MLDSA65_ATTESTATION_DOMAIN.to_string(),
            chain_id,
            signer_pubkey_hex: pubkey_hex,
            signature_hex: hex::encode(sig.encode()),
        });
        Ok(())
    }

    /// Verify the attached FIPS 204 ML-DSA-65 attestation envelope (fail-closed).
    pub fn verify_mldsa65(&self) -> Result<()> {
        let att = self
            .attestation
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("receipt has no ML-DSA-65 attestation envelope"))?;
        ensure!(
            att.algorithm == "ML-DSA-65",
            "unsupported attestation algorithm `{}` (expected `ML-DSA-65`)",
            att.algorithm
        );
        ensure!(
            att.domain == MLDSA65_ATTESTATION_DOMAIN,
            "unexpected attestation domain `{}`",
            att.domain
        );
        let recomputed = self.compute_receipt_sha256()?;
        ensure!(
            self.receipt_sha256 == recomputed,
            "receipt_sha256 mismatch: stored `{}` != recomputed `{recomputed}`",
            self.receipt_sha256
        );

        let pk_bytes = hex::decode(&att.signer_pubkey_hex)
            .context("invalid hex in attestation.signer_pubkey_hex")?;
        let pk_enc = EncodedVerifyingKey::<MlDsa65>::try_from(pk_bytes.as_slice()).map_err(|_| {
            anyhow::anyhow!(
                "invalid ML-DSA-65 public key length: expected {MLDSA65_PUBLIC_KEY_BYTES}, got {}",
                pk_bytes.len()
            )
        })?;
        let vk = VerifyingKey::<MlDsa65>::decode(&pk_enc);

        let sig_bytes = hex::decode(&att.signature_hex)
            .context("invalid hex in attestation.signature_hex")?;
        let sig_enc = EncodedSignature::<MlDsa65>::try_from(sig_bytes.as_slice()).map_err(|_| {
            anyhow::anyhow!(
                "invalid ML-DSA-65 signature length: expected {MLDSA65_SIGNATURE_BYTES}, got {}",
                sig_bytes.len()
            )
        })?;
        let sig = Signature::<MlDsa65>::decode(&sig_enc)
            .ok_or_else(|| anyhow::anyhow!("malformed ML-DSA-65 signature encoding"))?;

        let payload = attestation_signing_payload(&self.receipt_sha256, att.chain_id);
        ensure!(
            vk.verify_with_context(&payload, b"", &sig),
            "ML-DSA-65 attestation signature verification failed"
        );
        Ok(())
    }

    /// Fail-closed integrity check: validates schema, SHA-256 digests, canonical `receipt_sha256`,
    /// and (when present) the ML-DSA-65 attestation signature.
    pub fn verify_integrity(&self) -> Result<()> {
        ensure!(
            self.schema == PROVENANCE_RECEIPT_SCHEMA,
            "unexpected provenance receipt schema `{}`",
            self.schema
        );
        ensure!(
            is_valid_sha256_hex(&self.base_model_sha256),
            "invalid base_model_sha256 `{}`",
            self.base_model_sha256
        );
        ensure!(
            is_valid_sha256_hex(&self.adapter_sha256),
            "invalid adapter_sha256 `{}`",
            self.adapter_sha256
        );
        ensure!(
            is_valid_sha256_hex(&self.adapter_config_sha256),
            "invalid adapter_config_sha256 `{}`",
            self.adapter_config_sha256
        );
        if let Some(ds) = &self.dataset_sha256 {
            ensure!(
                is_valid_sha256_hex(ds),
                "invalid dataset_sha256 `{ds}`"
            );
        }
        let recomputed = self.compute_receipt_sha256()?;
        ensure!(
            self.receipt_sha256 == recomputed,
            "receipt_sha256 mismatch: stored `{}` != recomputed `{recomputed}`",
            self.receipt_sha256
        );
        if self.attestation.is_some() {
            self.verify_mldsa65()?;
        }
        Ok(())
    }

    /// Verify both receipt integrity and exact byte-level correspondence with the
    /// `adapter_model.safetensors` and `adapter_config.json` files in `adapter_dir`.
    pub fn verify_against_dir(&self, adapter_dir: impl AsRef<Path>) -> Result<()> {
        self.verify_integrity()?;
        let dir = adapter_dir.as_ref();
        let actual_adapter = sha256_file_streaming(dir.join("adapter_model.safetensors"))?;
        ensure!(
            actual_adapter == self.adapter_sha256,
            "adapter_model.safetensors SHA-256 mismatch: disk `{actual_adapter}` != receipt `{}`",
            self.adapter_sha256
        );
        let actual_cfg = sha256_file_streaming(dir.join("adapter_config.json"))?;
        ensure!(
            actual_cfg == self.adapter_config_sha256,
            "adapter_config.json SHA-256 mismatch: disk `{actual_cfg}` != receipt `{}`",
            self.adapter_config_sha256
        );
        Ok(())
    }

    /// Persist `provenance_receipt.json` into `dir` after verifying self-integrity.
    pub fn write_to_dir(&self, dir: impl AsRef<Path>) -> Result<PathBuf> {
        self.verify_integrity()?;
        let path = dir.as_ref().join(PROVENANCE_RECEIPT_FILENAME);
        fs::write(&path, serde_json::to_string_pretty(self)?)?;
        Ok(path)
    }

    /// Load and fail-closed verify `provenance_receipt.json` from `dir`.
    pub fn read_from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let path = dir.join(PROVENANCE_RECEIPT_FILENAME);
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("failed to read `{}`", path.display()))?;
        let receipt: Self = serde_json::from_str(&raw)
            .with_context(|| format!("invalid JSON in `{}`", path.display()))?;
        receipt.verify_against_dir(dir)?;
        Ok(receipt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_receipt(base_sha: &str, adapter_sha: &str, cfg_sha: &str) -> TrainingProvenanceReceipt {
        TrainingProvenanceReceipt::build(ProvenanceReceiptInput {
            base_model_sha256: base_sha.to_string(),
            adapter_sha256: adapter_sha.to_string(),
            adapter_config_sha256: cfg_sha.to_string(),
            dataset_sha256: Some("d".repeat(64)),
            steps: 3,
            loss_curve: vec![2.45, 1.92, 1.41],
            trainable_params: 16384,
            lora_config: LoraConfig {
                rank: 8,
                alpha: 16.0,
                target_modules: vec!["q_proj".into(), "v_proj".into()],
            },
            hardware: HardwareFingerprint::detect(&Device::Cpu, DType::F32),
        })
        .unwrap()
    }

    #[test]
    fn measure_base_files_hashes_real_bytes_and_rejects_missing_weights() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = dir.path().join("config.json");
        let tok = dir.path().join("tokenizer.json");
        let w = dir.path().join("model.safetensors");
        fs::write(&cfg, br#"{"hidden_size": 16}"#).unwrap();
        fs::write(&tok, br#"{"version": "1.0"}"#).unwrap();
        fs::write(&w, b"real-weight-bytes-v1").unwrap();

        // Fail-closed when no weight shard is included.
        assert!(measure_base_files(&[cfg.clone(), tok.clone()]).is_err());

        let d1 = measure_base_files(&[w.clone(), cfg.clone(), tok.clone()]).unwrap();
        assert!(is_valid_sha256_hex(&d1));

        // Order-independent and identical to directory scan.
        let d1_reordered = measure_base_files(&[tok.clone(), w.clone(), cfg.clone()]).unwrap();
        assert_eq!(d1, d1_reordered);
        assert_eq!(d1, measure_checkpoint_dir(dir.path()).unwrap());

        // Mutating 1 byte of the weight shard changes base_model_sha256 (never trusts filename).
        fs::write(&w, b"real-weight-bytes-v2").unwrap();
        let d2 = measure_base_files(&[w, cfg, tok]).unwrap();
        assert_ne!(d1, d2);
    }

    #[test]
    fn measure_checkpoint_dir_supports_gguf_and_ignores_adapters_safetensors() {
        let dir = tempfile::tempdir().unwrap();
        let gguf = dir.path().join("zen7-35b.gguf");
        let cfg = dir.path().join("config.json");
        fs::write(&gguf, b"GGUF-shard-payload").unwrap();
        fs::write(&cfg, br#"{"arch":"zen7"}"#).unwrap();

        let d1 = measure_checkpoint_dir(dir.path()).unwrap();
        fs::write(dir.path().join("adapters.safetensors"), b"ignored").unwrap();
        let d2 = measure_checkpoint_dir(dir.path()).unwrap();
        assert_eq!(d1, d2);
    }

    #[test]
    fn receipt_integrity_and_mldsa65_attestation_round_trip_and_detect_tamper() {
        let mut r = sample_receipt(&"a".repeat(64), &"b".repeat(64), &"c".repeat(64));
        r.verify_integrity().unwrap();
        assert!(r.verify_mldsa65().is_err());

        let seed = [0x42u8; 32];
        r.sign_mldsa65(&seed, Some(36963)).unwrap();
        let att = r.attestation.as_ref().unwrap();
        assert_eq!(att.algorithm, "ML-DSA-65");
        assert_eq!(att.chain_id, Some(36963));
        assert_eq!(att.signer_pubkey_hex.len(), MLDSA65_PUBLIC_KEY_BYTES * 2);
        assert_eq!(att.signature_hex.len(), MLDSA65_SIGNATURE_BYTES * 2);
        r.verify_integrity().unwrap();
        r.verify_mldsa65().unwrap();

        // Tampering with loss_curve fails receipt_sha256 check.
        let mut tampered_loss = r.clone();
        tampered_loss.loss_curve[0] = 0.001;
        assert!(tampered_loss.verify_integrity().is_err());

        // Tampering with chain_id invalidates the ML-DSA-65 signature.
        let mut tampered_chain = r.clone();
        tampered_chain.attestation.as_mut().unwrap().chain_id = Some(1337);
        assert!(tampered_chain.verify_mldsa65().is_err());
        assert!(tampered_chain.verify_integrity().is_err());

        // Flipping 1 bit in signature invalidates ML-DSA-65 verification.
        let mut tampered_sig = r.clone();
        let sig_hex = &mut tampered_sig.attestation.as_mut().unwrap().signature_hex;
        let replacement = if sig_hex.starts_with('0') { '1' } else { '0' };
        sig_hex.replace_range(0..1, &replacement.to_string());
        assert!(tampered_sig.verify_mldsa65().is_err());
    }

    #[test]
    fn receipt_rejects_non_hex_or_nan_inputs_fail_closed() {
        let err = TrainingProvenanceReceipt::build(ProvenanceReceiptInput {
            base_model_sha256: "not-a-sha256".into(),
            adapter_sha256: "b".repeat(64),
            adapter_config_sha256: "c".repeat(64),
            dataset_sha256: None,
            steps: 1,
            loss_curve: vec![1.0],
            trainable_params: 16,
            lora_config: LoraConfig::default(),
            hardware: HardwareFingerprint::detect(&Device::Cpu, DType::F32),
        });
        assert!(err.is_err());

        let err_nan = TrainingProvenanceReceipt::build(ProvenanceReceiptInput {
            base_model_sha256: "a".repeat(64),
            adapter_sha256: "b".repeat(64),
            adapter_config_sha256: "c".repeat(64),
            dataset_sha256: None,
            steps: 1,
            loss_curve: vec![f32::NAN],
            trainable_params: 16,
            lora_config: LoraConfig::default(),
            hardware: HardwareFingerprint::detect(&Device::Cpu, DType::F32),
        });
        assert!(err_nan.is_err());
    }
}
