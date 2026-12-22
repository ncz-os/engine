//! One-shot LoRA supervised fine-tuning run — the loop behind `hanzo train`.
//!
//! Drives the four Tinker-shaped primitives end to end: load + inject LoRA,
//! epoch over a `{prompt, completion}` JSONL dataset with shuffled batches,
//! `forward_backward` → `optim_step` per step, save the PEFT adapter, and
//! optionally sample a smoke-check completion from the trained weights.

use std::path::PathBuf;
use std::time::Instant;

use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::client::{create_lora_training_client, TrainingClient};
use crate::data::load_jsonl;
use crate::device::{
    format_device, format_dtype, select_training_device_and_dtype, TrainDType, TrainDevice,
};
use crate::provenance::{sha256_file_streaming, TrainingProvenanceReceipt};
use crate::types::{AdamParams, LoraConfig, ModelInput, SamplingParams};

/// Configuration for a supervised fine-tuning run.
#[derive(Clone, Debug)]
pub struct SftConfig {
    /// Base model: a Hugging Face repo id or a local directory.
    pub model: String,
    /// Training data: JSONL of `{"prompt", "completion"}`.
    pub data: PathBuf,
    pub lora: LoraConfig,
    pub lr: f64,
    /// Number of optimizer steps.
    pub steps: usize,
    /// Examples per forward_backward / optim_step.
    pub batch_size: usize,
    /// Output directory for the saved adapter.
    pub out: PathBuf,
    /// Shuffle seed.
    pub seed: u64,
    /// After training, greedy-sample a completion for this prompt (smoke check).
    pub sample_prompt: Option<String>,
    /// Execution device preference (default: `Auto` — prefers CUDA -> Metal -> ROCm -> CPU).
    pub device: TrainDevice,
    /// Working dtype preference (default: `Auto` — `BF16` on GPU, `F32` on CPU).
    pub dtype: TrainDType,
}

/// What a finished run produced, including wall-clock throughput telemetry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SftReport {
    /// Where the PEFT adapter was written.
    pub adapter: PathBuf,
    pub trainable_params: usize,
    pub steps: usize,
    /// Total supervised tokens processed across all training steps.
    pub tokens_processed: usize,
    /// Wall-clock seconds spent in the training step loop (device-synchronized).
    pub elapsed_secs: f64,
    /// Optimizer steps per second (`steps / elapsed_secs`).
    pub steps_per_sec: f64,
    /// Supervised tokens per second (`tokens_processed / elapsed_secs`).
    pub tokens_per_sec: f64,
    /// Resolved execution device string (e.g. `"cuda:0"`, `"metal:0"`, `"rocm:0"`, `"cpu"`).
    pub device: String,
    /// Resolved working dtype string (e.g. `"bf16"`, `"f32"`, `"f16"`).
    pub dtype: String,
    /// Loss on the first optimizer step, if at least one step ran.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub initial_loss: Option<f32>,
    /// Loss on the final optimizer step (`0.0` when `steps == 0`).
    pub final_loss: f32,
    /// Loss recorded at every step, in order.
    pub loss_history: Vec<f32>,
    /// Canonical provenance receipt written alongside the adapter (`provenance_receipt.json`).
    pub receipt: TrainingProvenanceReceipt,
    /// The smoke-check completion, if `sample_prompt` was set.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample: Option<String>,
}

impl SftReport {
    /// Compute `(steps_per_sec, tokens_per_sec)` safely, returning `(0.0, 0.0)`
    /// when `elapsed_secs` is zero or non-finite.
    pub fn throughput(steps: usize, tokens_processed: usize, elapsed_secs: f64) -> (f64, f64) {
        if elapsed_secs > 0.0 && elapsed_secs.is_finite() {
            (
                steps as f64 / elapsed_secs,
                tokens_processed as f64 / elapsed_secs,
            )
        } else {
            (0.0, 0.0)
        }
    }
}

/// Run supervised fine-tuning to completion, resolving the base with hanzo-train's
/// standalone loader. Blocking; call from a thread that may compute for a while.
pub fn run_sft(cfg: &SftConfig) -> anyhow::Result<SftReport> {
    let (device, dtype) = select_training_device_and_dtype(cfg.device, cfg.dtype)?;

    tracing::info!(
        model = %cfg.model,
        device = %format_device(&device),
        dtype = %format_dtype(dtype),
        "loading base model + injecting LoRA"
    );
    let client = create_lora_training_client(&cfg.model, cfg.lora.clone(), device, dtype)?;
    run_sft_with_client(client, cfg)
}

/// Run supervised fine-tuning with a caller-supplied [`TrainingClient`] — the loop shared
/// by the standalone [`run_sft`] and the engine-backed path (LoRA over an engine-loaded
/// model via `create_lora_training_client_from_engine`).
pub fn run_sft_with_client(
    mut client: TrainingClient,
    cfg: &SftConfig,
) -> anyhow::Result<SftReport> {
    let trainable_params = client.num_trainable_params();
    let device_str = format_device(client.device());
    let dtype_str = format_dtype(client.dtype()).to_string();
    tracing::info!(
        trainable_params,
        device = %device_str,
        dtype = %dtype_str,
        "base loaded, adapters injected"
    );

    let dataset_sha256 = sha256_file_streaming(&cfg.data)?;
    client.set_dataset_sha256(dataset_sha256);

    let dataset = load_jsonl(
        &cfg.data,
        client.tokenizer(),
        client.bos_token_id(),
        client.eos_token_id(),
    )?;
    tracing::info!(examples = dataset.len(), "dataset tokenized");

    let mut rng = StdRng::seed_from_u64(cfg.seed);
    let mut order: Vec<usize> = (0..dataset.len()).collect();
    order.shuffle(&mut rng);
    let mut cursor = 0usize;

    let adam = AdamParams {
        lr: cfg.lr,
        ..AdamParams::default()
    };

    let mut loss_history = Vec::with_capacity(cfg.steps);
    let mut tokens_processed = 0usize;

    client.device().synchronize()?;
    let loop_start = Instant::now();
    for step in 1..=cfg.steps {
        // Build the next batch, cycling and reshuffling through the dataset.
        let mut batch = Vec::with_capacity(cfg.batch_size);
        while batch.len() < cfg.batch_size {
            if cursor >= order.len() {
                order.shuffle(&mut rng);
                cursor = 0;
            }
            batch.push(dataset[order[cursor]].clone());
            cursor += 1;
        }

        let out = client.forward_backward(&batch)?;
        client.optim_step(adam)?;
        loss_history.push(out.loss);
        tokens_processed += out.num_tokens;
        tracing::info!(step, loss = out.loss, tokens = out.num_tokens, "step");
    }
    client.device().synchronize()?;
    let elapsed_secs = loop_start.elapsed().as_secs_f64();
    let (steps_per_sec, tokens_per_sec) =
        SftReport::throughput(cfg.steps, tokens_processed, elapsed_secs);
    let initial_loss = loss_history.first().copied();
    let final_loss = loss_history.last().copied().unwrap_or(0.0);

    let (adapter, receipt) = client.save_weights_with_receipt(&cfg.out, None, None)?;
    tracing::info!(
        adapter = %adapter.display(),
        elapsed_secs,
        steps_per_sec,
        tokens_per_sec,
        base_model_sha256 = %receipt.base_model_sha256,
        adapter_sha256 = %receipt.adapter_sha256,
        receipt_sha256 = %receipt.receipt_sha256,
        "saved LoRA adapter + provenance receipt"
    );

    let sample = match &cfg.sample_prompt {
        None => None,
        Some(prompt) => {
            let sampled = client.sample(
                &ModelInput::from_ints(client.encode_prompt(prompt)?),
                &SamplingParams {
                    max_tokens: 64,
                    temperature: 0.0,
                    ..SamplingParams::default()
                },
            )?;
            let text = client.decode(&sampled)?;
            tracing::info!(completion = %text, "sample");
            Some(text)
        }
    };

    Ok(SftReport {
        adapter,
        trainable_params,
        steps: cfg.steps,
        tokens_processed,
        elapsed_secs,
        steps_per_sec,
        tokens_per_sec,
        device: device_str,
        dtype: dtype_str,
        initial_loss,
        final_loss,
        loss_history,
        receipt,
        sample,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throughput_math_handles_normal_and_zero_elapsed() {
        let (sps, tps) = SftReport::throughput(50, 12_800, 2.5);
        assert!((sps - 20.0).abs() < 1e-9, "sps={sps}");
        assert!((tps - 5_120.0).abs() < 1e-9, "tps={tps}");

        assert_eq!(SftReport::throughput(10, 100, 0.0), (0.0, 0.0));
        assert_eq!(SftReport::throughput(10, 100, -1.0), (0.0, 0.0));
        assert_eq!(SftReport::throughput(10, 100, f64::NAN), (0.0, 0.0));
    }

    #[test]
    fn sft_report_json_roundtrip() {
        use crate::provenance::{HardwareFingerprint, ProvenanceReceiptInput};

        let (steps_per_sec, tokens_per_sec) = SftReport::throughput(4, 128, 0.5);
        let receipt = TrainingProvenanceReceipt::build(ProvenanceReceiptInput {
            base_model_sha256: "a".repeat(64),
            adapter_sha256: "b".repeat(64),
            adapter_config_sha256: "c".repeat(64),
            dataset_sha256: Some("d".repeat(64)),
            steps: 4,
            loss_curve: vec![3.5, 2.75, 1.9, 1.25],
            trainable_params: 65_536,
            lora_config: LoraConfig::default(),
            hardware: HardwareFingerprint {
                arch: "aarch64".to_string(),
                os: "linux".to_string(),
                device: "cuda:0".to_string(),
                dtype: "BF16".to_string(),
                cpu_threads: 8,
                hostname: "test-host".to_string(),
            },
        })
        .unwrap();
        let report = SftReport {
            adapter: PathBuf::from("/tmp/adapter"),
            trainable_params: 65_536,
            steps: 4,
            tokens_processed: 128,
            elapsed_secs: 0.5,
            steps_per_sec,
            tokens_per_sec,
            device: "cuda:0".to_string(),
            dtype: "bf16".to_string(),
            initial_loss: Some(3.5),
            final_loss: 1.25,
            loss_history: vec![3.5, 2.75, 1.9, 1.25],
            receipt,
            sample: Some("hello".to_string()),
        };

        let json = serde_json::to_string_pretty(&report).unwrap();
        let parsed: SftReport = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, report);
        assert_eq!(parsed.steps_per_sec, 8.0);
        assert_eq!(parsed.tokens_per_sec, 256.0);
        assert_eq!(parsed.initial_loss, Some(3.5));
        assert_eq!(parsed.final_loss, 1.25);
    }
}
