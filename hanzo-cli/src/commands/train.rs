//! `hanzo train` — native LoRA supervised fine-tuning (the Tinker-shaped
//! `hanzo-train` loop: load frozen base + LoRA, forward_backward/optim_step
//! over a `{prompt, completion}` JSONL dataset, save a PEFT adapter).

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use hanzo_train::{
    create_lora_training_client_from_engine, format_device, format_dtype, run_sft,
    run_sft_with_client, select_training_device_and_dtype, LoraConfig, SftConfig, TrainDType,
    TrainDevice,
};

/// Arguments for `hanzo train`, as parsed by the CLI.
pub struct TrainRunConfig {
    pub model: String,
    pub data: PathBuf,
    pub lora_rank: usize,
    pub lora_alpha: Option<f64>,
    pub lr: f64,
    pub steps: usize,
    pub batch_size: usize,
    pub out: PathBuf,
    pub seed: u64,
    pub sample_prompt: Option<String>,
    pub cpu: bool,
    pub device: Option<TrainDevice>,
    pub dtype: TrainDType,
    pub json: Option<PathBuf>,
}

pub fn run_train(cfg: TrainRunConfig) -> Result<()> {
    let requested_device = if cfg.cpu {
        TrainDevice::Cpu
    } else {
        cfg.device.unwrap_or(TrainDevice::Auto)
    };
    let lora = LoraConfig {
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha.unwrap_or(2.0 * cfg.lora_rank as f64),
        target_modules: LoraConfig::default_target_modules(),
    };
    let sft = SftConfig {
        model: cfg.model,
        data: cfg.data,
        lora: lora.clone(),
        lr: cfg.lr,
        steps: cfg.steps,
        batch_size: cfg.batch_size,
        out: cfg.out,
        seed: cfg.seed,
        sample_prompt: cfg.sample_prompt,
        device: requested_device,
        dtype: cfg.dtype,
    };

    // Llama-family models train against the engine's own loaded (dequantized) weights; every
    // other architecture falls back to hanzo-train's standalone loader. Same loop either way.
    let (device, dtype) = select_training_device_and_dtype(sft.device, sft.dtype)?;
    let report = match hanzo_engine::load_llama_base_for_training(&sft.model, dtype, &device)? {
        Some(base) => {
            tracing::info!(
                model = %sft.model,
                device = %format_device(&device),
                dtype = %format_dtype(dtype),
                "training via engine-loaded llama base"
            );
            let client = create_lora_training_client_from_engine(base, lora, device, dtype)?;
            run_sft_with_client(client, &sft)?
        }
        None => run_sft(&sft)?,
    };

    if let Some(json_target) = cfg.json {
        let payload = serde_json::to_string_pretty(&report)?;
        if json_target == Path::new("-") {
            println!("{payload}");
            return Ok(());
        }
        if let Some(parent) = json_target.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(&json_target, format!("{payload}\n"))?;
        println!("telemetry: {}", json_target.display());
    }

    println!("adapter: {}", report.adapter.display());
    println!(
        "receipt: {} (receipt_sha256={} base_model_sha256={} adapter_sha256={})",
        report
            .adapter
            .join(hanzo_train::PROVENANCE_RECEIPT_FILENAME)
            .display(),
        report.receipt.receipt_sha256,
        report.receipt.base_model_sha256,
        report.receipt.adapter_sha256,
    );
    println!(
        "device: {}  dtype: {}  trainable params: {}",
        report.device, report.dtype, report.trainable_params
    );
    println!(
        "steps: {}  tokens: {}  elapsed: {:.2}s  throughput: {:.2} steps/s ({:.1} tok/s)",
        report.steps,
        report.tokens_processed,
        report.elapsed_secs,
        report.steps_per_sec,
        report.tokens_per_sec
    );
    match report.initial_loss {
        Some(init) => println!("loss: {:.4} -> {:.4}", init, report.final_loss),
        None => println!("final loss: {:.4}", report.final_loss),
    }
    if let Some(sample) = report.sample {
        println!("sample: {sample}");
    }
    Ok(())
}
