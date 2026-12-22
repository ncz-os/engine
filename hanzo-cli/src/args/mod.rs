//! CLI argument definitions for hanzo-cli
//!
//! This module provides cleanly organized argument structs using clap's derive macros.
//! Arguments are grouped logically to improve discoverability and reduce duplication.

mod model;
mod paged_attn;
mod quantize;
mod sandbox;
mod server;

pub use model::*;
pub use paged_attn::*;
pub use quantize::*;
pub use sandbox::*;
pub use server::*;

use clap::{Parser, Subcommand, ValueEnum};
use clap_complete::Shell;
use hanzo_engine::{AnimationLoaderType, TokenSource};
use serde::Deserialize;
use std::path::PathBuf;
use std::str::FromStr;

/// Fast LLM inference engine
#[derive(Parser)]
#[command(name = "hanzo")]
#[command(version = concat!(env!("HANZO_ENGINE_VERSION"), " (", env!("HANZO_ENGINE_COMMIT"), ")"), about, long_about = None)]
#[command(propagate_version = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,

    #[command(flatten)]
    pub global: GlobalOptions,
}

#[derive(Subcommand)]
pub enum Command {
    /// Start HTTP/MCP server and (optionally) the UI at /ui
    Serve {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        server: ServerOptions,

        #[command(flatten)]
        runtime: RuntimeOptions,

        #[command(flatten)]
        agent_options: AgentCliOptions,

        #[command(flatten)]
        sandbox: SandboxOptions,
    },

    /// Run model in interactive mode, or one-shot mode with `-i`
    Run {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        runtime: RuntimeOptions,

        #[command(flatten)]
        agent_options: AgentCliOptions,

        #[command(flatten)]
        sandbox: SandboxOptions,

        /// Control thinking mode for models that support it.
        /// Use --thinking or --thinking true to force on, --thinking false to force off.
        /// Omit to defer to the chat template default.
        #[arg(long, num_args = 0..=1, default_missing_value = "true", value_parser = clap::value_parser!(bool))]
        thinking: Option<bool>,

        /// One-shot text prompt. When provided, sends a single request and exits
        /// instead of entering interactive mode.
        /// Combine with --image, --video, or --audio for multimodal requests.
        #[arg(short = 'i', long)]
        input: Option<String>,

        /// Image URL(s) or file path(s) to include in the request (requires -i).
        /// Can be specified multiple times: --image img1.jpg --image img2.png
        #[arg(long, requires = "input")]
        image: Vec<String>,

        /// Video URL(s) or file path(s) to include in the request (requires -i).
        /// Can be specified multiple times: --video vid1.mp4 --video vid2.webm
        #[arg(long, requires = "input")]
        video: Vec<String>,

        /// Audio URL(s) or file path(s) to include in the request (requires -i).
        /// Can be specified multiple times: --audio audio1.wav --audio audio2.mp3
        #[arg(long, requires = "input")]
        audio: Vec<String>,
    },

    /// Generate shell completions
    Completions {
        /// Shell to generate completions for
        #[arg(value_enum)]
        shell: Shell,
    },

    /// Generate UQFF quantized model file
    Quantize {
        #[command(subcommand)]
        model_type: Option<QuantizeModelType>,

        /// Default quantize options (used when model type is not specified)
        #[command(flatten)]
        default_quantize: QuantizeDefaultOptions,
    },

    /// Activation scales of a model's routed experts over a text corpus (for `hanzo-nvfp4 finish`)
    Calibrate {
        /// The model's GGUF file(s): main, then PLE.
        #[arg(long, required = true, num_args = 1..)]
        gguf: Vec<PathBuf>,
        /// The model's tokenizer.json.
        #[arg(long)]
        tokenizer: PathBuf,
        /// Plain-text corpus.
        #[arg(long)]
        corpus: PathBuf,
        /// Where to write the scales (JSON).
        #[arg(long)]
        out: PathBuf,
        /// Windows of the corpus to run.
        #[arg(long, default_value_t = 32)]
        samples: usize,
        /// Tokens per window.
        #[arg(long, default_value_t = 512)]
        length: usize,
    },

    /// Run system diagnostics and environment checks
    Doctor {
        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,
    },

    /// Recommend quantization + device mapping for a model.
    /// Rejects `--quant auto`; pass `--quant <level>` or `--isq <level>` to bias
    /// the recommendation toward a specific quantization target.
    Tune {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        /// Tuning profile (quality, balanced, fast)
        #[arg(long, value_enum, default_value = "balanced")]
        profile: TuneProfileArg,

        /// Output JSON instead of human-readable text
        #[arg(long)]
        json: bool,

        /// Emit a TOML config file with the recommended settings
        #[arg(long)]
        emit_config: Option<PathBuf>,

        /// Declarative live serving sweep options (matrix, TOML spec, dry-run, multi-GPU)
        #[command(flatten)]
        sweep: crate::commands::TuneSweepArgs,
    },

    /// Check a served model against written behaviour cases
    Eval {
        /// Base URL of an OpenAI-compatible server.
        #[arg(long)]
        url: String,

        /// Model name to request.
        #[arg(long)]
        model: String,

        /// Cases: JSONL of {"kind","q","need","never","ignore","test":[[call,value]]}.
        #[arg(long)]
        cases: PathBuf,

        /// Where to write one verdict per case.
        #[arg(long)]
        out: PathBuf,

        /// Token budget for each reply.
        #[arg(long, default_value_t = 700)]
        max_tokens: usize,

        /// Sampling seed sent with each request.
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },

    /// Merge a LoRA adapter into a GGUF, keeping each tensor's quantized type
    Merge {
        /// GGUF to merge into.
        #[arg(long)]
        gguf: PathBuf,

        /// Local safetensors checkpoint the GGUF was converted from.
        #[arg(long)]
        base: PathBuf,

        /// Adapter directory (PEFT or MLX layout).
        #[arg(long)]
        adapter: PathBuf,

        /// Output GGUF. Must not exist.
        #[arg(long)]
        out: PathBuf,

        /// Record the base's hashes for tensors `<gguf>.base.json` does not hold yet.
        #[arg(long)]
        bind: bool,
    },

    /// LoRA fine-tune a model on {"prompt","completion"} JSONL (native, Tinker-shaped)
    Train {
        /// Base model: a Hugging Face repo id or a local directory.
        #[arg(short = 'm', long)]
        model: String,

        /// Training data: JSONL of {"prompt", "completion"}.
        #[arg(long)]
        data: PathBuf,

        /// LoRA rank.
        #[arg(long, default_value_t = 16)]
        lora_rank: usize,

        /// LoRA alpha. Defaults to 2 * rank.
        #[arg(long)]
        lora_alpha: Option<f64>,

        /// Learning rate.
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,

        /// Number of optimizer steps.
        #[arg(long, default_value_t = 100)]
        steps: usize,

        /// Examples per forward_backward / optim_step.
        #[arg(long, default_value_t = 1)]
        batch_size: usize,

        /// Output directory for the saved PEFT adapter.
        #[arg(long, default_value = "./adapter")]
        out: PathBuf,

        /// Shuffle seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// After training, greedy-sample a completion for this prompt (smoke check).
        #[arg(long)]
        sample_prompt: Option<String>,

        /// Force CPU-only execution (disables GPU auto-selection).
        #[arg(long, conflicts_with = "device")]
        cpu: bool,

        /// Execution device: auto, cpu, cuda[:N], metal[:N], or rocm[:N].
        #[arg(long, value_name = "DEVICE")]
        device: Option<hanzo_train::TrainDevice>,

        /// Working dtype for frozen base weights: auto, f32, bf16, or f16.
        #[arg(long, default_value = "auto", value_name = "DTYPE")]
        dtype: hanzo_train::TrainDType,

        /// Emit structured training telemetry as JSON (stdout if no path given, or write to PATH).
        #[arg(
            long,
            num_args = 0..=1,
            default_missing_value = "-",
            value_name = "PATH"
        )]
        json: Option<PathBuf>,
    },

    /// Distill: teacher samples completions for a prompt set, student LoRA-trains on them
    Distill {
        /// Teacher model: a Hugging Face repo id or a local directory.
        #[arg(long)]
        teacher: String,

        /// Student model to fine-tune.
        #[arg(long)]
        student: String,

        /// Prompt set: JSONL of {"prompt"}.
        #[arg(long)]
        prompts: PathBuf,

        /// Teacher generation length per prompt.
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,

        /// Teacher sampling temperature (0 = greedy).
        #[arg(long, default_value_t = 0.7)]
        temperature: f64,

        /// Student LoRA rank.
        #[arg(long, default_value_t = 16)]
        lora_rank: usize,

        /// Student LoRA alpha. Defaults to 2 * rank.
        #[arg(long)]
        lora_alpha: Option<f64>,

        /// Learning rate.
        #[arg(long, default_value_t = 1e-4)]
        lr: f64,

        /// Number of optimizer steps.
        #[arg(long, default_value_t = 100)]
        steps: usize,

        /// Examples per forward_backward / optim_step.
        #[arg(long, default_value_t = 1)]
        batch_size: usize,

        /// Output directory: gets distill.jsonl and adapter/.
        #[arg(long, default_value = "./distilled")]
        out: PathBuf,

        /// Sampling + shuffle seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,

        /// After training, greedy-sample the student for this prompt (smoke check).
        #[arg(long)]
        sample_prompt: Option<String>,
    },

    /// Authenticate with HuggingFace Hub
    Login {
        /// Provide token directly (non-interactive)
        #[arg(long)]
        token: Option<String>,
    },

    /// Manage the HuggingFace model cache
    Cache {
        #[command(subcommand)]
        cmd: CacheCommand,
    },

    /// Pinned Zen models: pick one for this machine, pull or import it verified, run it offline
    Zen {
        #[command(subcommand)]
        cmd: ZenCommand,

        /// Count RAM only when sizing and activating a pin, as `run --cpu` will
        #[arg(long, global = true)]
        cpu: bool,
    },

    /// Run performance benchmarks for plain model generation.
    Bench {
        #[command(subcommand)]
        model_type: Option<ModelType>,

        /// Default model options (used when model type is not specified)
        #[command(flatten)]
        default_model: DefaultModelOptions,

        #[command(flatten)]
        runtime: BenchRuntimeOptions,

        /// Prompt tokens of the prefill test; several values are several tests, 0 skips it.
        #[arg(long, value_delimiter = ',', default_value = "512")]
        prompt_len: Vec<usize>,

        /// Generated tokens of the decode test; 0 skips it.
        #[arg(long, default_value = "128")]
        gen_len: usize,

        /// Repetitions of each test. With three or more, the first is scored as warmup.
        #[arg(long, default_value = "5")]
        repetitions: usize,

        /// Concurrent requests per repetition; each value is its own set of tests.
        #[arg(long, value_delimiter = ',', default_value = "1")]
        concurrency: Vec<usize>,

        /// Sample from the full vocabulary at temperature 1 instead of greedily, to measure the
        /// sampler's tax; never to report a rate.
        #[arg(long)]
        stochastic: bool,

        /// Write the raw per-repetition samples (wall seconds, scored tokens) of every test here;
        /// `board score` computes everything published from them.
        #[arg(long)]
        json: Option<PathBuf>,
    },

    /// Score a benchmark run, file it as evidence, or pin its manifest.
    Board {
        #[command(subcommand)]
        cmd: BoardCommand,
    },

    /// Run from a full TOML configuration file
    #[command(name = "from-config")]
    FromConfig {
        /// Path to configuration file (.toml)
        #[arg(short, long)]
        file: PathBuf,
    },

    /// Link machines into a distributed inference ring (scan-to-join UX over the ring backend)
    Cluster {
        #[command(subcommand)]
        action: ClusterAction,
    },
}

/// `hanzo cluster` actions: `init` starts the head node, `join` adds a worker.
#[derive(Subcommand)]
pub enum ClusterAction {
    /// Head node (rank 0): generate a join token + QR, then launch the ring.
    Init {
        /// Model every node loads (the token pins it so all ranks stay in lockstep).
        #[arg(short = 'm', long)]
        model: String,

        /// Total nodes in the ring (>= 2). The model's attention heads and intermediate size
        /// must be divisible by this for tensor-parallel sharding.
        #[arg(short = 'w', long)]
        world_size: usize,

        /// This head's reachable IP (what workers dial). Auto-detected if omitted.
        #[arg(long)]
        bind: Option<String>,

        /// A worker's reachable IP, in rank order. Repeat once per worker to bake the full ring into
        /// the token so workers self-assign their rank. Omit to just print a token.
        #[arg(long)]
        node: Vec<String>,

        /// First port of the ring's contiguous port block.
        #[arg(long, default_value_t = crate::cluster::DEFAULT_BASE_PORT)]
        base_port: u16,

        /// Print the token + config and exit without launching the engine.
        #[arg(long)]
        print: bool,

        /// Extra args forwarded verbatim to `hanzo serve` (pass after `--`).
        #[arg(last = true)]
        engine_args: Vec<String>,
    },

    /// Worker node (rank 1..N-1): decode a token from `init` and launch as a ring daemon.
    Join {
        /// Join token printed by `hanzo cluster init`.
        token: String,

        /// This node's rank. Auto-picked from the token's peer list when omitted.
        #[arg(long)]
        rank: Option<usize>,

        /// Print the config and exit without launching the engine.
        #[arg(long)]
        print: bool,

        /// Extra args forwarded verbatim to `hanzo serve` (pass after `--`).
        #[arg(last = true)]
        engine_args: Vec<String>,
    },
}

/// `hanzo-engine zen` subcommands. Every file is checked against the sha256 compiled into this binary.
#[derive(Subcommand, Clone)]
pub enum ZenCommand {
    /// List the pinned models, what each needs, and which are downloaded or active
    List,

    /// Show which pin this machine's memory selects, without changing anything
    Select {
        /// Output JSON
        #[arg(long)]
        json: bool,
    },

    /// Download a pin (default: the one `select` picks) into the shared cache, verify it, activate it
    Pull {
        /// Pin id from `zen list`
        id: Option<String>,
    },

    /// Re-hash a pin's files (default: the active one)
    Verify {
        /// Pin id from `zen list`
        id: Option<String>,
    },

    /// Make an installed pin active; the current one becomes the rollback target
    Use {
        /// Pin id from `zen list`
        id: String,
    },

    /// Swap back to the previously active pin
    Rollback,

    /// Write a verified pin to a new directory for carrying to an offline machine
    Export {
        /// Pin id from `zen list`
        id: String,
        /// Directory to create
        dir: PathBuf,
    },

    /// Install a bundle written by `zen export`, verifying every file against this binary's pins
    Import {
        /// Bundle directory
        dir: PathBuf,
    },
}

/// Cache management subcommands
#[derive(Subcommand, Clone)]
pub enum CacheCommand {
    /// List all cached models
    List,

    /// Delete a specific model from cache
    Delete {
        /// Model ID (e.g., "Qwen/Qwen3-4B")
        #[arg(short = 'm', long)]
        model_id: String,
    },
}

/// Default model options used when no model type subcommand is specified.
/// These mirror the Auto variant's options and are used to construct ModelType::Auto.
#[derive(clap::Args, Clone, Default)]
pub struct DefaultModelOptions {
    /// HuggingFace model ID or local path to model directory
    #[arg(short = 'm', long)]
    pub model_id: Option<String>,

    /// Path to local tokenizer.json file
    #[arg(short = 't', long)]
    pub tokenizer: Option<PathBuf>,

    /// Model architecture (auto-detected if not specified). Text archs use the auto loader;
    /// `musetalk` selects the facial-animation loader.
    #[arg(short = 'a', long, value_parser = parse_default_arch)]
    pub arch: Option<DefaultArch>,

    /// Model data type
    #[arg(long, default_value = "auto", value_parser = parse_dtype)]
    pub dtype: hanzo_engine::ModelDType,

    #[command(flatten)]
    pub format: FormatOptions,

    #[command(flatten)]
    pub adapter: AdapterOptions,

    #[command(flatten)]
    pub quantization: QuantizationOptions,

    #[command(flatten)]
    pub device: DeviceOptions,

    #[command(flatten)]
    pub cache: CacheOptions,

    #[command(flatten)]
    pub multimodal: MultimodalOptions,
}

impl DefaultModelOptions {
    /// Convert default options into a ModelType::Auto variant.
    /// Returns an error if model_id is not provided.
    pub fn into_model_type(self) -> anyhow::Result<ModelType> {
        let model_id = self
            .model_id
            .ok_or_else(|| anyhow::anyhow!("--model-id (-m) is required"))?;
        match self.arch {
            Some(DefaultArch::Animation(arch)) => Ok(ModelType::Animation {
                model_id,
                arch,
                dtype: self.dtype,
                device: self.device,
            }),
            arch => Ok(ModelType::Auto {
                model: ModelSourceOptions {
                    model_id,
                    tokenizer: self.tokenizer,
                    arch: match arch {
                        Some(DefaultArch::Normal(n)) => Some(n),
                        _ => None,
                    },
                    dtype: self.dtype,
                },
                format: self.format,
                adapter: self.adapter,
                quantization: self.quantization,
                device: self.device,
                cache: self.cache,
                multimodal: self.multimodal,
            }),
        }
    }
}

/// Architecture selector for the default (no-subcommand) path: `--arch` names an
/// architecture from any category and the category is derived from the name. Text
/// archs map to the auto loader, `musetalk` to the animation loader.
#[derive(Clone)]
pub enum DefaultArch {
    Normal(hanzo_engine::NormalLoaderType),
    Animation(AnimationLoaderType),
}

impl FromStr for DefaultArch {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if let Ok(arch) = s.parse::<AnimationLoaderType>() {
            return Ok(Self::Animation(arch));
        }
        s.parse::<hanzo_engine::NormalLoaderType>()
            .map(Self::Normal)
            .map_err(|e| format!("{e} (or `musetalk` for facial animation)"))
    }
}

/// Get the effective ModelType, using default options if no subcommand was provided.
/// Returns an error if no subcommand is provided and model_id is missing.
pub fn resolve_model_type(
    model_type: Option<ModelType>,
    default_model: DefaultModelOptions,
) -> anyhow::Result<ModelType> {
    resolve_zen_model(chosen_model_type(model_type, default_model)?)
}

/// The model for `tune`, which sizes ISQ and device maps for a model and has nothing to tune in a pin.
pub fn resolve_tune_model_type(
    model_type: Option<ModelType>,
    default_model: DefaultModelOptions,
) -> anyhow::Result<ModelType> {
    let model_type = chosen_model_type(model_type, default_model)?;
    refuse_zen(model_id(&model_type), "tune")?;
    Ok(model_type)
}

fn chosen_model_type(
    model_type: Option<ModelType>,
    default_model: DefaultModelOptions,
) -> anyhow::Result<ModelType> {
    match model_type {
        Some(mt) => Ok(mt),
        None => default_model.into_model_type(),
    }
}

fn zen_name(model_type: &ModelType) -> Option<&str> {
    model_id(model_type).strip_prefix(hanzo_engine::zen::ZEN_MODEL_PREFIX)
}

fn model_id(model_type: &ModelType) -> &str {
    match model_type {
        ModelType::Auto { model, .. }
        | ModelType::Text { model, .. }
        | ModelType::Multimodal { model, .. }
        | ModelType::Diffusion { model, .. }
        | ModelType::Speech { model, .. }
        | ModelType::Embedding { model, .. } => &model.model_id,
        ModelType::Animation { model_id, .. } => model_id,
    }
}

/// Commands that read a model for something other than inference take no pinned Zen model.
pub fn refuse_zen(model_id: &str, command: &str) -> anyhow::Result<()> {
    if model_id.starts_with(hanzo_engine::zen::ZEN_MODEL_PREFIX) {
        anyhow::bail!(
            "`{command}` does not take `-m {model_id}`; pinned Zen models are for run, serve, bench and from-config"
        );
    }
    Ok(())
}

/// Point `-m zen:<id|auto>` at the pin's verified load dir and GGUF; other models pass through.
pub fn resolve_zen_model(mut model_type: ModelType) -> anyhow::Result<ModelType> {
    let Some(name) = zen_name(&model_type).map(str::to_string) else {
        return Ok(model_type);
    };
    let (model, format, device) = match &mut model_type {
        ModelType::Auto {
            model,
            format,
            device,
            ..
        }
        | ModelType::Text {
            model,
            format,
            device,
            ..
        } => (model, format, device),
        _ => anyhow::bail!(
            "`-m zen:{name}` is a pinned Zen text model; load it without a model subcommand, or with `auto` or `text`"
        ),
    };
    if format.quantized_file.is_some()
        || format.tok_model_id.is_some()
        || model.tokenizer.is_some()
        || matches!(format.format, Some(ModelFormat::Plain | ModelFormat::Ggml))
    {
        anyhow::bail!(
            "`-m zen:{name}` pins its own weights and tokenizer; drop -f, --tok-model-id, -t and --format"
        );
    }
    let (pin, verified) = hanzo_engine::zen::resolve_local(&name, device.cpu)?;
    tracing::info!(
        "zen:{name} -> {} ({}@{}), verified {}",
        pin.id,
        pin.repo,
        pin.revision,
        verified.dir.display()
    );
    load_verified(model, format, pin, &verified);
    Ok(model_type)
}

fn load_verified(
    model: &mut ModelSourceOptions,
    format: &mut FormatOptions,
    pin: &hanzo_engine::zen::ZenPin,
    verified: &hanzo_engine::zen::VerifiedModel,
) {
    model.model_id = verified.dir.display().to_string();
    format.format = Some(ModelFormat::Gguf);
    format.quantized_file = Some(pin.weights.path.clone());
}

fn parse_default_arch(s: &str) -> Result<DefaultArch, String> {
    s.parse()
}

fn parse_animation_arch(s: &str) -> Result<AnimationLoaderType, String> {
    s.parse()
}

fn parse_dtype(s: &str) -> Result<hanzo_engine::ModelDType, String> {
    s.parse()
}

/// Model type selection
#[derive(Subcommand, Clone)]
pub enum ModelType {
    /// Auto-detect model type (recommended)
    Auto {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        adapter: AdapterOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,

        #[command(flatten)]
        multimodal: MultimodalOptions,
    },

    /// Text generation model with explicit configuration
    Text {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        adapter: AdapterOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,
    },

    /// Multimodal model
    Multimodal {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        adapter: AdapterOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,

        #[command(flatten)]
        multimodal: MultimodalOptions,
    },

    /// Image generation model (diffusion)
    Diffusion {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        device: DeviceOptions,
    },

    /// Speech synthesis model
    Speech {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        device: DeviceOptions,
    },

    /// Facial-animation model (lip-sync / avatar). Drive it via the /v1/animate endpoint.
    Animation {
        /// MuseTalk bundle dir (musetalkV15/, sd-vae-ft-mse/, whisper/tiny.safetensors, s3fd.safetensors) or HF repo.
        #[arg(short = 'm', long)]
        model_id: String,

        /// Animation architecture.
        #[arg(short = 'a', long, default_value = "musetalk", value_parser = parse_animation_arch)]
        arch: AnimationLoaderType,

        /// Model data type.
        #[arg(long, default_value = "auto", value_parser = parse_dtype)]
        dtype: hanzo_engine::ModelDType,

        #[command(flatten)]
        device: DeviceOptions,
    },

    /// Embedding model
    Embedding {
        #[command(flatten)]
        model: ModelSourceOptions,

        #[command(flatten)]
        format: FormatOptions,

        #[command(flatten)]
        quantization: QuantizationOptions,

        #[command(flatten)]
        device: DeviceOptions,

        #[command(flatten)]
        cache: CacheOptions,
    },
}

/// Global options that apply to all commands
#[derive(clap::Args, Clone, Deserialize)]
pub struct GlobalOptions {
    /// Random seed for reproducibility
    #[arg(long, global = true)]
    #[serde(default)]
    pub seed: Option<u64>,

    /// Log all requests and responses to this file
    #[arg(long, short, global = true)]
    #[serde(default)]
    pub log: Option<PathBuf>,

    /// Token source for HuggingFace authentication.
    /// Formats: `literal:<token>`, `env:<var>`, `path:<file>`, `cache`, `none`
    #[arg(long, default_value = "cache", global = true, value_parser = parse_token_source)]
    #[serde(default = "default_token_source")]
    pub token_source: TokenSource,

    /// Increase logging verbosity. Use -v for debug and -vv for trace-level internals.
    #[arg(short = 'v', long, global = true, action = clap::ArgAction::Count)]
    #[serde(default)]
    pub verbose: u8,
}

/// Runtime options for inference
#[derive(clap::Args, Clone, Deserialize)]
pub struct RuntimeOptions {
    /// Maximum concurrent sequences (auto-tuned from hardware & memory headroom when omitted)
    #[arg(long)]
    #[serde(default)]
    pub max_seqs: Option<usize>,

    /// Disable KV cache entirely
    #[arg(long)]
    #[serde(default)]
    pub no_kv_cache: bool,

    /// Number of prefix caches to hold (0 to disable)
    #[arg(long, default_value_t = 16)]
    #[serde(default = "default_prefix_cache_n")]
    pub prefix_cache_n: usize,

    /// Maximum prompt tokens executed per yielded paged-attention prefill step
    /// (default 4096; also reads `HANZO_PREFILL_CHUNK_SIZE` / `ENGINE_PREFILL_CHUNK_SIZE`).
    #[arg(long)]
    #[serde(default)]
    pub prefill_chunk_size: Option<usize>,

    /// Custom chat template file (.json or .jinja)
    #[arg(long, short)]
    #[serde(default)]
    pub chat_template: Option<PathBuf>,

    /// Explicit JINJA template override
    #[arg(long, short)]
    #[serde(default)]
    pub jinja_explicit: Option<PathBuf>,

    /// Path to a MatFormer config (CSV/JSON describing available slices). See model card.
    #[arg(long)]
    #[serde(default)]
    pub matformer_config_path: Option<PathBuf>,

    /// MatFormer slice to load (must match a slice name in the config file).
    #[arg(long, requires = "matformer_config_path")]
    #[serde(default)]
    pub matformer_slice_name: Option<String>,

    /// MTP assistant model id or path.
    #[arg(long)]
    #[serde(default)]
    pub mtp_model: Option<String>,

    /// Number of MTP draft tokens to propose per target step.
    #[arg(long)]
    #[serde(default)]
    pub mtp_n_predict: Option<usize>,

    /// Draft model id/path for classic draft+target speculative decoding (works with GGUF).
    #[arg(long)]
    #[serde(default)]
    pub draft_model: Option<String>,

    /// Draft GGUF filename (used with --draft-model when the draft is a GGUF model).
    #[arg(long)]
    #[serde(default)]
    pub draft_quantized_file: Option<String>,

    /// Speculative gamma: draft tokens proposed per target verification step (default 4).
    #[arg(long)]
    #[serde(default)]
    pub gamma: Option<usize>,

    /// Enable prompt-lookup (n-gram) speculative decoding with this max tail n-gram. No draft
    /// model — drafts are pulled from the sequence's own history; reuses `--gamma` for draft
    /// length. Best on grounded/repetitive decoding (code edits, RAG, "repeat back"). Off unless set.
    /// With `--mtp-model` it continues each head draft instead: a needle of exactly this many
    /// tokens, ending in the drafted token, adds up to `--gamma` tokens (greedy requests only).
    #[arg(long)]
    #[serde(default)]
    pub prompt_lookup_ngram: Option<usize>,

    /// SA_SPEC draft bypass threshold: when greedy context suffix match length reaches `N`,
    /// propose directly from context and bypass the neural MTP forward pass.
    #[arg(long)]
    #[serde(default)]
    pub sa_bypass_threshold: Option<usize>,

    /// Attach a DFlash 2 block-diffusion draft from this checkpoint directory (`config.json` +
    /// `model.safetensors`). The draft has no embedding or output head of its own and decodes
    /// through the target's, so it pairs only with the model it was trained beside.
    #[arg(long)]
    #[serde(default)]
    pub dflash: Option<String>,

    /// Draft a block shorter than the DFlash checkpoint's trained `block_size`. 0 drafts the
    /// full block.
    #[arg(long, default_value_t = 0)]
    #[serde(default)]
    pub dflash_block_size: usize,

    /// Disable automatic Zen 7 DFlash 2 drafter discovery (otherwise auto-enabled only when
    /// unified-memory headroom suffices).
    #[arg(long = "no-dflash", default_value_t = false)]
    #[serde(default)]
    pub no_dflash: bool,

    /// Enable Latent Sparse Attention (Paged-LSA) on full-attention layers without disabling PagedAttention.
    #[arg(long, default_value_t = false)]
    #[serde(default)]
    pub lsa: bool,

    /// Disable default-on Latent Sparse Attention (`ENGINE_LSA=0`).
    #[arg(long = "no-lsa", default_value_t = false)]
    #[serde(default)]
    pub no_lsa: bool,

    /// Minimum context length before routing to LSA (implies `--lsa` when set).
    #[arg(long)]
    #[serde(default)]
    pub lsa_min_seq_len: Option<usize>,

    /// Maximum long-range keys unpacked per query `k` (implies `--lsa` when set).
    #[arg(long)]
    #[serde(default)]
    pub lsa_top_k: Option<usize>,

    /// Number of LSA buckets selected per query `p` (implies `--lsa` when set).
    #[arg(long)]
    #[serde(default)]
    pub lsa_top_p: Option<usize>,

    /// Local dense sliding window & cluster block size for LSA (implies `--lsa` when set).
    #[arg(long)]
    #[serde(default)]
    pub lsa_window_size: Option<usize>,

    /// Number of leading attention sink tokens permanently pinned by LSA (implies `--lsa` when set).
    #[arg(long)]
    #[serde(default)]
    pub lsa_sink_size: Option<usize>,

    /// Enable zero-retrain Unlimited QSA Sliding Window mode on Zen 7 / QSA eager hybrid attention
    /// (`HANZO_QSA_SLIDING_WINDOW=1` / `ENGINE_QSA_SLIDING_WINDOW=1`; default OFF).
    #[arg(long = "qsa-unlimited-window", default_value_t = false)]
    #[serde(default)]
    pub qsa_unlimited_window: bool,

    /// Recent local sliding window token budget `W` for Unlimited QSA Sliding Window
    /// (default `4096`; implies `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-window-tokens")]
    #[serde(default)]
    pub qsa_window_tokens: Option<usize>,

    /// Permanently pinned attention sink token count `S` for Unlimited QSA Sliding Window
    /// (default `64`; implies `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-sink-tokens")]
    #[serde(default)]
    pub qsa_sink_tokens: Option<usize>,

    /// Bounded QSA heavy-hitter landmark token count `L` for Unlimited QSA Sliding Window
    /// (default `1024`, `0` disables landmarks; implies `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-landmark-tokens")]
    #[serde(default)]
    pub qsa_landmark_tokens: Option<usize>,

    /// Maximum eager prefill chunk size in tokens for Unlimited QSA Sliding Window
    /// (default `window_tokens.clamp(512, 4096)`; env `HANZO_QSA_PREFILL_CHUNK`; implies
    /// `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-prefill-chunk")]
    #[serde(default)]
    pub qsa_prefill_chunk: Option<usize>,

    /// Enable Zen 8 Kai-Gated Eviction-to-TTT-MLP fast-weight absorption on Unlimited QSA Sliding
    /// Window (`HANZO_ZEN8_TTT_EVICTION=1`; default OFF).
    #[arg(long = "zen8-ttt-eviction", default_value_t = false)]
    #[serde(default)]
    pub zen8_ttt_eviction: bool,

    /// Path to a `zen8_overlay.safetensors` sidecar checkpoint (`HANZO_ZEN8_OVERLAY`;
    /// implies `--zen8-ttt-eviction` when set).
    #[arg(long = "zen8-overlay", value_name = "PATH")]
    #[serde(default)]
    pub zen8_overlay: Option<PathBuf>,

    /// Optional sparse TTT-MLP hidden width per head (default `128`; overridden by overlay).
    #[arg(long = "zen8-ttt-ff-dim")]
    #[serde(default)]
    pub zen8_ttt_ff_dim: Option<usize>,

    /// Optional Kai unsupervised cross-half epistemic generalization threshold `Delta_gen` (default `0.25`).
    #[arg(long = "zen8-kai-tau-gen")]
    #[serde(default)]
    pub zen8_kai_tau_gen: Option<f32>,

    /// Optional Kai low-surprise RMS short-circuit floor (default `0.05`).
    #[arg(long = "zen8-kai-surprise-floor")]
    #[serde(default)]
    pub zen8_kai_surprise_floor: Option<f32>,

    /// Optional normalized LMS inner learning rate (default `0.8`).
    #[arg(long = "zen8-inner-lr")]
    #[serde(default)]
    pub zen8_inner_lr: Option<f32>,

    /// Optional maximum query-conditioned readout gate scale (default `3.5`).
    #[arg(long = "zen8-max-gate")]
    #[serde(default)]
    pub zen8_max_gate: Option<f32>,

    /// Programmable Zen 7 `.hmem` memory bank(s) to mount at startup (repeatable; merges with `HANZO_MEMORY_BANKS`).
    #[arg(long = "memory-bank", value_name = "PATH")]
    #[serde(default)]
    pub memory_banks: Vec<PathBuf>,

    /// Path to an MCP client configuration JSON. Also reads `MCP_CONFIG_PATH` if unset.
    #[arg(long)]
    #[serde(default)]
    pub mcp_config: Option<PathBuf>,

    #[arg(skip)]
    #[serde(default)]
    pub agent: bool,

    #[arg(skip)]
    #[serde(default)]
    pub enable_search: bool,

    #[arg(skip)]
    #[serde(default)]
    pub search_embedding_model: Option<SearchEmbeddingModelArg>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub enable_code_execution: bool,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub code_exec_python: Option<PathBuf>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub code_exec_timeout: Option<u64>,

    #[cfg(feature = "code-execution")]
    #[arg(skip)]
    #[serde(default)]
    pub code_exec_workdir: Option<PathBuf>,

    #[arg(skip)]
    #[serde(default, rename = "agent_permission", alias = "code_exec_permission")]
    pub code_exec_permission: CodeExecPermissionArg,
}

#[derive(clap::Args, Clone, Default)]
pub struct AgentCliOptions {
    /// Build a local agent: enables web search and Python code execution, runs the agentic
    /// tool loop with a per-session temp workdir. Equivalent to passing
    /// `--enable-search --enable-code-execution` together.
    #[arg(long, alias = "agentic")]
    pub agent: bool,

    /// Enable web search (requires embedding model)
    #[arg(long)]
    pub enable_search: bool,

    /// Search embedding model to use. Requires `--enable-search` or `--agent`.
    #[arg(long)]
    pub search_embedding_model: Option<SearchEmbeddingModelArg>,

    /// Enable Python code execution tool (WARNING: allows arbitrary code execution)
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub enable_code_execution: bool,

    /// Python interpreter path for code execution. Requires code execution to be on
    /// (via `--enable-code-execution` or `--agent`). Defaults to `python3`.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub code_exec_python: Option<PathBuf>,

    /// Code execution timeout in seconds (default: 60). Requires code execution to be on.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub code_exec_timeout: Option<u64>,

    /// Working directory for code execution. Defaults to a temp dir; use "." for cwd.
    /// Requires code execution to be on.
    #[cfg(feature = "code-execution")]
    #[arg(long)]
    pub code_exec_workdir: Option<PathBuf>,

    /// Agent action permission mode.
    #[arg(long = "agent-permission", alias = "code-exec-permission", value_enum, default_value_t = CodeExecPermissionArg::Auto)]
    pub code_exec_permission: CodeExecPermissionArg,
}

impl AgentCliOptions {
    pub fn apply_to(self, runtime: &mut RuntimeOptions) {
        runtime.agent = self.agent;
        runtime.enable_search = self.enable_search;
        runtime.search_embedding_model = self.search_embedding_model;
        #[cfg(feature = "code-execution")]
        {
            runtime.enable_code_execution = self.enable_code_execution;
            runtime.code_exec_python = self.code_exec_python;
            runtime.code_exec_timeout = self.code_exec_timeout;
            runtime.code_exec_workdir = self.code_exec_workdir;
        }
        runtime.code_exec_permission = self.code_exec_permission;
    }
}

#[derive(clap::Subcommand)]
pub enum BoardCommand {
    /// Score a run directory from the raw samples in it: board.md, board.json, and the paper's
    /// results-data.tex and board.tex.
    Score { run: PathBuf },
    /// Runs as Hanzo Research evidence: printed, or filed with --to (bearer `$HANZO_API_KEY`).
    Publish {
        #[arg(required = true)]
        runs: Vec<PathBuf>,
        #[arg(long, value_name = "URL")]
        to: Option<String>,
    },
    /// Pin a run before its first sample: write its manifest.
    Manifest {
        out: PathBuf,
        #[command(flatten)]
        pins: hanzo_bench::board::Pins,
    },
}

#[derive(clap::Args, Clone, Default)]
pub struct BenchRuntimeOptions {
    /// Disable KV cache entirely
    #[arg(long)]
    pub no_kv_cache: bool,

    /// Maximum prompt tokens executed per yielded paged-attention prefill step
    /// (default 4096; also reads `HANZO_PREFILL_CHUNK_SIZE` / `ENGINE_PREFILL_CHUNK_SIZE`).
    #[arg(long)]
    pub prefill_chunk_size: Option<usize>,

    /// Path to a MatFormer config (CSV/JSON describing available slices). See model card.
    #[arg(long)]
    pub matformer_config_path: Option<PathBuf>,

    /// MatFormer slice to load (must match a slice name in the config file).
    #[arg(long, requires = "matformer_config_path")]
    pub matformer_slice_name: Option<String>,

    /// MTP assistant model id or path.
    #[arg(long)]
    pub mtp_model: Option<String>,

    /// Number of MTP draft tokens to propose per target step.
    #[arg(long)]
    pub mtp_n_predict: Option<usize>,

    /// Draft model id/path for classic draft+target speculative decoding (works with GGUF).
    #[arg(long)]
    pub draft_model: Option<String>,

    /// Draft GGUF filename (used with --draft-model when the draft is a GGUF model).
    #[arg(long)]
    pub draft_quantized_file: Option<String>,

    /// Speculative gamma: draft tokens proposed per target verification step (default 4).
    #[arg(long)]
    pub gamma: Option<usize>,

    /// Enable prompt-lookup (n-gram) speculative decoding with this max tail n-gram. No draft
    /// model — drafts are pulled from the sequence's own history; reuses `--gamma` for draft length.
    /// With `--mtp-model` it continues each head draft instead (greedy requests only).
    #[arg(long)]
    pub prompt_lookup_ngram: Option<usize>,

    /// SA_SPEC draft bypass threshold: when greedy context suffix match length reaches `N`,
    /// propose directly from context and bypass the neural MTP forward pass.
    #[arg(long)]
    pub sa_bypass_threshold: Option<usize>,

    /// Attach a DFlash 2 block-diffusion draft from this checkpoint directory.
    #[arg(long)]
    pub dflash: Option<String>,

    /// Draft a block shorter than the DFlash checkpoint's trained `block_size`. 0 drafts the
    /// full block.
    #[arg(long, default_value_t = 0)]
    pub dflash_block_size: usize,

    /// Disable automatic Zen 7 DFlash 2 drafter discovery (otherwise auto-enabled only when
    /// unified-memory headroom suffices).
    #[arg(long = "no-dflash", default_value_t = false)]
    pub no_dflash: bool,

    /// Enable Latent Sparse Attention (Paged-LSA) on full-attention layers without disabling PagedAttention.
    #[arg(long, default_value_t = false)]
    pub lsa: bool,

    /// Disable default-on Latent Sparse Attention (`ENGINE_LSA=0`).
    #[arg(long = "no-lsa", default_value_t = false)]
    pub no_lsa: bool,

    /// Minimum context length before routing to LSA (implies `--lsa` when set).
    #[arg(long)]
    pub lsa_min_seq_len: Option<usize>,

    /// Maximum long-range keys unpacked per query `k` (implies `--lsa` when set).
    #[arg(long)]
    pub lsa_top_k: Option<usize>,

    /// Number of LSA buckets selected per query `p` (implies `--lsa` when set).
    #[arg(long)]
    pub lsa_top_p: Option<usize>,

    /// Local dense sliding window & cluster block size for LSA (implies `--lsa` when set).
    #[arg(long)]
    pub lsa_window_size: Option<usize>,

    /// Number of leading attention sink tokens permanently pinned by LSA (implies `--lsa` when set).
    #[arg(long)]
    pub lsa_sink_size: Option<usize>,

    /// Enable zero-retrain Unlimited QSA Sliding Window mode on Zen 7 / QSA eager hybrid attention
    /// (`HANZO_QSA_SLIDING_WINDOW=1` / `ENGINE_QSA_SLIDING_WINDOW=1`; default OFF).
    #[arg(long = "qsa-unlimited-window", default_value_t = false)]
    pub qsa_unlimited_window: bool,

    /// Recent local sliding window token budget `W` for Unlimited QSA Sliding Window
    /// (default `4096`; implies `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-window-tokens")]
    pub qsa_window_tokens: Option<usize>,

    /// Permanently pinned attention sink token count `S` for Unlimited QSA Sliding Window
    /// (default `64`; implies `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-sink-tokens")]
    pub qsa_sink_tokens: Option<usize>,

    /// Bounded QSA heavy-hitter landmark token count `L` for Unlimited QSA Sliding Window
    /// (default `1024`, `0` disables landmarks; implies `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-landmark-tokens")]
    pub qsa_landmark_tokens: Option<usize>,

    /// Maximum eager prefill chunk size in tokens for Unlimited QSA Sliding Window
    /// (default `window_tokens.clamp(512, 4096)`; env `HANZO_QSA_PREFILL_CHUNK`; implies
    /// `--qsa-unlimited-window` when set).
    #[arg(long = "qsa-prefill-chunk")]
    pub qsa_prefill_chunk: Option<usize>,

    /// Enable Zen 8 Kai-Gated Eviction-to-TTT-MLP fast-weight absorption on Unlimited QSA Sliding
    /// Window (`HANZO_ZEN8_TTT_EVICTION=1`; default OFF).
    #[arg(long = "zen8-ttt-eviction", default_value_t = false)]
    pub zen8_ttt_eviction: bool,

    /// Path to a `zen8_overlay.safetensors` sidecar checkpoint (`HANZO_ZEN8_OVERLAY`;
    /// implies `--zen8-ttt-eviction` when set).
    #[arg(long = "zen8-overlay", value_name = "PATH")]
    pub zen8_overlay: Option<PathBuf>,

    /// Optional sparse TTT-MLP hidden width per head (default `128`; overridden by overlay).
    #[arg(long = "zen8-ttt-ff-dim")]
    pub zen8_ttt_ff_dim: Option<usize>,

    /// Optional Kai unsupervised cross-half epistemic generalization threshold `Delta_gen` (default `0.25`).
    #[arg(long = "zen8-kai-tau-gen")]
    pub zen8_kai_tau_gen: Option<f32>,

    /// Optional Kai low-surprise RMS short-circuit floor (default `0.05`).
    #[arg(long = "zen8-kai-surprise-floor")]
    pub zen8_kai_surprise_floor: Option<f32>,

    /// Optional normalized LMS inner learning rate (default `0.8`).
    #[arg(long = "zen8-inner-lr")]
    pub zen8_inner_lr: Option<f32>,

    /// Optional maximum query-conditioned readout gate scale (default `3.5`).
    #[arg(long = "zen8-max-gate")]
    pub zen8_max_gate: Option<f32>,
}

impl BenchRuntimeOptions {
    pub fn matformer_selection(&self) -> MatformerSelection {
        MatformerSelection {
            config_path: self.matformer_config_path.clone(),
            slice_name: self.matformer_slice_name.clone(),
        }
    }

    pub fn mtp_config(&self) -> Option<hanzo_engine::MtpConfig> {
        self.mtp_model.clone().map(|model| {
            hanzo_engine::MtpConfig::new(model, self.mtp_n_predict)
                .with_sa_bypass_threshold(self.sa_bypass_threshold)
        })
    }

    pub fn draft_model_selected(
        &self,
        max_seq_len: usize,
        max_batch_size: usize,
    ) -> Option<hanzo_engine::ModelSelected> {
        build_draft_model_selected(
            self.draft_model.as_deref(),
            self.draft_quantized_file.as_deref(),
            max_seq_len,
            max_batch_size,
        )
    }

    pub fn gamma(&self) -> usize {
        self.gamma.unwrap_or(DEFAULT_GAMMA)
    }

    pub fn lsa_config(&self) -> Option<hanzo_engine::LsaConfig> {
        build_lsa_config(
            self.lsa,
            self.no_lsa,
            self.lsa_min_seq_len,
            self.lsa_top_k,
            self.lsa_top_p,
            self.lsa_window_size,
            self.lsa_sink_size,
        )
    }

    pub fn qsa_sliding_window_config(&self) -> Option<hanzo_engine::QsaSlidingWindowConfig> {
        build_qsa_sliding_window_config(
            self.qsa_unlimited_window,
            self.qsa_window_tokens,
            self.qsa_sink_tokens,
            self.qsa_landmark_tokens,
            self.qsa_prefill_chunk,
        )
    }

    pub fn zen8_ttt_config(&self) -> Option<hanzo_engine::Zen8TttConfig> {
        build_zen8_ttt_config(
            self.zen8_ttt_eviction,
            self.zen8_overlay.clone(),
            self.zen8_ttt_ff_dim,
            self.zen8_kai_tau_gen,
            self.zen8_kai_surprise_floor,
            self.zen8_inner_lr,
            self.zen8_max_gate,
        )
    }
}

/// Search embedding model options
#[derive(Clone, Copy, ValueEnum, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SearchEmbeddingModelArg {
    EmbeddingGemma,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CodeExecPermissionArg {
    #[default]
    Auto,
    Ask,
    Deny,
}

/// Tuning profile options
#[derive(Clone, Copy, ValueEnum)]
pub enum TuneProfileArg {
    Quality,
    Balanced,
    Fast,
}

/// Selection of a MatFormer slice (config file + named slice). Used by loaders for
/// models like Gemma 3n that support elastic sizing.
#[derive(Clone, Default)]
pub struct MatformerSelection {
    pub config_path: Option<PathBuf>,
    pub slice_name: Option<String>,
}

impl RuntimeOptions {
    pub fn matformer_selection(&self) -> MatformerSelection {
        MatformerSelection {
            config_path: self.matformer_config_path.clone(),
            slice_name: self.matformer_slice_name.clone(),
        }
    }

    pub fn mtp_config(&self) -> Option<hanzo_engine::MtpConfig> {
        self.mtp_model.clone().map(|model| {
            hanzo_engine::MtpConfig::new(model, self.mtp_n_predict)
                .with_sa_bypass_threshold(self.sa_bypass_threshold)
        })
    }

    /// Build the draft model selector for classic draft+target speculative decoding, if a draft was
    /// requested. GGUF draft (the common case): `--draft-model <dir/id>` + `--draft-quantized-file`.
    /// `max_seq_len`/`max_batch_size` are inherited from the target so the draft matches its context.
    pub fn draft_model_selected(
        &self,
        max_seq_len: usize,
        max_batch_size: usize,
    ) -> Option<hanzo_engine::ModelSelected> {
        build_draft_model_selected(
            self.draft_model.as_deref(),
            self.draft_quantized_file.as_deref(),
            max_seq_len,
            max_batch_size,
        )
    }

    pub fn gamma(&self) -> usize {
        self.gamma.unwrap_or(DEFAULT_GAMMA)
    }

    pub fn lsa_config(&self) -> Option<hanzo_engine::LsaConfig> {
        build_lsa_config(
            self.lsa,
            self.no_lsa,
            self.lsa_min_seq_len,
            self.lsa_top_k,
            self.lsa_top_p,
            self.lsa_window_size,
            self.lsa_sink_size,
        )
    }

    pub fn qsa_sliding_window_config(&self) -> Option<hanzo_engine::QsaSlidingWindowConfig> {
        build_qsa_sliding_window_config(
            self.qsa_unlimited_window,
            self.qsa_window_tokens,
            self.qsa_sink_tokens,
            self.qsa_landmark_tokens,
            self.qsa_prefill_chunk,
        )
    }

    pub fn zen8_ttt_config(&self) -> Option<hanzo_engine::Zen8TttConfig> {
        build_zen8_ttt_config(
            self.zen8_ttt_eviction,
            self.zen8_overlay.clone(),
            self.zen8_ttt_ff_dim,
            self.zen8_kai_tau_gen,
            self.zen8_kai_surprise_floor,
            self.zen8_inner_lr,
            self.zen8_max_gate,
        )
    }
}

fn build_zen8_ttt_config(
    enabled: bool,
    overlay_path: Option<PathBuf>,
    mem_ff_dim: Option<usize>,
    kai_tau_gen: Option<f32>,
    kai_surprise_floor: Option<f32>,
    inner_lr: Option<f32>,
    max_gate: Option<f32>,
) -> Option<hanzo_engine::Zen8TttConfig> {
    if !enabled
        && overlay_path.is_none()
        && mem_ff_dim.is_none()
        && kai_tau_gen.is_none()
        && kai_surprise_floor.is_none()
        && inner_lr.is_none()
        && max_gate.is_none()
    {
        return None;
    }
    let mut cfg = hanzo_engine::Zen8TttConfig::zen8();
    cfg.overlay_path = overlay_path;
    if let Some(ff) = mem_ff_dim {
        cfg.mem_ff_dim = ff;
    }
    if let Some(tau) = kai_tau_gen {
        cfg.kai_tau_gen = tau;
    }
    if let Some(floor) = kai_surprise_floor {
        cfg.kai_surprise_floor = floor;
    }
    if let Some(lr) = inner_lr {
        cfg.inner_lr = lr;
    }
    if let Some(mg) = max_gate {
        cfg.max_gate = mg;
    }
    Some(cfg)
}

fn build_qsa_sliding_window_config(
    enabled: bool,
    window_tokens: Option<usize>,
    sink_tokens: Option<usize>,
    landmark_tokens: Option<usize>,
    prefill_chunk: Option<usize>,
) -> Option<hanzo_engine::QsaSlidingWindowConfig> {
    if !enabled
        && window_tokens.is_none()
        && sink_tokens.is_none()
        && landmark_tokens.is_none()
        && prefill_chunk.is_none()
    {
        return None;
    }
    let mut cfg = hanzo_engine::QsaSlidingWindowConfig::zen7();
    if let Some(w) = window_tokens {
        cfg.window_tokens = w;
    }
    if let Some(s) = sink_tokens {
        cfg.sink_tokens = s;
    }
    if let Some(l) = landmark_tokens {
        cfg.landmark_tokens = l;
    }
    if let Some(c) = prefill_chunk {
        cfg.prefill_chunk_tokens = Some(c);
    }
    Some(cfg)
}

fn build_lsa_config(
    enabled: bool,
    disabled: bool,
    min_seq_len: Option<usize>,
    top_k: Option<usize>,
    top_p: Option<usize>,
    window_size: Option<usize>,
    sink_size: Option<usize>,
) -> Option<hanzo_engine::LsaConfig> {
    if disabled {
        return None;
    }
    if !enabled
        && min_seq_len.is_none()
        && top_k.is_none()
        && top_p.is_none()
        && window_size.is_none()
        && sink_size.is_none()
    {
        return None;
    }
    let mut cfg = hanzo_engine::LsaConfig::zen7();
    if let Some(v) = min_seq_len {
        cfg.min_seq_len = v;
    }
    if let Some(v) = top_k {
        cfg.top_k = v;
    }
    if let Some(v) = top_p {
        cfg.top_p = v;
    }
    if let Some(v) = window_size {
        cfg.window_size = v;
    }
    if let Some(v) = sink_size {
        cfg.sink_size = v;
    }
    Some(cfg)
}

impl From<TuneProfileArg> for hanzo_engine::TuneProfile {
    fn from(value: TuneProfileArg) -> Self {
        match value {
            TuneProfileArg::Quality => hanzo_engine::TuneProfile::Quality,
            TuneProfileArg::Balanced => hanzo_engine::TuneProfile::Balanced,
            TuneProfileArg::Fast => hanzo_engine::TuneProfile::Fast,
        }
    }
}

impl From<SearchEmbeddingModelArg> for hanzo_engine::SearchEmbeddingModel {
    fn from(value: SearchEmbeddingModelArg) -> Self {
        match value {
            SearchEmbeddingModelArg::EmbeddingGemma => {
                hanzo_engine::SearchEmbeddingModel::EmbeddingGemma300M
            }
        }
    }
}

impl From<CodeExecPermissionArg> for hanzo_engine::CodeExecutionPermission {
    fn from(value: CodeExecPermissionArg) -> Self {
        match value {
            CodeExecPermissionArg::Auto => hanzo_engine::CodeExecutionPermission::Auto,
            CodeExecPermissionArg::Ask => hanzo_engine::CodeExecutionPermission::Ask,
            CodeExecPermissionArg::Deny => hanzo_engine::CodeExecutionPermission::Deny,
        }
    }
}

impl From<CodeExecPermissionArg> for hanzo_engine::AgentPermission {
    fn from(value: CodeExecPermissionArg) -> Self {
        match value {
            CodeExecPermissionArg::Auto => hanzo_engine::AgentPermission::Auto,
            CodeExecPermissionArg::Ask => hanzo_engine::AgentPermission::Ask,
            CodeExecPermissionArg::Deny => hanzo_engine::AgentPermission::Deny,
        }
    }
}

impl Default for GlobalOptions {
    fn default() -> Self {
        Self {
            seed: None,
            log: None,
            token_source: TokenSource::CacheToken,
            verbose: 0,
        }
    }
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            max_seqs: None,
            no_kv_cache: false,
            prefix_cache_n: 16,
            prefill_chunk_size: None,
            chat_template: None,
            jinja_explicit: None,
            matformer_config_path: None,
            matformer_slice_name: None,
            mtp_model: None,
            mtp_n_predict: None,
            draft_model: None,
            draft_quantized_file: None,
            gamma: None,
            prompt_lookup_ngram: None,
            sa_bypass_threshold: None,
            dflash: None,
            dflash_block_size: 0,
            no_dflash: false,
            lsa: false,
            no_lsa: false,
            lsa_min_seq_len: None,
            lsa_top_k: None,
            lsa_top_p: None,
            lsa_window_size: None,
            lsa_sink_size: None,
            qsa_unlimited_window: false,
            qsa_window_tokens: None,
            qsa_sink_tokens: None,
            qsa_landmark_tokens: None,
            qsa_prefill_chunk: None,
            zen8_ttt_eviction: false,
            zen8_overlay: None,
            zen8_ttt_ff_dim: None,
            zen8_kai_tau_gen: None,
            zen8_kai_surprise_floor: None,
            zen8_inner_lr: None,
            zen8_max_gate: None,
            memory_banks: Vec::new(),
            mcp_config: None,
            agent: false,
            enable_search: false,
            search_embedding_model: None,
            #[cfg(feature = "code-execution")]
            enable_code_execution: false,
            #[cfg(feature = "code-execution")]
            code_exec_python: None,
            #[cfg(feature = "code-execution")]
            code_exec_timeout: None,
            #[cfg(feature = "code-execution")]
            code_exec_workdir: None,
            code_exec_permission: CodeExecPermissionArg::Auto,
        }
    }
}

fn parse_token_source(s: &str) -> Result<TokenSource, String> {
    s.parse()
}

fn default_token_source() -> TokenSource {
    TokenSource::CacheToken
}

fn default_prefix_cache_n() -> usize {
    16
}

/// Default speculative gamma: draft tokens proposed per target verification step.
pub const DEFAULT_GAMMA: usize = 4;

/// Build the GGUF draft-model selector for classic draft+target speculative decoding, sized to the
/// target's context window so the draft keeps proposing across the full sequence instead of silently
/// stopping past a smaller hardcoded cap. Shared by the run/serve and bench runtime option structs.
fn build_draft_model_selected(
    draft_model: Option<&str>,
    draft_quantized_file: Option<&str>,
    max_seq_len: usize,
    max_batch_size: usize,
) -> Option<hanzo_engine::ModelSelected> {
    Some(hanzo_engine::ModelSelected::GGUF {
        tok_model_id: None,
        quantized_model_id: draft_model?.to_string(),
        quantized_filename: draft_quantized_file.unwrap_or_default().to_string(),
        dtype: hanzo_engine::ModelDType::Auto,
        topology: None,
        rope_yarn_factor: None,
        max_seq_len,
        max_batch_size,
    })
}

#[cfg(test)]
mod zen_tests {
    use super::*;

    fn resolve(argv: &[&str]) -> anyhow::Result<ModelType> {
        match Cli::try_parse_from(argv).unwrap().command {
            Command::Run {
                model_type,
                default_model,
                ..
            } => resolve_model_type(model_type, default_model),
            _ => unreachable!("tests parse `run`"),
        }
    }

    fn refused(argv: &[&str], needle: &str) {
        let err = resolve(argv).err().expect("must be refused").to_string();
        assert!(err.contains(needle), "{err}");
    }

    #[test]
    fn zen_refuses_options_that_would_pick_other_weights() {
        refused(
            &["hanzo", "run", "-m", "zen:auto", "-f", "x.gguf"],
            "pins its own",
        );
        refused(
            &["hanzo", "run", "-m", "zen:auto", "--tok-model-id", "a/b"],
            "pins its own",
        );
        refused(
            &["hanzo", "run", "-m", "zen:auto", "--format", "plain"],
            "pins its own",
        );
    }

    #[test]
    fn zen_is_refused_for_model_kinds_it_cannot_serve() {
        refused(
            &["hanzo", "run", "diffusion", "-m", "zen:auto"],
            "pinned Zen text model",
        );
        refused(
            &["hanzo", "run", "speech", "-m", "zen:auto"],
            "pinned Zen text model",
        );
    }

    #[test]
    fn other_model_ids_pass_through_untouched() {
        match resolve(&["hanzo", "run", "-m", "Qwen/Qwen3-4B"]).unwrap() {
            ModelType::Auto { model, format, .. } => {
                assert_eq!(model.model_id, "Qwen/Qwen3-4B");
                assert!(format.quantized_file.is_none());
            }
            _ => panic!("expected auto"),
        }
    }

    #[test]
    fn a_resolved_pin_loads_its_verified_dir_as_gguf() {
        let Command::Run {
            model_type: None,
            default_model,
            ..
        } = Cli::try_parse_from(["hanzo", "run", "-m", "zen:auto"])
            .unwrap()
            .command
        else {
            unreachable!("tests parse `run`")
        };
        let ModelType::Auto {
            mut model,
            mut format,
            ..
        } = default_model.into_model_type().unwrap()
        else {
            panic!("expected auto")
        };
        let pin = &hanzo_engine::zen::Catalog::embedded().unwrap().pins[0];
        let verified = hanzo_engine::zen::VerifiedModel {
            dir: "/cache/hanzo-zen/pin".into(),
            weights: "/cache/hanzo-zen/pin/w.gguf".into(),
        };
        load_verified(&mut model, &mut format, pin, &verified);
        assert_eq!(model.model_id, "/cache/hanzo-zen/pin");
        assert!(matches!(format.format, Some(ModelFormat::Gguf)));
        assert_eq!(
            format.quantized_file.as_deref(),
            Some(pin.weights.path.as_str())
        );
    }

    #[test]
    fn tune_refuses_a_pinned_zen_model() {
        let Command::Tune {
            model_type,
            default_model,
            ..
        } = Cli::try_parse_from(["hanzo", "tune", "-m", "zen:auto"])
            .unwrap()
            .command
        else {
            unreachable!("parses `tune`")
        };
        let err = resolve_tune_model_type(model_type, default_model)
            .err()
            .expect("tune must refuse zen:")
            .to_string();
        assert!(err.contains("`tune` does not take"), "{err}");
    }

    #[test]
    fn zen_subcommands_take_cpu() {
        let Command::Zen { cpu, .. } = Cli::try_parse_from(["hanzo", "zen", "select", "--cpu"])
            .unwrap()
            .command
        else {
            unreachable!("parses `zen`")
        };
        assert!(cpu);
    }

    #[test]
    fn commands_that_do_not_resolve_zen_refuse_it() {
        assert!(refuse_zen("zen:auto", "quantize").is_err());
        assert!(refuse_zen("Qwen/Qwen3-4B", "quantize").is_ok());
    }
}
