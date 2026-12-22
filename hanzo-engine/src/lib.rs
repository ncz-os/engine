#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use engine::Engine;
pub use engine::{
    agentic_session::{AgenticSessionStore, SerializedSession, SerializedVideo},
    get_engine_terminate_flag, ledger, reset_engine_terminate_flag,
    should_terminate_engine_sequences, Beat, EngineInstruction, IntervalLogger, Load, Phase,
    PrefixMode, PrefixStats, SearchEmbeddingModel, DEFAULT_MAX_TOOL_ROUNDS, ENGINE_INSTRUCTIONS,
    TERMINATE_ALL_NEXT_STEP,
};
use hanzo_ml::Device;
use hf_hub::Cache;
pub use lora::Ordering;
pub use pipeline::measured::Role as ArtifactRole;
pub use pipeline::ModelCategory;
pub use pipeline::Pipeline;
pub use pipeline::{
    resolve_paged_prefill_chunk_size, set_paged_prefill_chunk_size,
    DEFAULT_PAGED_PREFILL_CHUNK_SIZE,
};
#[cfg(feature = "pyo3_macros")]
use pyo3::exceptions::PyValueError;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use std::{
    cell::RefCell,
    fs::OpenOptions,
    io::Write,
    sync::{atomic::AtomicBool, Arc, Mutex, RwLock},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc::{channel, Sender};
use tracing::{debug, info, warn};

pub const GIT_REVISION: &str = match option_env!("GIT_REVISION") {
    Some(value) => value,
    None => "unknown",
};

mod cuda;
mod device_map;
mod engine;
mod lora;
mod metal;
pub use metal::moe::{
    cpu_indexed_moe_gemv_reference, cpu_indexed_moe_q4_g64_gemv_reference,
    cpu_indexed_moe_q4_g64_reference, cpu_indexed_moe_reference,
    cpu_indexed_moe_swiglu_combine_reference, dequantize_afq_q4_group64,
    metal_indexed_moe_available, pack_afq_q4_group64, swiglu_elem_f32, MetalDispatchGrid,
    MetalIndexedMoeConfig, MetalIndexedMoeDispatch, ENV_DISABLE_METAL_INDEXED_MOE,
    METAL_INDEXED_MOE_COMBINE_TG, METAL_INDEXED_MOE_Q4_GROUP_SIZE, METAL_INDEXED_MOE_Q4_PER_U32,
    METAL_INDEXED_MOE_ROWS_PER_TG, METAL_INDEXED_MOE_SIMD_WIDTH, METAL_INDEXED_MOE_SOURCE,
};
mod model_loader;
mod moe;
mod ops;
pub mod poi;
pub mod poi_forward;
pub mod poi_graph;
pub mod poi_transcript;
pub mod policy;
pub use policy::{
    clear_default_inference_policy, default_inference_policy, enter_step_policy, logprob_margin,
    logprob_margin_batch, logprob_margin_batch_into, rms_delta_f32, set_default_inference_policy,
    summarize_logprob_margins, InferencePolicy, LogprobMarginSummary, StepPolicyGuard,
};
pub mod recurrence;
pub mod resident_registry;
pub(crate) mod rocm;
mod video_input;
mod vulkan;
pub use model_loader::{
    get_auto_device_map_params, get_model_dtype, get_tgt_non_granular_index, LoaderBuilder,
};
pub use video_input::{sample_frame_indices, smart_nframes, VideoInput, DEFAULT_SAMPLE_FPS};
pub(crate) mod disk_kv_cache;
mod embedding_models;
mod kv_cache;
mod legacy;
pub use kv_cache::{
    active_hybrid_residency_policy, active_kv_phase_policy, apply_rope_in_place,
    compute_effective_rank, compute_page_landmark, compute_sparse_page_hashes,
    estimate_zen7_kv_bytes, estimate_zen7_multitenant_vram, evaluate_multiturn_hybrid_prefix_reuse,
    evaluate_phase_aware_kv_precision, fuse_qsa_and_ttt, fuse_qsa_and_ttt_detailed,
    hash_sparse_page, hybrid_prefix_cache_enabled, is_routed_expert_tensor_name, kai_fusion_weight,
    kai_fusion_weight_with_config, qsa_attend_gathered, score_query_against_landmarks,
    select_top_k_indices_deterministic, set_hybrid_initial_pool_capacity_hint,
    set_hybrid_prefix_cache_override, set_kv_phase_policy_override, unlimited_qsa_sdpa,
    unrotate_rope_in_place, verify_hybrid_prefix_provenance_isolation, ActiveKvView,
    CacheProvenance, CausalStepReport, ConsolidationConfig, ConsolidationOutcome,
    ConsolidatorStats, EvictedE2eChunk, EvictedKvBlock, EvictedLandmark, EvictionAbsorber,
    ExternalVerificationReceipt, FlexOutcome, FrozenLmHead, GdnRecurrentSummary, HybridBudgetDims,
    HybridEvalConfig, HybridMultiturnEvalReport, HybridPrefixCheckpoint, HybridPrefixRadixCache,
    HybridPrefixStats, HybridReplayStep, HybridRequestBinding, HybridResidencyBudget,
    HybridResidencyPolicy, HybridStateCheckpoint, HybridStateContract, JinLatentHealth,
    KaiFusionConfig, KaiFusionOutput, KvPhaseEvalReport, KvPhasePointMetrics, KvPhasePolicy,
    LandmarkEvictionPolicy, LatentCommitEntry, LatentMvccError, LatentWorkspaceMvcc,
    LatentWorkspaceRegistry, LatentWorkspaceState, ManifestGuard, ManifestGuardViolation,
    MultiUserVramReport, NoopEvictionAbsorber, NullSpaceError, NullSpaceProjector,
    NullSpaceProjectorConfig, NullSpaceProjectorDiagnostics, PageId, PageTier,
    PleResidencyController, PleResidencyStats, PleResidencyTier, ProjectionSide, PromotionTier,
    ProvenanceIsolationReport, QsaCacheSnapshotMeta, QuantFormatTag, RecurrentPrecisionFloor,
    RestoreOutcome, RoutedExpertTarget, RoutedExpertWeights, SessionResidencyState,
    SharedPrefixAttachment, SparseExpertNullSpaceConsolidator, SparseKvTierConfig,
    SparseKvTierStats, StagedConsolidation, SummaryStats, TenantWorkspaceId, TieredQsaSelection,
    TieredSparseKvManager, TttAbsorberConfig, TttAnalyticalGradients,
    TttConsolidationExtractionMode, TttE2eCeConfig, TttE2eCeGradients, TttE2eCeReport,
    TttEvictionAbsorber, TttFastWeights, TttFusedAttentionOutput, TttRuntimeState,
    TttWeightsSnapshot, TurnReuseMetrics, UnlimitedQsaAttentionOutput, UnlimitedQsaCache,
    UnlimitedQsaConfig, UnlimitedQsaMemoryEstimate, WriteTargetSpec, Zen7ArchDims,
    DEFAULT_GPU_HOT_BUDGET_BYTES, DEFAULT_HOST_WARM_BUDGET_BYTES, DEFAULT_IDLE_FLEX_THRESHOLD_MS,
    DEFAULT_MIN_FP8_DECODE_CTX, DEFAULT_NVME_COLD_BUDGET_BYTES, DEFAULT_PLE_GPU_BUDGET_BYTES,
    DEFAULT_SPARSE_KV_HOT_PAGES_PER_SESSION, DEFAULT_SPARSE_KV_MIN_OFFLOAD_CONTEXT,
    DEFAULT_SPARSE_KV_PAGE_SIZE, ENV_ENGINE_HYBRID_PREFIX_CACHE,
    ENV_ENGINE_HYBRID_RESIDENCY_POLICY, ENV_ENGINE_IDLE_FLEX_MS, ENV_ENGINE_KV_PHASE_POLICY,
    ENV_ENGINE_SPARSE_KV_HOT_PAGES, ENV_ENGINE_SPARSE_KV_NVME_DIR, ENV_ENGINE_SPARSE_KV_TIER,
    PROTECTED_DENSE_WRITE_PREFIXES,
};
pub use models::compiled_graph::{
    compiled_graph_enabled, detect_hw_profile, dtype_to_quant_format,
    global_compiled_graph_runtime, set_compiled_graph_override, CompiledGraphRuntime,
    CompiledRuntimeStats, PhysicalScratchArena, ScratchArenaStats, Zen7MoeLayerSpec,
    ENV_HANZO_COMPILED_GRAPH,
};
pub mod latent_edit;
pub mod latent_state;
pub use latent_state::{
    FastWeightConfig, FastWeightKind, FastWeightObservation, FastWeightSnapshot, FastWeightState,
    FastWeightUpdateReport, LatentState, LatentStateError, LatentStateHistory,
};
pub mod license;
pub use license::{
    load_and_verify as load_and_verify_license, verify_license, License, LicenseError,
    EXPECTED_APP_ID as LICENSE_EXPECTED_APP_ID, HANZO_LICENSE_PUBKEY,
};
pub mod resonance;
mod search;

mod model_selected;
pub use model_selected::ModelSelected;
pub use toml_selector::{get_toml_selected_model_device_map_params, get_toml_selected_model_dtype};

pub mod adaptive_recovery;
mod amoe;
pub mod attention;
pub use attention::{
    EarlyBudget, LearnedProjection, LsaConfig, LsaGpuSessionCache, LsaSessionCache, RotaryLayout,
};
pub use kv_cache::{
    bounded_logical_positions, map_global_pos_to_logical, rerotate_partial_rope,
    rerotate_partial_rope_neg_delta, AlignedQsaZones, KaiConsolidationDecision, QsaEvictionReport,
    QsaSlidingLayerState, QsaSlidingWindowConfig, Zen8TttConfig, Zen8TttLayerState,
    Zen8TttLayerWeights, Zen8TttOverlay, Zen8TttSnapshot,
};
pub mod bench_stats;
pub mod cluster;
pub mod continual_learning;
mod diagnostics;
pub mod diffusion_models;
pub mod distributed;
pub mod files;
mod gguf;
pub mod layers;
mod layers_masker;
mod layers_utils;
pub mod matformer;
pub mod memory;
mod mla;
mod models;
pub mod network;
pub mod zen;
pub mod zen8;
/// Load a llama-family base model into a `hanzo_train::BaseModel` from an engine-loaded
/// `Llama`, for engine-backed LoRA training.
pub use models::llama_train::load_llama_base_for_training;
pub use models::ngram::ModeServingSession;
pub use models::quantized_zen6::ModelWeights as Zen6ModelWeights;
pub use models::replay_gdn;
pub use models::zen7_loop::{
    is_verbal_self_confidence_metric, AdaptiveRecurrencePolicy, EscalationBudget,
    EscalationDecision, EscalationOutcome, EscalationRunResult, EscalationTelemetryRecord,
    MeasurableEscalationSignal, DEFAULT_ADAPTIVE_PASSES, ENV_ZEN7_ADAPTIVE_L2,
    ENV_ZEN7_ADAPTIVE_L3_EXPERIMENTAL, MAX_ADAPTIVE_EXPERIMENTAL_PASSES,
};
pub use models::{
    zen5, zen7, zen7_adapters, zen7_lora, zen7_merge, zen7_telemetry, zen7_tier2, zen7_train,
    zen_family,
};
pub use zen8::{
    active_zen8_runtime_config, set_zen8_runtime_config_override, DeltaProductConfig,
    DeltaProductSnapshot, DeltaProductState, DeltaProductStepReport, DeltaProductWrite,
    KaiEntropyGateDecision, TttE2eAdaptReport, TttE2eConfig, TttE2eFastWeights, TttE2eGradients,
    TttE2eSnapshot, Zen8GdnForwardHook, Zen8GdnHookSnapshot, Zen8GdnLayerReport, Zen8RuntimeConfig,
    Zen8SessionRuntime, Zen8SessionSnapshot, ENV_HANZO_ZEN8_DELTAPRODUCT_RANK,
    ENV_HANZO_ZEN8_ENABLED, ENV_HANZO_ZEN8_KAI_ENTROPY_THRESHOLD, ENV_HANZO_ZEN8_TTT_E2E_STEPS,
};

/// Load a Zen 7 GGUF model (optionally split across main + PLE GGUF files) with an
/// eager single-slot hybrid cache for offline Stage-1/Stage-2 programmable memory compilation.
pub fn load_zen6_gguf_for_compile(
    gguf_paths: &[std::path::PathBuf],
    device: &hanzo_ml::Device,
    dtype: hanzo_ml::DType,
) -> hanzo_ml::Result<Zen6ModelWeights> {
    use crate::utils::model_config::FromGGUF;
    use std::fs::File;
    let mut files: Vec<File> = gguf_paths
        .iter()
        .map(|p| File::open(p).map_err(hanzo_ml::Error::wrap))
        .collect::<hanzo_ml::Result<_>>()?;
    let mut readers: Vec<&mut File> = files.iter_mut().collect();
    let ct = gguf::Content::from_readers(&mut readers)?;
    let mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync> =
        Box::new(crate::device_map::DummyDeviceMapper {
            nm_device: device.clone(),
        });
    let model = Zen6ModelWeights::from_gguf(
        ct,
        device,
        mapper,
        crate::paged_attention::AttentionImplementation::Eager,
        dtype,
    )?;
    model.reset_single_slot_cache()?;
    Ok(model)
}

/// Load a Zen 7 Safetensors / NVFP4 checkpoint directory with an eager single-slot hybrid cache
/// for first-order LoRA / semantic memory compilation, returning `(model, num_experts)`.
pub fn load_zen7_safetensors_for_compile(
    model_dir: &std::path::Path,
    device: &hanzo_ml::Device,
    dtype: hanzo_ml::DType,
) -> hanzo_ml::Result<(Zen6ModelWeights, usize)> {
    let cfg_path = model_dir.join("config.json");
    let cfg_raw = std::fs::read_to_string(&cfg_path).map_err(hanzo_ml::Error::msg)?;
    let cfg_raw =
        crate::pipeline::QuantizationConfigShim::merge_sibling_hf_quant_config(&cfg_path, cfg_raw)
            .map_err(hanzo_ml::Error::msg)?;
    let cfg: models::zen6::Config = serde_json::from_str(&cfg_raw).map_err(hanzo_ml::Error::msg)?;
    let num_experts = cfg.text().num_experts;
    let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(model_dir)
        .map_err(hanzo_ml::Error::msg)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|s| s.to_str()) == Some("safetensors")
                && !p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                    n.contains(".bak")
                        || n == "adapters.safetensors"
                        || n == "zen7_loop_weights.safetensors"
                })
        })
        .collect();
    shards.sort();
    if shards.is_empty() {
        hanzo_ml::bail!(
            "no model *.safetensors shards found in {}",
            model_dir.display()
        );
    }
    let vb = unsafe {
        hanzo_quant::ShardedSafeTensors::sharded(
            &shards,
            dtype,
            device,
            None,
            std::sync::Arc::new(|_| true),
        )?
    };
    let mapper: Box<dyn crate::device_map::DeviceMapper + Send + Sync> =
        Box::new(crate::device_map::DummyDeviceMapper {
            nm_device: device.clone(),
        });
    let model = Zen6ModelWeights::new(
        &cfg,
        vb,
        &shards,
        mapper,
        crate::paged_attention::AttentionImplementation::Eager,
        dtype,
    )?;
    model.reset_single_slot_cache()?;
    Ok((model, num_experts))
}

/// Preferred Zen 7 alias for [`load_zen6_gguf_for_compile`].
pub use load_zen6_gguf_for_compile as load_zen7_gguf_for_compile;
mod paged_attention;
mod perf_flags;
mod pipeline;
pub mod pipeline_parallel;
pub mod precompile_bridge;
mod prefix_cacher;
pub mod reasoning_parsers;
pub mod remote_fetch;
mod request;
mod response;
pub mod run_record;
mod sampler;
mod scheduler;
mod sequence;
pub mod speculative;
pub mod speech_models;
pub mod structured_output;
mod toml_selector;
mod tools;
mod topology;
mod utils;
pub use utils::{engine_env_bool, engine_env_os, engine_env_var};
pub mod npu;
mod vision_models;
mod xlora_models;
#[cfg(feature = "zap")]
pub mod zap;

pub use diagnostics::{
    check_hf_gated_access, collect_system_info, run_doctor, BuildInfo, CpuInfo, DeviceInfo,
    DoctorCheck, DoctorReport, DoctorStatus, HfConnectivityInfo, MemoryInfo, SystemInfo,
};
mod tuning;
pub use tuning::{
    auto_tune, AutoTuneRequest, AutoTuneResult, FitStatus, QualityTier, TuneCandidate, TuneProfile,
};

pub use amoe::{AnyMoeConfig, AnyMoeExpertType};
pub use device_map::{
    DeviceLayerMapMetadata, DeviceMapMetadata, DeviceMapSetting, LayerDeviceMapper,
};
pub use gguf::{GGUFArchitecture, GGUF_MULTI_FILE_DELIMITER};
pub use hanzo_audio::AudioInput;
pub use hanzo_llm_mcp::{
    AgentPermission, AgentToolApprovalNotifier, AgentToolApprovalRequest, AgentToolKind,
    AgentToolMetadata, AgentToolSource, CalledFunction, CodeExecutionApprovalNotifier,
    CodeExecutionApprovalRequest, CodeExecutionPermission, Function, MultimodalToolCallback, Tool,
    ToolCallContext, ToolCallback, ToolCallbackKind, ToolCallbackWithTool, ToolOutput, ToolType,
};
pub use hanzo_llm_mcp::{
    McpClient, McpClientConfig, McpServerConfig, McpServerSource, McpToolInfo,
};
pub use hanzo_quant::{export_gguf, GgufOutputType, IsqBits, IsqType, MULTI_LORA_DELIMITER};
pub use hanzo_sandbox::{NetworkMode, SandboxPolicy};

/// Python code execution config.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct CodeExecutionConfig {
    /// Defaults to `python3` (`python` on Windows).
    #[serde(default = "default_python_path")]
    pub python_path: std::path::PathBuf,
    /// Per-execution timeout. Defaults to 60s.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// If `None`, a temp dir is created. Otherwise this is the cwd for the model's code.
    #[serde(default)]
    pub working_directory: Option<std::path::PathBuf>,
    /// OS-level sandbox policy. `Some(policy)` enables the platform sandbox
    /// (Linux/macOS) with the given limits; `None` disables it entirely.
    /// The CLI/server layer is responsible for choosing.
    #[serde(default)]
    pub sandbox_policy: Option<hanzo_sandbox::SandboxPolicy>,
    #[serde(default)]
    pub permission: CodeExecutionPermission,
    #[serde(skip)]
    pub approval_callback: Option<CodeExecutionApprovalCallback>,
}

impl std::fmt::Debug for CodeExecutionConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodeExecutionConfig")
            .field("python_path", &self.python_path)
            .field("timeout_secs", &self.timeout_secs)
            .field("working_directory", &self.working_directory)
            .field("sandbox_policy", &self.sandbox_policy)
            .field("permission", &self.permission)
            .field("approval_callback", &self.approval_callback.is_some())
            .finish()
    }
}

#[derive(Clone, Debug)]
pub struct AgentToolApproval {
    pub approval_id: String,
    pub session_id: String,
    pub round: usize,
    pub tool: AgentToolMetadata,
    pub arguments: serde_json::Value,
}

#[derive(Clone, Debug)]
pub struct AgentToolApprovalDecision {
    pub approve: bool,
    pub remember_for_session: bool,
    pub message: Option<String>,
}

impl AgentToolApprovalDecision {
    pub fn approve() -> Self {
        Self {
            approve: true,
            remember_for_session: false,
            message: None,
        }
    }

    pub fn approve_for_session() -> Self {
        Self {
            approve: true,
            remember_for_session: true,
            message: None,
        }
    }

    pub fn deny(message: Option<String>) -> Self {
        Self {
            approve: false,
            remember_for_session: false,
            message,
        }
    }

    pub fn deny_with_message(message: impl Into<String>) -> Self {
        Self {
            approve: false,
            remember_for_session: false,
            message: Some(message.into()),
        }
    }

    pub fn with_remember_for_session(mut self, remember_for_session: bool) -> Self {
        self.remember_for_session = remember_for_session;
        self
    }
}

pub type AgentToolApprovalCallback =
    Arc<dyn Fn(&AgentToolApproval) -> AgentToolApprovalDecision + Send + Sync + 'static>;

pub type AgentToolApprovalFuture =
    Pin<Box<dyn Future<Output = AgentToolApprovalDecision> + Send + 'static>>;
pub type AgentToolApprovalAsyncCallback =
    Arc<dyn Fn(AgentToolApproval) -> AgentToolApprovalFuture + Send + Sync + 'static>;

#[derive(Clone)]
pub enum AgentToolApprovalHandler {
    Sync(AgentToolApprovalCallback),
    Async(AgentToolApprovalAsyncCallback),
}

impl AgentToolApprovalHandler {
    pub fn from_sync(callback: AgentToolApprovalCallback) -> Self {
        Self::Sync(callback)
    }

    pub fn from_async(callback: AgentToolApprovalAsyncCallback) -> Self {
        Self::Async(callback)
    }
}

#[derive(Clone, Debug)]
pub struct CodeExecutionApproval {
    pub approval_id: String,
    pub session_id: String,
    pub code: String,
    pub outputs: Vec<String>,
    pub working_directory: Option<std::path::PathBuf>,
}

pub type CodeExecutionApprovalCallback =
    Arc<dyn Fn(&CodeExecutionApproval) -> bool + Send + Sync + 'static>;

fn default_python_path() -> std::path::PathBuf {
    if cfg!(windows) {
        std::path::PathBuf::from("python")
    } else {
        std::path::PathBuf::from("python3")
    }
}
fn default_timeout_secs() -> u64 {
    60
}

impl Default for CodeExecutionConfig {
    fn default() -> Self {
        Self {
            python_path: default_python_path(),
            timeout_secs: default_timeout_secs(),
            working_directory: None,
            sandbox_policy: None,
            permission: CodeExecutionPermission::Auto,
            approval_callback: None,
        }
    }
}
pub use files::{
    format_from_name, is_text_mime, mime_for_format, File, FileContent, FileSource, FileStore,
    RequestedFile, MODEL_INLINE_BYTES, WIRE_EMBED_LIMIT_BYTES,
};
pub use paged_attention::{MemoryGpuConfig, PagedAttentionConfig, PagedCacheType};
pub use pipeline::hf::{
    force_hf_hub_offline, hf_home_dir, hf_hub_cache_dir, hf_token_path, is_hf_hub_offline,
    probe_hf_repo_files, HF_HUB_OFFLINE_ENV,
};
pub use pipeline::{
    animation_loader, chat_template::ChatTemplate, expand_isq_value, parse_isq_value,
    parse_uqff_shard, resolve_uqff_shorthand, AdapterPaths, AnimationComponents, AnimationLoader,
    AnimationLoaderType, AnimationModelLoader, AnimationModelPaths, AnimationPipeline,
    AnyMoeLoader, AnyMoePipeline, AutoDeviceMapParams, AutoLoader, AutoLoaderBuilder,
    DiffusionGenerationParams, DiffusionLoader, DiffusionLoaderBuilder, DiffusionLoaderType,
    DitComponents, EchoMimicV3Loader, EmbeddingLoader, EmbeddingLoaderBuilder, EmbeddingLoaderType,
    EmbeddingModelPaths, EmbeddingSpecificConfig, GGMLLoader, GGMLLoaderBuilder,
    GGMLSpecificConfig, GGUFLoader, GGUFLoaderBuilder, GGUFSpecificConfig, GemmaLoader,
    Idefics2Loader, IsqOrganization, LLaVALoader, LLaVANextLoader, LlamaLoader, Loader,
    LocalModelPaths, LoraAdapterPaths, MistralLoader, MixtralLoader, Modalities, ModelKind,
    ModelPaths, MultimodalLoader, MultimodalLoaderBuilder, MultimodalLoaderType,
    MultimodalPromptPrefixer, MultimodalSpecificConfig, MuseTalkAnimationLoader,
    MuseTalkComponents, NormalLoader, NormalLoaderBuilder, NormalLoaderType, NormalSpecificConfig,
    Phi2Loader, Phi3Loader, Phi3VLoader, Qwen2Loader, SpeechLoader, SpeechPipeline,
    Starcoder2Loader, SupportedModality, TokenSource, UQFF_MULTI_FILE_DELIMITER,
};
pub use precompile_bridge::{
    embed, embedding_engine_registered, engine_handle, infer, inference_engine_registered,
    parse_model_spec, register_engine, EngineError,
};
pub use request::{
    ApproximateUserLocation, Constraint, DetokenizationRequest, ImageGenerationResponseFormat,
    LlguidanceGrammar, MessageContent, NormalRequest, ReasoningEffort, Request, RequestMessage,
    SearchContextSize, TokenizationRequest, WebSearchOptions, WebSearchUserLocation,
};
pub use response::*;
pub use rocm::device_info::{
    classify_rocm_device, log_selected_rocm_device, parse_kfd_topology, parse_rocm_smi_output,
    query_rocm_device_info, rocm_device_info, KfdNodeInfo, RocmDeviceInfo, RocmSmiEntry,
};
pub use rocm::moe::{
    cpu_rocm_safe_cmp_mask, cpu_rocm_safe_max_reduce, rocm_cpu_indexed_moe_q4_g64_reference,
    rocm_cpu_indexed_moe_reference, rocm_indexed_moe_available, rocm_wavefront_size_for_arch,
    RocmDispatchGrid, RocmIndexedMoeConfig, RocmIndexedMoeDispatch, RocmSafeCmpOp,
    ENV_DISABLE_ROCM_INDEXED_MOE, ROCM_INDEXED_MOE_COMBINE_BLOCK, ROCM_INDEXED_MOE_Q4_GROUP_SIZE,
    ROCM_INDEXED_MOE_Q4_PER_U32, ROCM_INDEXED_MOE_ROWS_PER_BLOCK, ROCM_INDEXED_MOE_SOURCE,
    ROCM_INDEXED_MOE_WAVEFRONT_CDNA, ROCM_INDEXED_MOE_WAVEFRONT_RDNA,
};
pub use sampler::{
    CustomLogitsProcessor, DrySamplingParams, ModelGenerationDefaults, SamplingParams, StopTokens,
    TopLogprob,
};
pub use scheduler::{DefaultSchedulerMethod, SchedulerConfig};
pub use search::{SearchCallback, SearchFunctionParameters, SearchResult};
use serde::Serialize;
pub use speculative::{MtpConfig, SpeculativeConfig};
pub use speech_models::{utils as speech_utils, SpeechGenerationConfig, SpeechLoaderType};
pub use structured_output::{validate_structured_json, STRUCTURED_OUTPUT_INVALID_PREFIX};
use tokio::runtime::Runtime;
use toml_selector::{TomlLoaderArgs, TomlSelector};
pub use tools::{
    ToolCallResponse, ToolCallType, ToolCallbacks, ToolChoice, ToolStreamState, ToolStreamStep,
    FORCED_CALL_DECLINED,
};
pub use topology::{LayerTopology, Topology};
pub use utils::debug::{
    default_hanzo_filter, initialize_hanzo_logging, initialize_logging,
    initialize_logging_with_filter, LogVerbosity,
};
pub use utils::memory_admission;
pub use utils::memory_usage::MemoryUsage;
pub use utils::normal::{
    cuda_device_compute_cap, cuda_device_selection_info, log_selected_cuda_device,
    CudaDeviceSelectionInfo, ModelDType, TryIntoDType,
};
pub use utils::{paged_attn_default, paged_attn_supported, using_flash_attn};
pub use vulkan::device_info::{
    classify_intel_arch, log_selected_vulkan_device, vulkan_device_info, IntelGpuArch,
    VulkanCoopMatCaps, VulkanDeviceInfo, VulkanDeviceType, VulkanVendor, VENDOR_ID_AMD,
    VENDOR_ID_APPLE, VENDOR_ID_ARM, VENDOR_ID_INTEL, VENDOR_ID_NVIDIA, VENDOR_ID_QUALCOMM,
};

// re-export llguidance for easier LlguidanceGrammar construction
pub use llguidance;

/// `true` if `DEBUG=1`
pub(crate) static DEBUG: AtomicBool = AtomicBool::new(false);
pub static GLOBAL_HF_CACHE: OnceLock<Cache> = OnceLock::new();

/// Configuration for creating an engine instance
#[derive(Clone)]
pub struct EngineConfig {
    pub no_kv_cache: bool,
    pub no_prefix_cache: bool,
    pub prefix_cache_n: usize,
    pub disable_eos_stop: bool,
    pub throughput_logging_enabled: bool,
    pub search_embedding_model: Option<SearchEmbeddingModel>,
    pub search_callback: Option<Arc<SearchCallback>>,
    pub tool_callbacks: tools::ToolCallbacksWithTools,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            no_kv_cache: false,
            no_prefix_cache: false,
            prefix_cache_n: 16,
            disable_eos_stop: false,
            throughput_logging_enabled: true,
            search_embedding_model: None,
            search_callback: None,
            tool_callbacks: HashMap::new(),
        }
    }
}

/// Configuration for adding a model to Hanzo
#[derive(Clone)]
pub struct AddModelConfig {
    pub engine_config: EngineConfig,
    pub mcp_client_config: Option<McpClientConfig>,
    /// Optional loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub loader_config: Option<ModelLoaderConfig>,
    pub code_exec_config: Option<CodeExecutionConfig>,
}

impl AddModelConfig {
    pub fn new(engine_config: EngineConfig) -> Self {
        Self {
            engine_config,
            mcp_client_config: None,
            loader_config: None,
            code_exec_config: None,
        }
    }

    pub fn with_mcp_config(mut self, mcp_config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(mcp_config);
        self
    }

    pub fn with_code_execution(mut self, config: CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    /// Set the loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub fn with_loader_config(mut self, loader_config: ModelLoaderConfig) -> Self {
        self.loader_config = Some(loader_config);
        self
    }
}

/// This engine's version.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone)]
pub struct Config {
    pub kind: ModelKind,
    pub device: Device,
    pub category: ModelCategory,
    pub modalities: Modalities,
    pub max_seq_len: Option<usize>,
    pub generation_defaults: Option<ModelGenerationDefaults>,
    /// The longest sequence the engine admits: the model's window, or the paged KV pool when
    /// that is smaller.
    pub context: Option<usize>,
    /// Sequences the scheduler runs at once.
    pub slots: usize,
    /// The speculative proposer attached at load.
    pub drafter: Option<speculative::SpeculativeAttachInfo>,
    /// The sparse-attention indexer's key budget per query, for a model that carries one.
    pub indexer_budget: Option<usize>,
    /// The chat template requests are rendered with.
    pub chat_template: Option<Arc<ChatTemplate>>,
    /// Token ids the tokenizer knows, added tokens included; `None` without a tokenizer.
    pub vocab_size: Option<usize>,
    /// Recurrent loop limits when compatible loop weights are attached; `None` when unlooped.
    pub recurrence_limits: Option<recurrence::Limits>,
    /// Trained pass count of attached loop weights (e.g. `3`); `None` when unlooped.
    pub recurrence_trained_passes: Option<usize>,
    /// Number of decoder layers inside the looped core span (`core_end - core_start`).
    pub recurrence_span_layers: Option<usize>,
    /// Minimum KV sequence length at which LSA sparse attention triggers (`None` if disabled).
    pub lsa_min_trigger: Option<usize>,
    /// `true` when this pipeline natively implements masked-diffusion generation (e.g. LLaDA).
    pub masked_diffusion_supported: bool,
}

/// Configuration for recreating a model loader when reloading an unloaded model.
/// This captures the essential parameters needed to reconstruct a loader.
#[derive(Clone)]
pub struct ModelLoaderConfig {
    /// The model selection configuration (Plain, GGUF, Multimodal, etc.)
    pub model_selected: ModelSelected,
    /// Source of the HF token
    pub token_source: TokenSource,
    /// Optional HF revision
    pub hf_revision: Option<String>,
    /// Model data type
    pub dtype: ModelDType,
    /// Device to load the model on
    pub device: Device,
    /// Device mapping setting
    pub device_map_setting: DeviceMapSetting,
    /// In-situ quantization type
    pub isq: Option<IsqType>,
    /// Paged attention configuration
    pub paged_attn_config: Option<PagedAttentionConfig>,
    /// Whether to suppress logging during loading
    pub silent: bool,
    /// Chat template override
    pub chat_template: Option<String>,
    /// Explicit Jinja template path
    pub jinja_explicit: Option<String>,
    /// Optional speculative decoding attachment to recreate after reload.
    pub mtp_config: Option<MtpConfig>,
}

/// State preserved when a model is unloaded.
/// This contains all the information needed to reload the model on demand.
#[derive(Clone)]
pub struct UnloadedModelState {
    /// Configuration to recreate the loader
    pub loader_config: ModelLoaderConfig,
    /// Scheduler configuration
    pub scheduler_config: SchedulerConfig,
    /// Engine configuration
    pub engine_config: EngineConfig,
    /// MCP client configuration
    pub mcp_client_config: Option<McpClientConfig>,
    /// Model category (Text, Multimodal, etc.)
    pub category: ModelCategory,
    /// Model metadata configuration
    pub hanzo_config: Config,
}

/// Internal structure to hold per-engine state
struct EngineInstance {
    sender: Sender<Request>,
    engine_handler: JoinHandle<()>,
    /// What the loader opened, hashed at load. `None` for a pipeline that does not measure.
    measured: Option<Arc<pipeline::Measured>>,
    reboot_state: RebootState,
    config: Config,
    category: ModelCategory,
    logger: Arc<IntervalLogger>,
    /// Shared with the engine so the SDK/HTTP layer can read/write sessions out of band.
    session_store: Arc<std::sync::Mutex<engine::agentic_session::AgenticSessionStore>>,
    /// Shared with the engine for fetch-by-id from the SDK/HTTP layer.
    pub(crate) file_store: files::FileStore,
    /// Shared MVCC handle to the model's programmable memory overlay (if supported, e.g. Zen 7 PLE).
    memory_overlay: Option<memory::LiveMemoryOverlayHandle>,
}

impl Drop for EngineInstance {
    fn drop(&mut self) {
        // Free decode graphs (they capture the engine thread's cuTile modules) before it exits when `sender` drops.
        if let Ok(pipeline) = self.reboot_state.pipeline.try_lock() {
            pipeline.cleanup_cuda_graphs();
        }
    }
}

/// The Hanzo struct handles sending requests to multiple engines.
/// It is the core multi-threaded component of Hanzo Engine, and uses `mpsc`
/// `Sender` and `Receiver` primitives to send and receive requests to the
/// appropriate engine based on model ID.
///
/// ## Lock Ordering Convention
///
/// This struct uses multiple `RwLock`s. To prevent deadlocks, locks must be
/// acquired in this order:
/// 1. `reloading_models`
/// 2. `engines`
/// 3. `unloaded_models`
/// 4. `default_engine_id`
/// 5. `model_aliases`
///
/// Use scope-based lock management and explicit `drop()` calls.
pub struct Hanzo {
    engines: RwLock<HashMap<String, EngineInstance>>,
    /// Models that have been unloaded but can be reloaded on demand
    unloaded_models: RwLock<HashMap<String, UnloadedModelState>>,
    /// Models currently being reloaded (to prevent concurrent reloads)
    reloading_models: RwLock<HashSet<String>>,
    default_engine_id: RwLock<Option<String>>,
    /// Alternate IDs that resolve to primary model IDs.
    model_aliases: RwLock<HashMap<String, String>>,
    /// Adapter-backed virtual model SKUs (`"zen7-coder"`, `"zen7-cyber"`) routed to one shared
    /// resident base model engine (`"zen7"`).
    adapter_models: RwLock<HashMap<String, String>>,
    /// The files each registered adapter SKU (or compressed delta) was measured from, so its
    /// identity differs from the base it shares.
    adapter_files: RwLock<HashMap<String, Vec<pipeline::measured::Opened>>>,
    log: Option<String>,
    id: String,
    creation_time: u64,
    next_request_id: Mutex<RefCell<usize>>,
}

#[derive(Clone)]
struct RebootState {
    pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
    method: SchedulerConfig,
    no_kv_cache: bool,
    no_prefix_cache: bool,
    prefix_cache_n: usize,
    disable_eos_stop: bool,
    throughput_logging_enabled: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
    search_callback: Option<Arc<search::SearchCallback>>,
    tool_callbacks: tools::ToolCallbacksWithTools,
    mcp_client_config: Option<McpClientConfig>,
    /// Optional loader config for reloading after unload
    loader_config: Option<ModelLoaderConfig>,
}

/// Model status for loaded/unloaded state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStatus {
    Loaded,
    Unloaded,
    Reloading,
}

impl std::fmt::Display for ModelStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelStatus::Loaded => write!(f, "loaded"),
            ModelStatus::Unloaded => write!(f, "unloaded"),
            ModelStatus::Reloading => write!(f, "reloading"),
        }
    }
}

#[derive(Debug)]
pub enum Error {
    EnginePoisoned,
    SenderPoisoned,
    /// The requested model was not found (neither loaded nor unloaded)
    ModelNotFound(String),
    /// The model is currently being reloaded
    ModelReloading(String),
    /// Failed to reload the model
    ReloadFailed(String),
    /// Model does not have loader config for reloading
    NoLoaderConfig(String),
    /// Model is already loaded
    ModelAlreadyLoaded(String),
    /// Model is already unloaded
    ModelAlreadyUnloaded(String),
    /// Other error with a message.
    Other(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self)
    }
}

impl std::error::Error for Error {}

#[cfg(feature = "pyo3_macros")]
impl From<Error> for pyo3::PyErr {
    fn from(value: Error) -> Self {
        PyValueError::new_err(format!("{value:?}"))
    }
}

/// The Builder takes the pipeline and a scheduler method and constructs
/// an Engine and a Hanzo instance. The Engine runs on a separate thread, and the Hanzo
/// instance stays on the calling thread.
pub struct Builder {
    pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
    method: SchedulerConfig,
    model_id_override: Option<String>,
    log: Option<String>,
    no_kv_cache: Option<bool>,
    no_prefix_cache: Option<bool>,
    prefix_cache_n: Option<usize>,
    disable_eos_stop: Option<bool>,
    throughput_logging_enabled: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
    search_callback: Option<Arc<SearchCallback>>,
    tool_callbacks: tools::ToolCallbacksWithTools,
    mcp_client_config: Option<McpClientConfig>,
    loader_config: Option<ModelLoaderConfig>,
    code_exec_config: Option<CodeExecutionConfig>,
}

impl Builder {
    /// Creates a new builder with the given pipeline, scheduler method, logging flag,
    /// and optional embedding model for web search. To override the search callback,
    /// use `.with_search_callback(...)` on the builder.
    pub fn new(
        pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        method: SchedulerConfig,
        throughput_logging: bool,
        search_embedding_model: Option<SearchEmbeddingModel>,
    ) -> Self {
        Self {
            pipeline,
            method,
            model_id_override: None,
            log: None,
            no_kv_cache: None,
            no_prefix_cache: None,
            prefix_cache_n: None,
            disable_eos_stop: None,
            throughput_logging_enabled: throughput_logging,
            search_embedding_model,
            search_callback: None,
            tool_callbacks: HashMap::new(),
            mcp_client_config: None,
            loader_config: None,
            code_exec_config: None,
        }
    }

    /// Override the model ID used by Hanzo. Defaults to the pipeline name.
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id_override = Some(model_id.into());
        self
    }

    /// Set the loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub fn with_loader_config(mut self, loader_config: ModelLoaderConfig) -> Self {
        self.loader_config = Some(loader_config);
        self
    }
    pub fn with_log(mut self, log: String) -> Self {
        self.log = Some(log);
        self
    }
    pub fn with_opt_log(mut self, log: Option<String>) -> Self {
        self.log = log;
        self
    }
    pub fn with_no_kv_cache(mut self, no_kv_cache: bool) -> Self {
        self.no_kv_cache = Some(no_kv_cache);
        self
    }
    pub fn with_no_prefix_cache(mut self, no_prefix_cache: bool) -> Self {
        self.no_prefix_cache = Some(no_prefix_cache);
        self
    }
    pub fn with_prefix_cache_n(mut self, prefix_cache_n: usize) -> Self {
        self.prefix_cache_n = Some(prefix_cache_n);
        self
    }
    pub fn with_disable_eos_stop(mut self, disable_eos_stop: bool) -> Self {
        self.disable_eos_stop = Some(disable_eos_stop);
        self
    }

    /// Use a custom callback to gather search results.
    pub fn with_search_callback(mut self, search_callback: Arc<SearchCallback>) -> Self {
        self.search_callback = Some(search_callback);
        self
    }

    /// Register a custom callback for the specified tool name.
    pub fn with_tool_callback(
        mut self,
        name: impl Into<String>,
        tool_callback: Arc<ToolCallback>,
    ) -> Self {
        let name = name.into();
        // Wrap bare callback with a minimal tool definition.
        self.tool_callbacks.insert(
            name.clone(),
            ToolCallbackWithTool {
                callback: ToolCallbackKind::Text(tool_callback),
                tool: Tool {
                    tp: ToolType::Function,
                    function: Function {
                        description: None,
                        name,
                        parameters: None,
                        strict: None,
                    },
                },
            },
        );
        self
    }

    /// Register a custom callback with its associated Tool definition. The Tool will be
    /// automatically added to requests when tool callbacks are active.
    pub fn with_tool_callback_and_tool(
        mut self,
        name: impl Into<String>,
        tool_callback: Arc<ToolCallback>,
        tool: Tool,
    ) -> Self {
        let name = name.into();
        self.tool_callbacks.insert(
            name,
            ToolCallbackWithTool {
                callback: ToolCallbackKind::Text(tool_callback),
                tool,
            },
        );
        self
    }

    /// Register a pre-built tool callback with its Tool definition.
    pub fn with_tool_callback_with_tool(
        mut self,
        name: impl Into<String>,
        callback_with_tool: ToolCallbackWithTool,
    ) -> Self {
        self.tool_callbacks.insert(name.into(), callback_with_tool);
        self
    }

    /// Configure MCP client to connect to external MCP servers.
    pub fn with_mcp_client(mut self, config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(config);
        self
    }

    /// Enable Python code execution. **Security**: lets the model run arbitrary code on the host with full network and filesystem access.
    pub fn with_code_execution(mut self, config: CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    pub async fn build(self) -> Arc<Hanzo> {
        Hanzo::new(self).await
    }
}

impl Hanzo {
    /// Ask every engine to cancel its running and queued sequences on its next step. Queued
    /// prompts are answered with an error; running ones finish as cancelled. Never blocks.
    pub fn cancel_all_sequences(&self) {
        if let Ok(engines) = self.engines.read() {
            for engine in engines.values() {
                let _ = engine.sender.try_send(Request::TerminateAllSeqsNextStep);
            }
        }
    }
}

impl Drop for Hanzo {
    fn drop(&mut self) {
        // Terminate all engines
        if let Ok(engines) = self.engines.read() {
            for engine in engines.values() {
                // Use try_send instead of blocking_send to avoid runtime panics
                let _ = engine.sender.try_send(Request::Terminate);
            }
        }
    }
}

impl Hanzo {
    /// Create an engine instance with the given configuration
    fn create_engine_instance(
        pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        method: SchedulerConfig,
        config: EngineConfig,
        reboot_state: RebootState,
    ) -> Result<EngineInstance, String> {
        let (tx, rx) = channel(10_000);

        let pipeline_guard = pipeline.try_lock().unwrap();
        let category = pipeline_guard.category();
        let metadata = pipeline_guard.get_metadata();
        let kind = metadata.kind.clone();
        let device = pipeline_guard.device();
        let modalities = metadata.modalities.clone();
        let (max_seq_len, context) = match &category {
            ModelCategory::Diffusion | ModelCategory::Speech => (None, None),
            _ => (Some(metadata.max_seq_len), Some(metadata.context_len())),
        };
        let generation_defaults = pipeline_guard.generation_defaults();
        let encoder_cache_counters = pipeline_guard.encoder_cache_counters();
        let drafter = pipeline_guard.drafter();
        let indexer_budget = pipeline_guard.indexer_budget();
        let chat_template = pipeline_guard.get_chat_template();
        let vocab_size = pipeline_guard
            .tokenizer()
            .map(|tokenizer| tokenizer.get_vocab_size(true));
        let memory_overlay = pipeline_guard.memory_overlay_handle();
        let recurrence_limits = pipeline_guard.recurrence();
        let recurrence_trained_passes = pipeline_guard.recurrence_trained_passes();
        let recurrence_span_layers = pipeline_guard.recurrence_span_layers();
        let masked_diffusion_supported = pipeline_guard.is_masked_diffusion();
        let lsa_min_trigger = attention::LsaConfig::global().map(|c| c.min_trigger());
        let measured = pipeline_guard.measured();
        if let Some(m) = &measured {
            m.unchanged().map_err(|e| e.to_string())?;
        }
        drop(pipeline_guard);
        let slots = method.max_seqs();

        // cuTile kernels JIT-compile into a thread-local cache, so warmup must run on the engine thread.
        #[cfg(feature = "cutile")]
        let warmup_device = device.clone();

        let logger = Arc::new(IntervalLogger::new(
            Duration::from_secs(5),
            encoder_cache_counters,
        ));
        let logger_for_engine = logger.clone();

        info!("Pipeline input modalities are {:?}", &modalities.input);
        info!("Pipeline output modalities are {:?}", &modalities.output);

        let hanzo_config = Config {
            kind,
            device,
            category: category.clone(),
            modalities,
            max_seq_len,
            generation_defaults,
            context,
            slots,
            drafter,
            indexer_budget,
            chat_template,
            vocab_size,
            recurrence_limits,
            recurrence_trained_passes,
            recurrence_span_layers,
            lsa_min_trigger,
            masked_diffusion_supported,
        };

        // Shared between engine and EngineInstance so the SDK/HTTP API
        // can access sessions without going through the request channel.
        let session_store = Arc::new(std::sync::Mutex::new(
            engine::agentic_session::AgenticSessionStore::new(),
        ));
        let session_store_for_engine = Arc::clone(&session_store);
        let file_store = files::FileStore::new();
        let file_store_for_engine = file_store.clone();

        let tx_for_engine = tx.clone();
        let engine_handler = thread::spawn(move || {
            #[cfg(feature = "metal")]
            objc::rc::autoreleasepool(move || {
                let rt = Runtime::new().unwrap();
                rt.block_on(async move {
                    file_store_for_engine.spawn_cleanup_task();
                    let engine = Engine::new(
                        tx_for_engine,
                        rx,
                        pipeline,
                        method,
                        config.no_kv_cache,
                        config.no_prefix_cache,
                        config.prefix_cache_n,
                        config.disable_eos_stop,
                        config.throughput_logging_enabled,
                        config.search_embedding_model,
                        config.search_callback.clone(),
                        config.tool_callbacks.clone(),
                        logger_for_engine,
                        session_store_for_engine,
                        file_store_for_engine,
                    )
                    .expect("Engine creation failed.");
                    #[cfg(feature = "cutile")]
                    if let Err(err) = hanzo_quant::cutile::warmup_moe_kernels(&warmup_device) {
                        warn!("Failed to warm up cuTile MoE kernels: {err}");
                    }
                    Arc::new(engine).run().await;
                })
            });

            #[cfg(not(feature = "metal"))]
            {
                let rt = Runtime::new().unwrap();
                rt.block_on(async move {
                    file_store_for_engine.spawn_cleanup_task();
                    let engine = Engine::new(
                        tx_for_engine,
                        rx,
                        pipeline,
                        method,
                        config.no_kv_cache,
                        config.no_prefix_cache,
                        config.prefix_cache_n,
                        config.disable_eos_stop,
                        config.throughput_logging_enabled,
                        config.search_embedding_model,
                        config.search_callback.clone(),
                        config.tool_callbacks.clone(),
                        logger_for_engine,
                        session_store_for_engine,
                        file_store_for_engine,
                    )
                    .expect("Engine creation failed.");
                    #[cfg(feature = "cutile")]
                    if let Err(err) = hanzo_quant::cutile::warmup_moe_kernels(&warmup_device) {
                        warn!("Failed to warm up cuTile MoE kernels: {err}");
                    }
                    Arc::new(engine).run().await;
                })
            }
        });

        Ok(EngineInstance {
            sender: tx,
            measured,
            engine_handler,
            reboot_state,
            config: hanzo_config,
            category,
            logger,
            session_store,
            file_store,
            memory_overlay,
        })
    }

    /// Initialize MCP and code-execution tool callbacks and merge them into `tool_callbacks`.
    /// Used by both `Builder::new` and `add_model` so dynamically added models pick up
    /// the same external tools as the boot-time model.
    async fn init_external_tool_callbacks(
        #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))] pipeline: &Arc<
            tokio::sync::Mutex<dyn Pipeline>,
        >,
        tool_callbacks: &mut tools::ToolCallbacksWithTools,
        mcp_client_config: Option<&McpClientConfig>,
        #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))]
        code_exec_config: Option<&CodeExecutionConfig>,
    ) {
        if let Some(config) = mcp_client_config {
            let mut mcp_client = McpClient::new(config.clone());
            let total_servers = config.servers.len();

            match mcp_client.initialize().await {
                Ok(()) => {
                    let mcp_callbacks_with_tools = mcp_client.get_tool_callbacks_with_tools();
                    let tools_count = mcp_callbacks_with_tools.len();

                    for (name, callback_with_tool) in mcp_callbacks_with_tools {
                        tool_callbacks.insert(name.clone(), callback_with_tool.clone());
                    }

                    if tools_count == 0 {
                        warn!(
                            "MCP client initialized but no tools were registered from {} servers",
                            total_servers
                        );
                    } else {
                        info!(
                            "MCP client initialized successfully with {} tools from {} servers",
                            tools_count, total_servers
                        );
                    }
                }
                Err(e) => {
                    warn!(
                        "Failed to initialize MCP client with {} configured servers: {}",
                        total_servers, e
                    );
                    warn!("Continuing without MCP functionality. Check your MCP configuration and server availability.");
                }
            }
        }

        #[cfg(feature = "code-execution")]
        if let Some(code_exec_cfg) = code_exec_config {
            let approval_callback = code_exec_cfg.approval_callback.as_ref().map(|callback| {
                let callback = Arc::clone(callback);
                Arc::new(move |approval: &hanzo_code_exec::CodeExecutionApproval| {
                    let approval = CodeExecutionApproval {
                        approval_id: approval.approval_id.clone(),
                        session_id: approval.session_id.clone(),
                        code: approval.code.clone(),
                        outputs: approval.outputs.clone(),
                        working_directory: approval.working_directory.clone(),
                    };
                    callback(&approval)
                }) as Arc<hanzo_code_exec::CodeExecutionApprovalCallback>
            });
            let exec_config = hanzo_code_exec::CodeExecutionConfig {
                python_path: code_exec_cfg.python_path.clone(),
                timeout_secs: code_exec_cfg.timeout_secs,
                working_directory: code_exec_cfg.working_directory.clone(),
                sandbox_policy: code_exec_cfg.sandbox_policy.clone(),
                permission: match code_exec_cfg.permission {
                    CodeExecutionPermission::Auto => hanzo_code_exec::CodeExecutionPermission::Auto,
                    CodeExecutionPermission::Ask => hanzo_code_exec::CodeExecutionPermission::Ask,
                    CodeExecutionPermission::Deny => hanzo_code_exec::CodeExecutionPermission::Deny,
                },
                approval_callback,
            };
            match hanzo_code_exec::CodeExecutionManager::new(exec_config).await {
                Ok(manager) => {
                    let input_modalities: Vec<hanzo_code_exec::InputModality> = {
                        let pipe = get_mut_arcmutex!(pipeline);
                        pipe.get_metadata()
                            .modalities
                            .input
                            .iter()
                            .filter_map(|m| match m {
                                pipeline::SupportedModality::Text => {
                                    Some(hanzo_code_exec::InputModality::Text)
                                }
                                pipeline::SupportedModality::Vision => {
                                    Some(hanzo_code_exec::InputModality::Vision)
                                }
                                pipeline::SupportedModality::Audio => {
                                    Some(hanzo_code_exec::InputModality::Audio)
                                }
                                pipeline::SupportedModality::Video => {
                                    Some(hanzo_code_exec::InputModality::Video)
                                }
                                _ => None,
                            })
                            .collect()
                    };
                    let effective = manager.effective_protection();
                    let network = manager.network_mode();
                    let callbacks = manager.get_tool_callbacks(&input_modalities);
                    let count = callbacks.len();
                    for (name, cb) in callbacks {
                        tool_callbacks.insert(name, cb);
                    }
                    warn!("============================================================");
                    warn!("  CODE EXECUTION IS ENABLED");
                    warn!("  The model can execute arbitrary Python code on this machine.");
                    if effective.any() {
                        let fs = if effective.fs_isolated {
                            "workdir + system libs only"
                        } else {
                            "NOT restricted"
                        };
                        let net = if effective.network_isolated {
                            match network {
                                Some(hanzo_sandbox::NetworkMode::None) => "denied",
                                Some(hanzo_sandbox::NetworkMode::Loopback) => "loopback only",
                                _ => "NOT restricted",
                            }
                        } else {
                            "NOT restricted"
                        };
                        warn!(
                            "  Sandbox: on. Filesystem: {fs}. Network: {net}. rlimits: {}.",
                            if effective.rlimits_applied {
                                "applied"
                            } else {
                                "not applied"
                            }
                        );
                        if !effective.fs_isolated || !effective.network_isolated {
                            warn!("  Some layers are inactive on this host. Use --sandbox on to make missing layers a hard error.");
                        }
                    } else {
                        warn!("  Sandbox: OFF. Network and filesystem are NOT restricted.");
                        warn!("  Pass a sandbox_policy (or --sandbox on at the CLI) to enable isolation.");
                    }
                    warn!("  See: https://hanzoai.github.io/engine/reference/sandbox/");
                    warn!("============================================================");
                    info!("Code execution initialized with {count} tools");
                }
                Err(e) => {
                    warn!("Failed to initialize code execution: {e}");
                    warn!("Continuing without code execution functionality.");
                }
            }
        }
    }

    async fn new(config: Builder) -> Arc<Self> {
        info!("git revision: {GIT_REVISION}");
        let Builder {
            pipeline,
            method,
            model_id_override,
            log,
            no_kv_cache,
            no_prefix_cache,
            prefix_cache_n,
            disable_eos_stop,
            throughput_logging_enabled,
            search_embedding_model,
            search_callback,
            mut tool_callbacks,
            mcp_client_config,
            loader_config,
            #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))]
            code_exec_config,
        } = config;

        let device = get_mut_arcmutex!(pipeline).device();
        hanzo_quant::cublaslt::maybe_init_cublas_lt_wrapper(device.clone());

        let no_kv_cache = no_kv_cache.unwrap_or(false);
        let no_prefix_cache = no_prefix_cache.unwrap_or(false);
        let prefix_cache_n = prefix_cache_n.unwrap_or(16);
        let disable_eos_stop = disable_eos_stop.unwrap_or(false);

        Self::init_external_tool_callbacks(
            &pipeline,
            &mut tool_callbacks,
            mcp_client_config.as_ref(),
            code_exec_config.as_ref(),
        )
        .await;

        let reboot_state = RebootState {
            pipeline: pipeline.clone(),
            method: method.clone(),
            no_kv_cache,
            no_prefix_cache,
            prefix_cache_n,
            disable_eos_stop,
            throughput_logging_enabled,
            search_embedding_model,
            search_callback: search_callback.clone(),
            tool_callbacks: tool_callbacks.clone(),
            mcp_client_config: mcp_client_config.clone(),
            loader_config,
        };

        let engine_config = EngineConfig {
            no_kv_cache,
            no_prefix_cache,
            prefix_cache_n,
            disable_eos_stop,
            throughput_logging_enabled,
            search_embedding_model,
            search_callback,
            tool_callbacks,
        };

        let engine_instance =
            Self::create_engine_instance(pipeline.clone(), method, engine_config, reboot_state)
                .expect("Failed to create engine instance");

        let pipeline_name = pipeline.try_lock().unwrap().name();
        let (id, alias_map) = match model_id_override {
            Some(override_id) => {
                let mut alias_map = HashMap::new();
                if override_id != pipeline_name {
                    alias_map.insert(pipeline_name.clone(), override_id.clone());
                }
                (override_id, alias_map)
            }
            None => (pipeline_name.clone(), HashMap::new()),
        };

        if distributed::is_daemon() {
            if crate::pipeline_parallel::use_pipeline_parallel() {
                // Pipeline-parallel worker: a stateless layer executor driven by activations
                // arriving on the ring, not by replicated requests.
                let pp_pipeline = pipeline.clone();
                std::thread::spawn(move || {
                    pp_pipeline
                        .blocking_lock()
                        .pipeline_parallel_worker()
                        .expect("Pipeline-parallel worker exited with error");
                });
            } else {
                let request_sender = engine_instance.sender.clone();
                if cfg!(feature = "ring") {
                    // Ring daemon replicator
                    distributed::ring_daemon_replicator(request_sender);
                } else {
                    // NCCL daemon replicator
                    distributed::nccl_daemon_replicator(request_sender);
                }
            }

            #[allow(clippy::empty_loop)]
            loop {}
        }

        // Determine if the current runtime is multi-threaded, as blocking operations are not allowed in single-threaded mode
        let is_multi_threaded = tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() != tokio::runtime::RuntimeFlavor::CurrentThread);

        // Do a dummy run
        if !distributed::is_daemon()
            && is_multi_threaded
            && matches!(
                engine_instance.category,
                ModelCategory::Text | ModelCategory::Multimodal { .. }
            )
        {
            let clone_sender = engine_instance.sender.clone();
            tokio::task::block_in_place(|| {
                let (tx, mut rx) = channel(1);
                let req = Request::Normal(Box::new(NormalRequest {
                    id: 0,
                    messages: RequestMessage::Completion {
                        text: "hello".to_string(),
                        echo_prompt: false,
                        best_of: None,
                    },
                    sampling_params: SamplingParams {
                        max_len: Some(1),
                        ..SamplingParams::deterministic()
                    },
                    response: tx,
                    return_logprobs: false,
                    is_streaming: false,
                    constraint: Constraint::None,
                    suffix: None,
                    tool_choice: None,
                    tools: None,
                    logits_processors: None,
                    return_raw_logits: false,
                    web_search_options: None,
                    enable_code_execution: false,
                    code_execution_permission: None,
                    code_execution_approval_notifier: None,
                    agent_permission: None,
                    agent_approval_handler: None,
                    agent_approval_notifier: None,
                    max_tool_rounds: None,
                    tool_dispatch_url: None,
                    model_id: None,
                    truncate_sequence: false,
                    session_id: None,
                    files: None,
                    cache_salt: None,
                    memory_namespaces: None,
                    memory_banks: None,
                    passes: None,
                    session_memory: None,
                    latent_edit: None,
                    inference_policy: None,
                }));
                debug!("Beginning dummy run.");
                let start = Instant::now();
                clone_sender.blocking_send(req).unwrap();

                // Drain until the first TERMINAL response (success or error).
                // Waiting for the channel to close would park here forever on a
                // non-terminating sequence, blocking the HTTP bind indefinitely.
                let mut received_any = false;
                while let Some(resp) = rx.blocking_recv() {
                    match resp {
                        Response::CompletionDone(_)
                        | Response::CompletionModelError(..)
                        | Response::Done(_)
                        | Response::ModelError(..)
                        | Response::InternalError(_)
                        | Response::ValidationError(_) => {
                            received_any = true;
                            break;
                        }
                        // Intermediate chunks etc: keep draining.
                        _ => {}
                    }
                }

                if received_any {
                    let end = Instant::now();
                    debug!(
                        "Dummy run completed in {}s.",
                        end.duration_since(start).as_secs_f64()
                    );
                } else {
                    warn!("Dummy run failed!");
                }
            });

            // Reset logger counters so the dummy run doesn't pollute stats
            engine_instance.logger.reset();
        }

        // Create engines map with the first engine
        let mut engines = HashMap::new();
        engines.insert(id.clone(), engine_instance);
        std::thread::spawn(|| {
            hash_running_binary();
        });

        Arc::new(Self {
            engines: RwLock::new(engines),
            unloaded_models: RwLock::new(HashMap::new()),
            reloading_models: RwLock::new(HashSet::new()),
            default_engine_id: RwLock::new(Some(id.clone())),
            model_aliases: RwLock::new(alias_map),
            adapter_models: RwLock::new(HashMap::new()),
            adapter_files: RwLock::new(HashMap::new()),
            log,
            id,
            creation_time: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time travel has occurred!")
                .as_secs(),
            next_request_id: Mutex::new(RefCell::new(1)),
        })
    }

    /// Attempts to reboot a specific engine by model_id
    fn reboot_engine(&self, model_id: &str) -> Result<(), Error> {
        let mut engines = self.engines.write().map_err(|_| {
            tracing::warn!("Couldn't get write lock on engines during reboot attempt");
            Error::EnginePoisoned
        })?;

        if let Some(engine_instance) = engines.get(model_id) {
            if !engine_instance.engine_handler.is_finished() {
                tracing::info!("Engine {} already running, returning ok", model_id);
                return Ok(());
            }

            let reboot_state = engine_instance.reboot_state.clone();
            let engine_config = EngineConfig {
                no_kv_cache: reboot_state.no_kv_cache,
                no_prefix_cache: reboot_state.no_prefix_cache,
                prefix_cache_n: reboot_state.prefix_cache_n,
                disable_eos_stop: reboot_state.disable_eos_stop,
                throughput_logging_enabled: reboot_state.throughput_logging_enabled,
                search_embedding_model: reboot_state.search_embedding_model,
                search_callback: reboot_state.search_callback.clone(),
                tool_callbacks: reboot_state.tool_callbacks.clone(),
            };
            let new_engine_instance = Self::create_engine_instance(
                reboot_state.pipeline.clone(),
                reboot_state.method.clone(),
                engine_config,
                reboot_state,
            )
            .map_err(|e| {
                tracing::error!("Failed to create new engine instance: {}", e);
                Error::EnginePoisoned
            })?;

            engines.insert(model_id.to_string(), new_engine_instance);
            tracing::info!("Successfully rebooted engine {}", model_id);
            Ok(())
        } else {
            Err(Error::EnginePoisoned)
        }
    }

    /// Whether the engine thread serving `model_id` (the default engine when `None`) still runs.
    /// A thread that panicked or was told to terminate has finished.
    pub fn engine_alive(&self, model_id: Option<&str>) -> Result<bool, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;
        Ok(!self.engine_dead(&resolved_model_id)?)
    }

    fn engine_dead(&self, model_id: &str) -> Result<bool, Error> {
        let engines = self.engines.read().map_err(|_| {
            tracing::warn!("Couldn't get read lock on engines!");
            Error::EnginePoisoned
        })?;

        if let Some(engine_instance) = engines.get(model_id) {
            Ok(engine_instance.engine_handler.is_finished())
        } else {
            Err(Error::EnginePoisoned)
        }
    }

    /// Get sender for a specific model. If model_id is None, uses default engine.
    /// If the model is unloaded, it will be automatically reloaded before returning the sender.
    pub fn get_sender(&self, model_id: Option<&str>) -> Result<Sender<Request>, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;

        // Check if model is loaded
        let is_loaded = {
            let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
            engines.contains_key(&resolved_model_id)
        };

        if is_loaded {
            // Check if engine is dead and needs reboot
            if self.engine_dead(&resolved_model_id)? {
                tracing::warn!("Engine {} is dead, rebooting", resolved_model_id);
                self.reboot_engine(&resolved_model_id)?
            }

            let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
            if let Some(engine_instance) = engines.get(&resolved_model_id) {
                return Ok(engine_instance.sender.clone());
            }
        }

        // Check if model is unloaded - trigger auto-reload
        let is_unloaded = {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| Error::EnginePoisoned)?;
            unloaded.contains_key(&resolved_model_id)
        };

        if is_unloaded {
            tracing::info!(
                "Model {} is unloaded, triggering auto-reload",
                resolved_model_id
            );
            self.reload_model_blocking(&resolved_model_id)?;

            // After reload, get the sender
            let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
            if let Some(engine_instance) = engines.get(&resolved_model_id) {
                return Ok(engine_instance.sender.clone());
            }
        }

        Err(Error::ModelNotFound(resolved_model_id))
    }

    /// Look up a file across all loaded engines. `None` if missing or expired.
    pub fn find_file(&self, id: &str) -> Option<Arc<files::File>> {
        let engines = self.engines.read().ok()?;
        for instance in engines.values() {
            if let Some(f) = instance.file_store.get(id) {
                return Some(f);
            }
        }
        None
    }

    /// Every non-expired file across all loaded engines, including session-less runs. Order unspecified.
    pub fn list_files(&self) -> Vec<Arc<files::File>> {
        let mut out = Vec::new();
        let Ok(engines) = self.engines.read() else {
            return out;
        };
        for instance in engines.values() {
            out.extend(instance.file_store.list_all());
        }
        out
    }

    /// Returns whether the file existed.
    pub fn remove_file(&self, id: &str) -> bool {
        let Ok(engines) = self.engines.read() else {
            return false;
        };
        for instance in engines.values() {
            if instance.file_store.remove(id) {
                return true;
            }
        }
        false
    }

    /// Agentic session store for `model_id` (or the default model). Returns an `Arc` to lock for inspect/mutate.
    pub fn get_session_store(
        &self,
        model_id: Option<&str>,
    ) -> Result<Arc<std::sync::Mutex<engine::agentic_session::AgenticSessionStore>>, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;
        let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
        engines
            .get(&resolved_model_id)
            .map(|e| Arc::clone(&e.session_store))
            .ok_or(Error::ModelNotFound(resolved_model_id))
    }

    fn get_file_store(&self, model_id: Option<&str>) -> Result<files::FileStore, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;
        let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
        engines
            .get(&resolved_model_id)
            .map(|e| e.file_store.clone())
            .ok_or(Error::ModelNotFound(resolved_model_id))
    }

    /// Export an agentic session by ID. Bundles the session's files (full bodies). `None` if missing.
    pub fn export_session(
        &self,
        model_id: Option<&str>,
        session_id: &str,
    ) -> Result<Option<engine::agentic_session::SerializedSession>, Error> {
        let store = self.get_session_store(model_id)?;
        let exported = {
            let mut guard = store.lock().map_err(|_| Error::SenderPoisoned)?;
            guard
                .export(session_id)
                .map_err(|e| Error::Other(e.to_string()))?
        };
        let Some(mut session) = exported else {
            return Ok(None);
        };
        let file_store = self.get_file_store(model_id)?;
        session.files = file_store
            .list_for_session(session_id)
            .into_iter()
            .map(|arc| (*arc).clone())
            .collect();
        Ok(Some(session))
    }

    /// Replaces any existing session with the same ID. Restores its files into the file store.
    pub fn import_session(
        &self,
        model_id: Option<&str>,
        session_id: String,
        session: engine::agentic_session::SerializedSession,
    ) -> Result<(), Error> {
        let files = session.files.clone();
        let store = self.get_session_store(model_id)?;
        {
            let mut guard = store.lock().map_err(|_| Error::SenderPoisoned)?;
            guard
                .import(session_id.clone(), session)
                .map_err(|e| Error::Other(e.to_string()))?;
        }
        let file_store = self.get_file_store(model_id)?;
        for f in files {
            file_store.insert(f, Some(session_id.clone()));
        }
        Ok(())
    }

    /// Clone the first `num_turns` complete turns from `src` into `dest`. A turn ends at the
    /// first assistant message without `tool_calls`. Used for branching: the new session diverges
    /// cleanly from the truncated prefix, so the branch's later edits don't bleed back.
    pub fn fork_session(
        &self,
        model_id: Option<&str>,
        src_session_id: &str,
        dest_session_id: String,
        num_turns: usize,
    ) -> Result<(), Error> {
        let store = self.get_session_store(model_id)?;
        let mut guard = store.lock().map_err(|_| Error::SenderPoisoned)?;
        guard
            .fork(src_session_id, dest_session_id, num_turns)
            .map_err(|e| Error::Other(e.to_string()))
    }

    /// Delete an agentic session. Returns whether the session existed.
    pub fn delete_session(&self, model_id: Option<&str>, session_id: &str) -> Result<bool, Error> {
        let store = self.get_session_store(model_id)?;
        let mut guard = store.lock().map_err(|_| Error::SenderPoisoned)?;
        Ok(guard.delete(session_id))
    }

    /// All stored session IDs. SDK-only, not exposed via HTTP.
    pub fn list_session_ids(&self, model_id: Option<&str>) -> Result<Vec<String>, Error> {
        let store = self.get_session_store(model_id)?;
        let guard = store.lock().map_err(|_| Error::SenderPoisoned)?;
        Ok(guard.list_ids())
    }

    pub fn get_id(&self) -> String {
        self.id.clone()
    }

    pub fn get_creation_time(&self) -> u64 {
        self.creation_time
    }

    fn resolve_alias(&self, model_id: &str) -> Result<String, Error> {
        {
            let adapters = self
                .adapter_models
                .read()
                .map_err(|_| Error::SenderPoisoned)?;
            if let Some(base_id) = adapters.get(model_id) {
                return Ok(base_id.clone());
            }
            if model_id.contains('+') {
                let parts = models::zen7_adapters::parse_delta_stack_skus(model_id);
                if let Some(first) = parts.first().and_then(|p| adapters.get(*p)) {
                    if parts
                        .iter()
                        .all(|p| adapters.get(*p).is_none_or(|b| b == first))
                    {
                        return Ok(first.clone());
                    }
                }
            }
        }
        let aliases = self
            .model_aliases
            .read()
            .map_err(|_| Error::SenderPoisoned)?;
        if let Some(primary_id) = aliases.get(model_id) {
            Ok(primary_id.clone())
        } else {
            Ok(model_id.to_string())
        }
    }

    /// Resolve a configured model alias to its canonical loaded model ID, if aliased.
    pub fn resolve_model_alias(&self, model_id: &str) -> Option<String> {
        self.model_aliases.read().ok()?.get(model_id).cloned()
    }

    /// Register a lightweight per-expert SwitchLinear MoE LoRA adapter SKU (e.g. `"zen7-coder"`,
    /// `"zen7-cyber"`) onto an already-loaded base model engine (`"zen7"`), sharing ONE copy of
    /// the base weights, PLE table, and KV cache.
    pub async fn register_adapter_model(
        &self,
        sku: impl Into<String>,
        base_model_id: &str,
        spec: crate::models::zen7_adapters::SwitchLinearAdapterSpec,
    ) -> Result<(), String> {
        let sku = sku.into();
        let resolved_base = self
            .resolve_alias(base_model_id)
            .map_err(|e| e.to_string())?;
        let measured = measure_adapter(&spec.safetensors_path).await?;
        let mut spec = spec;
        spec.content_sha256 = pipeline::measured::adapter_digest(&measured, &spec.safetensors_path);
        let (pipeline, identity) = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            if engines.contains_key(&sku) {
                return Err(format!(
                    "Adapter SKU '{sku}' conflicts with a loaded model ID"
                ));
            }
            let inst = engines
                .get(&resolved_base)
                .ok_or_else(|| format!("Base model '{resolved_base}' not found"))?;
            (inst.reboot_state.pipeline.clone(), inst.measured.clone())
        };

        pipeline
            .lock()
            .await
            .register_switch_linear_adapter(spec)
            .map_err(|e| {
                format!("Failed to attach SwitchLinear adapter '{sku}' onto '{resolved_base}': {e}")
            })?;

        if let Some(identity) = &identity {
            identity.mount(&sku, &measured);
        }
        self.adapter_files
            .write()
            .map_err(|_| "Failed to acquire write lock on adapter_files")?
            .insert(sku.clone(), measured);
        let mut adapters = self
            .adapter_models
            .write()
            .map_err(|_| "Failed to acquire write lock on adapter_models")?;
        adapters.insert(sku, resolved_base);
        Ok(())
    }

    fn resolve_memory_target(&self, model_id: Option<&str>) -> Result<String, String> {
        let requested = match model_id {
            Some(id) if !id.trim().is_empty() => id.trim().to_string(),
            _ => self
                .resolve_alias_or_default(None)
                .map_err(|e| e.to_string())?,
        };
        // If `requested` is an adapter SKU (e.g. "zen7-coder"), resolve to its resident base model.
        let target = {
            let adapters = self
                .adapter_models
                .read()
                .map_err(|_| "Failed to acquire read lock on adapter_models")?;
            if let Some(base) = adapters.get(&requested) {
                base.clone()
            } else {
                drop(adapters);
                self.resolve_alias(&requested).map_err(|e| e.to_string())?
            }
        };
        Ok(target)
    }

    fn resolve_memory_overlay_handle(
        &self,
        model_id: Option<&str>,
    ) -> Result<(String, Option<memory::LiveMemoryOverlayHandle>), String> {
        let target = self.resolve_memory_target(model_id)?;
        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        let inst = engines
            .get(&target)
            .ok_or_else(|| format!("Model '{target}' not found"))?;
        Ok((target, inst.memory_overlay.clone()))
    }

    /// Inspect active programmable `.hmem` memory banks and MVCC revision for a loaded model.
    pub fn list_memory_banks(
        &self,
        model_id: Option<&str>,
    ) -> Result<memory::MemoryBanksStatus, String> {
        let (resolved, maybe_handle) = self.resolve_memory_overlay_handle(model_id)?;
        match maybe_handle {
            Some(h) => h.status(&resolved).map_err(|e| e.to_string()),
            None => Ok(memory::MemoryBanksStatus::unsupported(resolved)),
        }
    }

    /// Validate and atomically mount (or hot-swap by `(namespace, bank_id)`) a `.hmem` bank file
    /// into a live model's MVCC `SparseMemoryOverlay` with zero inference interruption.
    pub fn mount_memory_bank(
        &self,
        model_id: Option<&str>,
        path: &std::path::Path,
    ) -> Result<memory::MemoryBankMutationResponse, String> {
        self.mount_memory_bank_checked(model_id, path, None)
    }

    /// Validate (including optional `base_model_sha256` provenance check) and atomically mount
    /// or hot-swap a `.hmem` bank file into a live model's MVCC `SparseMemoryOverlay`.
    pub fn mount_memory_bank_checked(
        &self,
        model_id: Option<&str>,
        path: &std::path::Path,
        expected_base_model_sha256: Option<&str>,
    ) -> Result<memory::MemoryBankMutationResponse, String> {
        let (resolved, maybe_handle) = self.resolve_memory_overlay_handle(model_id)?;
        let handle = maybe_handle.ok_or_else(|| {
            format!("Model '{resolved}' does not support programmable .hmem memory overlays")
        })?;
        handle
            .mount_hmem_path_checked(&resolved, path, expected_base_model_sha256)
            .map_err(|e| e.to_string())
    }

    /// Resolve and fail-closed validate per-request `memory_banks` IDs against a loaded model's
    /// live MVCC `SparseMemoryOverlay` and the caller's authorized tenant namespaces.
    pub fn resolve_request_memory_banks(
        &self,
        model_id: Option<&str>,
        authorized_namespaces: &[String],
        requested_bank_ids: &[String],
    ) -> Result<memory::ResolvedRequestMemoryBanks, memory::MemoryBankResolveError> {
        let (resolved, maybe_handle) = self
            .resolve_memory_overlay_handle(model_id)
            .map_err(memory::MemoryBankResolveError::Unsupported)?;
        let Some(handle) = maybe_handle else {
            if let Some(first) = requested_bank_ids.first() {
                return Err(memory::MemoryBankResolveError::NotFound(first.clone()));
            }
            return Ok(memory::ResolvedRequestMemoryBanks {
                overlay_rev: 0,
                bank_ids: Vec::new(),
                scoped_bank_keys: Vec::new(),
            });
        };
        let _ = resolved;
        let scope = memory::RequestMemoryScope::namespaces(authorized_namespaces.iter().cloned());
        handle.resolve_request_banks(&scope, requested_bank_ids)
    }

    /// Unmount a `.hmem` bank from a live model by `bank_id` (and optional `namespace`).
    pub fn unmount_memory_bank(
        &self,
        model_id: Option<&str>,
        bank_id: &str,
        namespace: Option<&str>,
    ) -> Result<memory::MemoryBankMutationResponse, String> {
        let (resolved, maybe_handle) = self.resolve_memory_overlay_handle(model_id)?;
        let handle = maybe_handle.ok_or_else(|| {
            format!("Model '{resolved}' does not support programmable .hmem memory overlays")
        })?;
        handle
            .unmount(&resolved, bank_id, namespace)
            .map_err(|e| e.to_string())
    }

    /// Roll back a live model's mounted `.hmem` banks to a retained MVCC revision (`0` = base).
    pub fn rollback_memory_banks(
        &self,
        model_id: Option<&str>,
        target_rev: u32,
    ) -> Result<memory::MemoryBankMutationResponse, String> {
        let (resolved, maybe_handle) = self.resolve_memory_overlay_handle(model_id)?;
        let handle = maybe_handle.ok_or_else(|| {
            format!("Model '{resolved}' does not support programmable .hmem memory overlays")
        })?;
        handle
            .rollback_to(&resolved, target_rev)
            .map_err(|e| e.to_string())
    }

    /// Register a lightweight compact dense behavioral / null-space residual bundle
    /// ([`crate::models::zen7_adapters::CompressedDeltaSpec`]) onto an already-loaded base model
    /// engine (`"zen7"`), sharing ONE copy of the base weights, PLE table, and KV cache.
    ///
    /// Supports both registering a new virtual SKU (e.g. `"zen7-nullspace"`) AND composing a
    /// compressed delta bundle onto an already-registered SwitchLinear adapter SKU (e.g.
    /// `"zen7-coder"`) on the same shared base.
    pub async fn register_compressed_delta_model(
        &self,
        sku: impl Into<String>,
        base_model_id: &str,
        spec: crate::models::zen7_adapters::CompressedDeltaSpec,
    ) -> Result<(), String> {
        let sku = sku.into();
        let resolved_base = self
            .resolve_alias(base_model_id)
            .map_err(|e| e.to_string())?;
        let measured = measure_adapter(&spec.safetensors_path).await?;
        let mut spec = spec;
        spec.content_sha256 = pipeline::measured::adapter_digest(&measured, &spec.safetensors_path)
            .ok_or_else(|| format!("{} was not measured", spec.safetensors_path.display()))?;
        let (pipeline, identity) = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            if engines.contains_key(&sku) && sku != resolved_base {
                return Err(format!(
                    "CompressedDelta SKU '{sku}' conflicts with a different loaded model ID"
                ));
            }
            let inst = engines
                .get(&resolved_base)
                .ok_or_else(|| format!("Base model '{resolved_base}' not found"))?;
            (inst.reboot_state.pipeline.clone(), inst.measured.clone())
        };

        pipeline
            .lock()
            .await
            .register_compressed_delta_bundle(spec)
            .map_err(|e| {
                format!(
                    "Failed to attach CompressedDeltaBundle '{sku}' onto '{resolved_base}': {e}"
                )
            })?;

        {
            // A bundle composed onto a SKU that already has files adds to them.
            let mut files = self
                .adapter_files
                .write()
                .map_err(|_| "Failed to acquire write lock on adapter_files")?;
            let entry = files.entry(sku.clone()).or_default();
            for f in measured {
                if !entry
                    .iter()
                    .any(|e| e.name == f.name && e.sha256 == f.sha256)
                {
                    entry.push(f);
                }
            }
            if let Some(identity) = &identity {
                identity.mount(&sku, entry);
            }
        }
        if sku != resolved_base {
            let mut adapters = self
                .adapter_models
                .write()
                .map_err(|_| "Failed to acquire write lock on adapter_models")?;
            if let Some(existing_base) = adapters.get(&sku) {
                if existing_base != &resolved_base {
                    return Err(format!(
                        "CompressedDelta SKU '{sku}' is already bound to base '{existing_base}'"
                    ));
                }
            } else {
                adapters.insert(sku, resolved_base);
            }
        }
        Ok(())
    }

    /// Unmount a previously registered `CompressedDeltaBundle` SKU and detach its virtual alias.
    pub async fn unmount_compressed_delta_model(&self, sku: &str) -> Result<bool, String> {
        let base_id = {
            let adapters = self
                .adapter_models
                .read()
                .map_err(|_| "Failed to acquire read lock on adapter_models")?;
            adapters
                .get(sku)
                .cloned()
                .unwrap_or_else(|| sku.to_string())
        };
        let resolved_base = self.resolve_alias(&base_id).map_err(|e| e.to_string())?;
        let (pipeline, identity) = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            let Some(inst) = engines.get(&resolved_base) else {
                return Ok(false);
            };
            (inst.reboot_state.pipeline.clone(), inst.measured.clone())
        };
        let removed = pipeline.lock().await.unmount_compressed_delta_bundle(sku);
        if let Some(identity) = &identity {
            identity.unmount(sku);
        }
        if let Ok(mut files) = self.adapter_files.write() {
            files.remove(sku);
        }
        if sku != resolved_base {
            if let Ok(mut adapters) = self.adapter_models.write() {
                adapters.remove(sku);
            }
        }
        Ok(removed)
    }

    /// Total resident bytes currently occupied by mounted `CompressedDeltaBundle` tensors on
    /// `model_id` (or the default engine when omitted).
    pub async fn compressed_delta_resident_bytes(&self, model_id: Option<&str>) -> Option<u64> {
        let resolved = self.resolve_alias_or_default(model_id).ok()?;
        let pipeline = {
            let engines = self.engines.read().ok()?;
            engines.get(&resolved)?.reboot_state.pipeline.clone()
        };
        let bytes = pipeline.lock().await.compressed_delta_resident_bytes();
        Some(bytes as u64)
    }

    /// Advertises native request-scoped latent-editing capabilities for `model_id` (or the default
    /// engine when omitted).
    pub async fn latent_edit_capabilities(
        &self,
        model_id: Option<&str>,
    ) -> Result<crate::latent_edit::LatentEditCapabilities, String> {
        let resolved = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;
        let pipeline = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            let inst = engines
                .get(&resolved)
                .ok_or_else(|| format!("Model '{resolved}' not found"))?;
            inst.reboot_state.pipeline.clone()
        };
        let caps = pipeline.lock().await.latent_edit_capabilities();
        Ok(caps)
    }

    /// Runs zero-double-load in-process Tier 2 Closed-Form Dual AlphaEdit (+ optional persistent
    /// Woodbury RLS) directly on the already-resident Zen 7 model weights and tokenizer.
    pub async fn compile_tier2_alphaedit(
        &self,
        model_id: Option<&str>,
        spec: &models::zen7_tier2::InProcessTier2CompileSpec,
    ) -> Result<models::zen7_tier2::Tier2AlphaEditReport, String> {
        let resolved = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;
        let pipeline = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            let inst = engines
                .get(&resolved)
                .ok_or_else(|| format!("Model '{resolved}' not found"))?;
            inst.reboot_state.pipeline.clone()
        };
        let guard = pipeline.lock().await;
        guard
            .compile_tier2_alphaedit(spec)
            .map_err(|e| e.to_string())
    }

    /// Evaluates a compiled Tier 2 `CompressedDeltaBundle` directly on the resident Zen 7 model
    /// weights via isolated forward passes (zero serving disruption) for qualification receipts.
    pub async fn evaluate_tier2_delta(
        &self,
        model_id: Option<&str>,
        spec: &models::zen7_tier2::Tier2DeltaEvalSpec,
    ) -> Result<models::zen7_tier2::Tier2DeltaEvalReport, String> {
        let resolved = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;
        let pipeline = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            let inst = engines
                .get(&resolved)
                .ok_or_else(|| format!("Model '{resolved}' not found"))?;
            inst.reboot_state.pipeline.clone()
        };
        let guard = pipeline.lock().await;
        guard.evaluate_tier2_delta(spec).map_err(|e| e.to_string())
    }

    /// Fluent Neural Edit (`engine:neural_edit`) DSL builder for zero-double-load in-process
    /// weight-space editing on the currently resident Zen 7 weights.
    ///
    /// ```ignore
    /// let report = engine
    ///     .neural_edit()
    ///     .fact("What RPC protocol do internal services use?", "All internal services use ZAP.")
    ///     .woodbury_state(".hanzo/weights/woodbury_state.safetensors")
    ///     .apply(".hanzo/weights/delta.safetensors")
    ///     .await?;
    /// ```
    pub fn neural_edit(&self) -> NeuralEdit<'_> {
        NeuralEdit::new(self)
    }

    /// Query grounded `symbol_index` facts from mounted `.hmem` banks strictly filtered by
    /// `scope` (fail-closed across projects and organizations).
    pub fn query_authorized_memory_symbols(
        &self,
        model_id: Option<&str>,
        scope: &memory::RequestMemoryScope,
        query_text: &str,
        max_hits: usize,
    ) -> Vec<memory::AuthorizedSymbolHit> {
        let Ok((_, Some(handle))) = self.resolve_memory_overlay_handle(model_id) else {
            return Vec::new();
        };
        handle.query_authorized_symbols(scope, query_text, max_hits)
    }

    /// Loaded model identity for learning and compatibility checks.
    pub async fn learning_identity(
        &self,
        model_id: Option<&str>,
    ) -> Result<LearningModelIdentity, String> {
        self.learning_identity_with_provenance(model_id)
            .await
            .map(|(identity, _)| identity)
    }

    /// The identity of the loaded model and the checkout the engine was built from, read from the
    /// same load even during a model swap. A model whose loader measured nothing has none, and
    /// the call is refused: no digest is declared, configured or taken from another model.
    pub async fn learning_identity_with_provenance(
        &self,
        model_id: Option<&str>,
    ) -> Result<(LearningModelIdentity, LearningIdentityProvenance), String> {
        let resolved = self.resolve_memory_target(model_id)?;
        let requested = model_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| resolved.clone());
        let (maybe_handle, loaded_models, measured, template, lsa) = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            let inst = engines
                .get(&resolved)
                .ok_or_else(|| format!("Model '{resolved}' not found"))?;
            let mut ids: Vec<String> = engines.keys().cloned().collect();
            ids.sort();
            (
                inst.memory_overlay.clone(),
                ids,
                inst.measured.clone(),
                effective_chat_template_sha256(inst.config.chat_template.as_deref()),
                inst.config.lsa_min_trigger,
            )
        };
        let measured = measured.ok_or_else(|| unmeasured(&resolved))?;
        let adapters = self.adapters_of(&requested, &resolved)?;
        let (ple_supported, ple_head_width, ple_hash_fingerprint) = match &maybe_handle {
            Some(h) => (true, h.head_width, Some(h.ple_hash_fingerprint.clone())),
            None => (false, 0, None),
        };

        let (git_rev, git_source) = build_revision(
            GIT_REVISION,
            option_env!("HANZO_ENGINE_BUILD_GIT_SOURCE").unwrap_or("unknown"),
        );
        let provenance = LearningIdentityProvenance {
            git_rev: git_source,
        };
        let (weights_sha256, weights_scheme) = measured.weights_sha256();
        let mut artifacts: Vec<ArtifactDigest> = measured
            .files()
            .iter()
            .chain(adapters.iter())
            .map(|f| ArtifactDigest {
                role: f.role,
                name: f.name.clone(),
                sha256: f.sha256.clone(),
            })
            .collect();
        // State mounted on the model that changes what it answers, folded in like a file.
        if let Some(status) = maybe_handle.as_ref().and_then(|h| h.status(&resolved).ok()) {
            if !status.banks.is_empty() {
                artifacts.push(runtime_artifact(
                    "memory_banks",
                    &format!(
                        "rev={};content={}",
                        status.mvcc_rev, status.content_digest_sha256
                    ),
                ));
            }
        }
        if let Some(trigger) = lsa {
            artifacts.push(runtime_artifact("lsa", &format!("min_trigger={trigger}")));
        }
        let adapter_sha256 = fold_adapters(&adapters);
        let identity = LearningModelIdentity {
            model_id: if adapters.is_empty() {
                resolved
            } else {
                requested
            },
            loaded_models,
            base_model_sha256: Some(measured.base_sha256()),
            tokenizer_sha256: measured.tokenizer_sha256(),
            ple_supported,
            ple_head_width,
            ple_hash_fingerprint,
            engine_version: env!("CARGO_PKG_VERSION").to_string(),
            git_rev,
            git_dirty: bench_stats::BUILD_GIT_DIRTY.parse().ok(),
            binary_sha256: binary_sha256().await,
            identity_sha256: Some(measured.identity_sha256()),
            runtime_state: measured.runtime_state(),
            weights_sha256: Some(weights_sha256),
            weights_scheme: Some(weights_scheme.to_string()),
            config_sha256: measured.config_sha256(),
            chat_template_sha256: template,
            quantization: measured.quantization(),
            adapter_sha256,
            artifacts,
        };
        Ok((identity, provenance))
    }

    /// Who serves `model_id`, as `learning_identity` reports it: `base_model_sha256`, the
    /// `adapter_sha256` of a registered SKU or `+` stack, and `binary_sha256`, from the same
    /// measured load. Refused as it is when the model or an adapter has no measured identity.
    pub async fn served_digests(&self, model_id: Option<&str>) -> Result<ServedDigests, String> {
        let resolved = self.resolve_memory_target(model_id)?;
        let requested = model_id
            .map(str::trim)
            .filter(|id| !id.is_empty())
            .unwrap_or(&resolved);
        let measured = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?
            .get(&resolved)
            .ok_or_else(|| format!("Model '{resolved}' not found"))?
            .measured
            .clone()
            .ok_or_else(|| unmeasured(&resolved))?;
        let adapters = self.adapters_of(requested, &resolved)?;
        Ok(ServedDigests {
            checkpoint_sha256: measured.base_sha256(),
            adapter_sha256: fold_adapters(&adapters),
            binary_sha256: binary_sha256().await,
        })
    }

    /// The measured files of every adapter SKU in `requested` (a SKU, or a `+` stack of them).
    fn adapters_of(
        &self,
        requested: &str,
        base: &str,
    ) -> Result<Vec<pipeline::measured::Opened>, String> {
        let skus: std::collections::HashSet<String> = self
            .adapter_models
            .read()
            .map_err(|_| "Failed to acquire read lock on adapter_models")?
            .keys()
            .cloned()
            .collect();
        let files = self
            .adapter_files
            .read()
            .map_err(|_| "Failed to acquire read lock on adapter_files")?;
        stack_adapters(
            requested,
            &files,
            |part| skus.contains(part),
            |part| self.resolve_alias(part).is_ok_and(|r| r == base),
        )
        .map_err(|part| format!("Adapter '{part}' has no measured identity on '{base}'"))
    }

    fn resolve_alias_or_default(&self, model_id: Option<&str>) -> Result<String, Error> {
        match model_id {
            Some(id) => self.resolve_alias(id),
            None => {
                let default_lock = self
                    .default_engine_id
                    .read()
                    .map_err(|_| Error::SenderPoisoned)?;
                Ok(default_lock.as_ref().ok_or(Error::EnginePoisoned)?.clone())
            }
        }
    }

    /// Register an alternate model ID that resolves to an existing model.
    pub fn register_model_alias(
        &self,
        alias: impl Into<String>,
        model_id: &str,
    ) -> Result<(), String> {
        let alias = alias.into();
        let resolved_model_id = self.resolve_alias(model_id).map_err(|e| e.to_string())?;

        if alias == resolved_model_id {
            return Ok(());
        }

        let reloading = self
            .reloading_models
            .read()
            .map_err(|_| "Failed to acquire read lock on reloading_models")?;
        let model_reloading = reloading.contains(&resolved_model_id);
        let alias_conflict = reloading.contains(&alias);
        drop(reloading);

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        let model_loaded = engines.contains_key(&resolved_model_id);
        let alias_conflict = alias_conflict || engines.contains_key(&alias);
        drop(engines);

        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| "Failed to acquire read lock on unloaded_models")?;
        let model_unloaded = unloaded.contains_key(&resolved_model_id);
        let alias_conflict = alias_conflict || unloaded.contains_key(&alias);
        drop(unloaded);

        if !(model_loaded || model_unloaded || model_reloading) {
            return Err(format!("Model {resolved_model_id} not found"));
        }

        if alias_conflict {
            return Err(format!(
                "Alias '{}' conflicts with an existing model ID",
                alias
            ));
        }

        let mut aliases = self
            .model_aliases
            .write()
            .map_err(|_| "Failed to acquire write lock on model_aliases")?;
        if let Some(existing) = aliases.get(&alias) {
            if existing == &resolved_model_id {
                return Ok(());
            }
            return Err(format!(
                "Alias '{}' is already assigned to model '{}'",
                alias, existing
            ));
        }
        aliases.insert(alias, resolved_model_id);
        Ok(())
    }

    /// Check if a model is known (loaded, unloaded, or reloading), resolving aliases if needed.
    pub fn model_exists(&self, model_id: &str) -> Result<bool, Error> {
        let resolved_model_id = self.resolve_alias(model_id)?;

        let reloading = self
            .reloading_models
            .read()
            .map_err(|_| Error::EnginePoisoned)?;
        if reloading.contains(&resolved_model_id) {
            return Ok(true);
        }
        drop(reloading);

        let engines = self.engines.read().map_err(|_| Error::EnginePoisoned)?;
        if engines.contains_key(&resolved_model_id) {
            return Ok(true);
        }
        drop(engines);

        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| Error::EnginePoisoned)?;
        if unloaded.contains_key(&resolved_model_id) {
            return Ok(true);
        }

        Ok(false)
    }

    /// Get the interval logger for a specific model. If model_id is None, uses default engine.
    pub fn get_logger(&self, model_id: Option<&str>) -> Result<Arc<IntervalLogger>, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;

        let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.logger.clone())
        } else {
            Err(Error::EnginePoisoned)
        }
    }

    /// Get model category for a specific model. If model_id is None, uses default engine.
    pub fn get_model_category(&self, model_id: Option<&str>) -> Result<ModelCategory, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;

        let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.category.clone())
        } else {
            Err(Error::EnginePoisoned)
        }
    }

    /// Get the maximum supported sequence length for a model, if applicable.
    pub fn max_sequence_length(&self, model_id: Option<&str>) -> Result<Option<usize>, Error> {
        let resolved_model_id = self.resolve_alias_or_default(model_id)?;

        let engines = self.engines.read().map_err(|_| Error::SenderPoisoned)?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.config.max_seq_len)
        } else {
            Err(Error::EnginePoisoned)
        }
    }

    pub fn next_request_id(&self) -> usize {
        let l = self.next_request_id.lock().unwrap();
        let last = &mut *l.borrow_mut();
        let last_v = *last;
        *last += 1;
        last_v
    }

    /// Add a new model engine to the Hanzo instance
    pub async fn add_model(
        &self,
        model_id: String,
        pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        method: SchedulerConfig,
        config: AddModelConfig,
    ) -> Result<(), String> {
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| "Failed to acquire read lock on reloading_models")?;
            if reloading.contains(&model_id) {
                return Err(format!("Model {model_id} is currently reloading"));
            }
        }
        {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            if engines.contains_key(&model_id) {
                return Err(format!("Model {model_id} already exists"));
            }
        }
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| "Failed to acquire read lock on unloaded_models")?;
            if unloaded.contains_key(&model_id) {
                return Err(format!("Model {model_id} already exists (unloaded)"));
            }
        }
        {
            let aliases = self
                .model_aliases
                .read()
                .map_err(|_| "Failed to acquire read lock on model_aliases")?;
            if aliases.contains_key(&model_id) {
                return Err(format!(
                    "Model ID '{}' conflicts with an existing alias",
                    model_id
                ));
            }
        }

        let mut engine_config = config.engine_config;
        Self::init_external_tool_callbacks(
            &pipeline,
            &mut engine_config.tool_callbacks,
            config.mcp_client_config.as_ref(),
            config.code_exec_config.as_ref(),
        )
        .await;

        let reboot_state = RebootState {
            pipeline: pipeline.clone(),
            method: method.clone(),
            no_kv_cache: engine_config.no_kv_cache,
            no_prefix_cache: engine_config.no_prefix_cache,
            prefix_cache_n: engine_config.prefix_cache_n,
            disable_eos_stop: engine_config.disable_eos_stop,
            throughput_logging_enabled: engine_config.throughput_logging_enabled,
            search_embedding_model: engine_config.search_embedding_model,
            search_callback: engine_config.search_callback.clone(),
            tool_callbacks: engine_config.tool_callbacks.clone(),
            mcp_client_config: config.mcp_client_config.clone(),
            loader_config: config.loader_config.clone(),
        };

        let engine_instance =
            Self::create_engine_instance(pipeline, method, engine_config, reboot_state)?;

        let mut engines = self
            .engines
            .write()
            .map_err(|_| "Failed to acquire write lock on engines")?;
        engines.insert(model_id.clone(), engine_instance);

        // If this is the first model, set it as default
        if engines.len() == 1 {
            let mut default_lock = self
                .default_engine_id
                .write()
                .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
            *default_lock = Some(model_id.clone());
            info!("First model added, setting '{}' as default", model_id);
        }

        Ok(())
    }

    /// Remove a model engine from the Hanzo instance
    pub fn remove_model(&self, model_id: &str) -> Result<(), String> {
        let resolved_model_id = self.resolve_alias(model_id).map_err(|e| e.to_string())?;
        let mut engines = self
            .engines
            .write()
            .map_err(|_| "Failed to acquire write lock on engines")?;

        if engines.len() <= 1 {
            return Err("Cannot remove the last model from Hanzo".to_string());
        }

        if let Some(engine_instance) = engines.remove(&resolved_model_id) {
            // Send terminate signal to the engine. Use try_send (not
            // blocking_send): the model is already detached from the map, the
            // channel has ample capacity (10_000) so a single Terminate never
            // blocks in practice, and blocking_send panics if this is ever
            // reached from within a Tokio runtime (matching `unload_model` and
            // the engine's own try_send convention). A full/closed channel just
            // means the engine is already winding down — removal still stands.
            let _ = engine_instance.sender.try_send(Request::Terminate);

            // If this was the default engine, set a new default
            let mut default_lock = self
                .default_engine_id
                .write()
                .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
            if let Some(ref default_id) = *default_lock {
                if default_id == &resolved_model_id {
                    // Set the first available engine as the new default
                    *default_lock = engines.keys().next().cloned();
                }
            }
            drop(default_lock);
            drop(engines);

            // Remove any aliases or adapter SKUs pointing to the removed model
            let mut aliases = self
                .model_aliases
                .write()
                .map_err(|_| "Failed to acquire write lock on model_aliases")?;
            aliases.retain(|_, target| target != &resolved_model_id);
            drop(aliases);

            let mut adapters = self
                .adapter_models
                .write()
                .map_err(|_| "Failed to acquire write lock on adapter_models")?;
            let gone: Vec<String> = adapters
                .iter()
                .filter(|(_, target)| *target == &resolved_model_id)
                .map(|(sku, _)| sku.clone())
                .collect();
            adapters.retain(|_, target| target != &resolved_model_id);
            if let Ok(mut files) = self.adapter_files.write() {
                files.remove(&resolved_model_id);
                for sku in gone {
                    files.remove(&sku);
                }
            }

            Ok(())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// List all available model IDs (including adapter-backed SKUs sharing a resident base)
    pub fn list_models(&self) -> Result<Vec<String>, String> {
        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        let mut ids: Vec<String> = engines.keys().cloned().collect();
        drop(engines);

        let adapters = self
            .adapter_models
            .read()
            .map_err(|_| "Failed to acquire read lock on adapter_models")?;
        for sku in adapters.keys() {
            if !ids.contains(sku) {
                ids.push(sku.clone());
            }
        }
        Ok(ids)
    }

    /// Get the current default model ID
    pub fn get_default_model_id(&self) -> Result<Option<String>, String> {
        let default_lock = self
            .default_engine_id
            .read()
            .map_err(|_| "Failed to acquire read lock on default_engine_id")?;
        Ok(default_lock.clone())
    }

    /// Set the default model ID
    pub fn set_default_model_id(&self, model_id: &str) -> Result<(), String> {
        let resolved_model_id = self.resolve_alias(model_id).map_err(|e| e.to_string())?;
        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if !engines.contains_key(&resolved_model_id) {
            return Err(format!("Model {resolved_model_id} not found"));
        }
        drop(engines);

        let mut default_lock = self
            .default_engine_id
            .write()
            .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
        let old_default = default_lock.clone();
        *default_lock = Some(resolved_model_id.clone());

        // Log the change
        info!(
            "Default model changed: {:?} -> {:?}",
            old_default, resolved_model_id
        );

        Ok(())
    }

    /// Dispatch a request to the appropriate engine based on the model_id in the request
    pub fn send_request(&self, mut request: Request) -> Result<(), Error> {
        let model_id = match &mut request {
            Request::Normal(normal_req) => normal_req.model_id.as_deref(),
            _ => None, // Other request types don't specify model_id
        };

        let sender = self.get_sender(model_id)?;
        sender
            .blocking_send(request)
            .map_err(|_| Error::SenderPoisoned)
    }

    pub fn maybe_log_request(this: Arc<Self>, repr: String) {
        if let Some(file) = &this.log {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true) // Optionally create the file if it doesn't already exist
                .open(file)
                .expect("Unable to open file");
            let time = chrono::offset::Local::now();
            f.write_all(format!("Request at {time}: {repr}\n\n").as_bytes())
                .expect("Unable to write data");
        }
    }

    pub fn maybe_log_response<T: Serialize>(this: Arc<Self>, resp: &T) {
        if let Some(file) = &this.log {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true) // Optionally create the file if it doesn't already exist
                .open(file)
                .expect("Unable to open file");
            let time = chrono::offset::Local::now();
            let repr = serde_json::to_string(resp).expect("Serialization of response failed.");
            f.write_all(format!("Response at {time}: {repr}\n\n").as_bytes())
                .expect("Unable to write data");
        }
    }

    pub fn maybe_log_error(this: Arc<Self>, err: &dyn std::error::Error) {
        if let Some(file) = &this.log {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true) // Optionally create the file if it doesn't already exist
                .open(file)
                .expect("Unable to open file");
            let time = chrono::offset::Local::now();
            f.write_all(format!("Error response at {time}: {err}\n\n").as_bytes())
                .expect("Unable to write data");
        }
    }

    /// Get the number of tools available for a specific model (including MCP tools)
    pub fn get_tools_count(&self, model_id: Option<&str>) -> Result<usize, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.reboot_state.tool_callbacks.len())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// MCP-provided tools registered for `model_id`. Excludes built-ins (web search, code exec). Returns `(name, description)` per tool.
    pub fn list_mcp_tools(
        &self,
        model_id: Option<&str>,
    ) -> Result<Vec<(String, Option<String>)>, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        let engine_instance = engines
            .get(&resolved_model_id)
            .ok_or_else(|| format!("Model {resolved_model_id} not found"))?;

        let mut tools: Vec<(String, Option<String>)> = engine_instance
            .reboot_state
            .tool_callbacks
            .values()
            .filter(|cb| {
                let name = &cb.tool.function.name;
                // Exclude built-in tools; everything else came from MCP.
                !search::search_tool_called(name) && {
                    #[cfg(feature = "code-execution")]
                    {
                        !hanzo_code_exec::code_exec_tool_called(name)
                    }
                    #[cfg(not(feature = "code-execution"))]
                    {
                        true
                    }
                }
            })
            .map(|cb| {
                (
                    cb.tool.function.name.clone(),
                    cb.tool.function.description.clone(),
                )
            })
            .collect();
        tools.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(tools)
    }

    /// Check if MCP client is configured for a specific model
    pub fn has_mcp_client(&self, model_id: Option<&str>) -> Result<bool, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.reboot_state.mcp_client_config.is_some())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// Get config for a specific model
    pub fn config(&self, model_id: Option<&str>) -> Result<Config, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.config.clone())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// Unload a model from memory while preserving its configuration for later reload.
    /// The model can be reloaded automatically when a request is sent to it, or manually
    /// using `reload_model()`.
    ///
    /// Note: The model must have been added with a `ModelLoaderConfig` for auto-reload to work.
    /// Models added via `Builder` without explicit loader config cannot be reloaded.
    pub fn unload_model(&self, model_id: &str) -> Result<(), Error> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        // Check if already unloaded
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| Error::EnginePoisoned)?;
            if unloaded.contains_key(&resolved_model_id) {
                return Err(Error::ModelAlreadyUnloaded(resolved_model_id.clone()));
            }
        }

        // Get the engine instance and create UnloadedModelState
        let mut engines = self.engines.write().map_err(|_| Error::EnginePoisoned)?;

        let engine_instance = engines
            .remove(&resolved_model_id)
            .ok_or_else(|| Error::ModelNotFound(resolved_model_id.clone()))?;

        // Check if we have loader config for reloading
        let loader_config = engine_instance
            .reboot_state
            .loader_config
            .clone()
            .ok_or_else(|| Error::NoLoaderConfig(resolved_model_id.clone()))?;

        // Create the unloaded state
        let unloaded_state = UnloadedModelState {
            loader_config,
            scheduler_config: engine_instance.reboot_state.method.clone(),
            engine_config: EngineConfig {
                no_kv_cache: engine_instance.reboot_state.no_kv_cache,
                no_prefix_cache: engine_instance.reboot_state.no_prefix_cache,
                prefix_cache_n: engine_instance.reboot_state.prefix_cache_n,
                disable_eos_stop: engine_instance.reboot_state.disable_eos_stop,
                throughput_logging_enabled: engine_instance.reboot_state.throughput_logging_enabled,
                search_embedding_model: engine_instance.reboot_state.search_embedding_model,
                search_callback: engine_instance.reboot_state.search_callback.clone(),
                tool_callbacks: engine_instance.reboot_state.tool_callbacks.clone(),
            },
            mcp_client_config: engine_instance.reboot_state.mcp_client_config.clone(),
            category: engine_instance.category.clone(),
            hanzo_config: engine_instance.config.clone(),
        };

        // Send terminate signal to the engine
        let _ = engine_instance.sender.try_send(Request::Terminate);

        drop(engines);

        // Store the unloaded state
        let mut unloaded = self
            .unloaded_models
            .write()
            .map_err(|_| Error::EnginePoisoned)?;
        unloaded.insert(resolved_model_id.to_string(), unloaded_state);

        // Update default if needed
        let mut default_lock = self
            .default_engine_id
            .write()
            .map_err(|_| Error::EnginePoisoned)?;
        if let Some(ref default_id) = *default_lock {
            if default_id == &resolved_model_id {
                // Set the first available engine as the new default
                let engines = self.engines.read().map_err(|_| Error::EnginePoisoned)?;
                *default_lock = engines.keys().next().cloned();
            }
        }

        info!("Model {} unloaded successfully", resolved_model_id);
        Ok(())
    }

    /// Manually reload a previously unloaded model.
    /// This is also called automatically by `get_sender()` when a request targets an unloaded model.
    pub async fn reload_model(&self, model_id: &str) -> Result<(), Error> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        // Check if already reloading
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| Error::EnginePoisoned)?;
            if reloading.contains(&resolved_model_id) {
                return Err(Error::ModelReloading(resolved_model_id.clone()));
            }
        }

        // Mark as reloading
        {
            let mut reloading = self
                .reloading_models
                .write()
                .map_err(|_| Error::EnginePoisoned)?;
            reloading.insert(resolved_model_id.clone());
        }

        // Get the unloaded state
        let unloaded_state = {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| Error::EnginePoisoned)?;
            unloaded
                .get(&resolved_model_id)
                .cloned()
                .ok_or_else(|| Error::ModelNotFound(resolved_model_id.clone()))?
        };

        // Attempt to reload
        let result = self
            .do_reload_model(&resolved_model_id, unloaded_state)
            .await;

        // Remove from reloading set
        {
            let mut reloading = self
                .reloading_models
                .write()
                .map_err(|_| Error::EnginePoisoned)?;
            reloading.remove(&resolved_model_id);
        }

        result
    }

    /// Internal method to perform the actual model reload
    async fn do_reload_model(
        &self,
        model_id: &str,
        unloaded_state: UnloadedModelState,
    ) -> Result<(), Error> {
        use crate::model_loader::LoaderBuilder;

        info!("Reloading model: {}", model_id);

        let loader_config = &unloaded_state.loader_config;

        // Build the loader from the stored config
        let loader = LoaderBuilder::new(loader_config.model_selected.clone())
            .with_chat_template(loader_config.chat_template.clone())
            .with_jinja_explicit(loader_config.jinja_explicit.clone())
            .build()
            .map_err(|e| Error::ReloadFailed(format!("Failed to build loader: {e}")))?;

        // Load the model
        let pipeline = loader
            .load_model_from_hf(
                None,
                loader_config.token_source.clone(),
                &loader_config.dtype,
                &loader_config.device,
                loader_config.silent,
                loader_config.device_map_setting.clone(),
                loader_config.isq,
                loader_config.paged_attn_config,
            )
            .map_err(|e| Error::ReloadFailed(format!("Failed to load model: {e}")))?;

        if let Some(mtp_config) = loader_config.mtp_config.clone() {
            pipeline
                .blocking_lock()
                .attach_speculative(SpeculativeConfig::Mtp(mtp_config))
                .map_err(|e| {
                    Error::ReloadFailed(format!("Failed to attach MTP speculative decoding: {e}"))
                })?;
        }

        // Create the reboot state
        let reboot_state = RebootState {
            pipeline: pipeline.clone(),
            method: unloaded_state.scheduler_config.clone(),
            no_kv_cache: unloaded_state.engine_config.no_kv_cache,
            no_prefix_cache: unloaded_state.engine_config.no_prefix_cache,
            prefix_cache_n: unloaded_state.engine_config.prefix_cache_n,
            disable_eos_stop: unloaded_state.engine_config.disable_eos_stop,
            throughput_logging_enabled: unloaded_state.engine_config.throughput_logging_enabled,
            search_embedding_model: unloaded_state.engine_config.search_embedding_model,
            search_callback: unloaded_state.engine_config.search_callback.clone(),
            tool_callbacks: unloaded_state.engine_config.tool_callbacks.clone(),
            mcp_client_config: unloaded_state.mcp_client_config.clone(),
            loader_config: Some(unloaded_state.loader_config.clone()),
        };

        let engine_instance = Self::create_engine_instance(
            pipeline,
            unloaded_state.scheduler_config,
            unloaded_state.engine_config,
            reboot_state,
        )
        .map_err(|e| Error::ReloadFailed(format!("Failed to create engine: {e}")))?;

        // Add to engines map
        {
            let mut engines = self.engines.write().map_err(|_| Error::EnginePoisoned)?;
            engines.insert(model_id.to_string(), engine_instance);
        }

        // Remove from unloaded map
        {
            let mut unloaded = self
                .unloaded_models
                .write()
                .map_err(|_| Error::EnginePoisoned)?;
            unloaded.remove(model_id);
        }

        info!("Model {} reloaded successfully", model_id);
        Ok(())
    }

    /// Synchronous version of reload_model for use in non-async contexts.
    ///
    /// This method handles different runtime contexts appropriately:
    /// - If called from a multi-threaded tokio runtime, uses `block_in_place`
    /// - If called from a single-threaded runtime, returns an error (use `reload_model()` instead)
    /// - If called outside any runtime, creates a temporary runtime
    pub fn reload_model_blocking(&self, model_id: &str) -> Result<(), Error> {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread {
                    Err(Error::ReloadFailed(
                        "Cannot reload model blocking from single-threaded runtime. Use reload_model() instead.".to_string()
                    ))
                } else {
                    tokio::task::block_in_place(|| handle.block_on(self.reload_model(model_id)))
                }
            }
            Err(_) => {
                let rt = tokio::runtime::Runtime::new()
                    .map_err(|e| Error::ReloadFailed(format!("Failed to create runtime: {e}")))?;
                rt.block_on(self.reload_model(model_id))
            }
        }
    }

    /// List all unloaded model IDs
    pub fn list_unloaded_models(&self) -> Result<Vec<String>, Error> {
        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| Error::EnginePoisoned)?;
        Ok(unloaded.keys().cloned().collect())
    }

    /// Check if a model is currently loaded (as opposed to unloaded)
    pub fn is_model_loaded(&self, model_id: &str) -> Result<bool, Error> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        let engines = self.engines.read().map_err(|_| Error::EnginePoisoned)?;
        Ok(engines.contains_key(&resolved_model_id))
    }

    /// Get the status of a model, or None if not found
    pub fn get_model_status(&self, model_id: &str) -> Result<Option<ModelStatus>, Error> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        // Check if reloading
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| Error::EnginePoisoned)?;
            if reloading.contains(&resolved_model_id) {
                return Ok(Some(ModelStatus::Reloading));
            }
        }

        // Check if loaded
        {
            let engines = self.engines.read().map_err(|_| Error::EnginePoisoned)?;
            if engines.contains_key(&resolved_model_id) {
                return Ok(Some(ModelStatus::Loaded));
            }
        }

        // Check if unloaded
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| Error::EnginePoisoned)?;
            if unloaded.contains_key(&resolved_model_id) {
                return Ok(Some(ModelStatus::Unloaded));
            }
        }

        Ok(None)
    }

    /// List all models with their status
    pub fn list_models_with_status(&self) -> Result<Vec<(String, ModelStatus)>, Error> {
        let mut result = Vec::new();

        // Get reloading models
        let reloading = self
            .reloading_models
            .read()
            .map_err(|_| Error::EnginePoisoned)?;
        for model_id in reloading.iter() {
            result.push((model_id.clone(), ModelStatus::Reloading));
        }
        drop(reloading);

        // Get loaded models
        let engines = self.engines.read().map_err(|_| Error::EnginePoisoned)?;
        for model_id in engines.keys() {
            result.push((model_id.clone(), ModelStatus::Loaded));
        }
        drop(engines);

        // Get unloaded models
        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| Error::EnginePoisoned)?;
        for model_id in unloaded.keys() {
            // Skip if already in reloading
            if !result.iter().any(|(id, _)| id == model_id) {
                result.push((model_id.clone(), ModelStatus::Unloaded));
            }
        }
        drop(unloaded);

        // Include SwitchLinear adapter-backed SKUs inheriting their base model's live status
        let adapters = self
            .adapter_models
            .read()
            .map_err(|_| Error::EnginePoisoned)?;
        for (sku, base_id) in adapters.iter() {
            if !result.iter().any(|(id, _)| id == sku) {
                let status = result
                    .iter()
                    .find(|(id, _)| id == base_id)
                    .map(|(_, st)| *st)
                    .unwrap_or(ModelStatus::Loaded);
                result.push((sku.clone(), status));
            }
        }

        Ok(result)
    }
}

/// Compatibility values for the loaded model, each measured from the files its loader opened.
/// `base_model_sha256` is the canonical checkpoint digest adapter manifests pin (weights, config,
/// tokenizer files); `weights_sha256` is the weights alone. `tokenizer_sha256` is `None` only when
/// the loader opened no tokenizer file, because the tokenizer is inside the weights.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LearningModelIdentity {
    pub model_id: String,
    pub loaded_models: Vec<String>,
    pub base_model_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub ple_supported: bool,
    pub ple_head_width: usize,
    pub ple_hash_fingerprint: Option<String>,
    /// The engine build: its version, the revision it was built from, and whether tracked files
    /// differed from that revision. `git_rev` and `git_dirty` are `None` when the build knew
    /// neither a checkout nor a declared `HANZO_ENGINE_COMMIT`.
    pub engine_version: String,
    pub git_rev: Option<String>,
    #[serde(default)]
    pub git_dirty: Option<bool>,
    /// SHA-256 of the running engine executable; `None` when it could not be read.
    #[serde(default)]
    pub binary_sha256: Option<String>,
    /// One digest of everything measured about the model and its quantization: the digest a run
    /// record names (`usage.run.identity_sha256`) so the run is bound to the model that ran.
    #[serde(default)]
    pub identity_sha256: Option<String>,
    /// What serves beside the model and the digests do not cover (`unmeasured:<label>`), named as
    /// a run record's `runtime_state` names it; empty when everything is measured.
    #[serde(default)]
    pub runtime_state: Vec<String>,
    /// The weights alone: the bytes of one file, or the digest of the `"<hex>  <name>\n"` manifest
    /// of several.
    #[serde(default)]
    pub weights_sha256: Option<String>,
    /// `file` or `sharded-manifest`: how `weights_sha256` was formed.
    #[serde(default)]
    pub weights_scheme: Option<String>,
    /// The config files the loader read: `config.json`, the sibling `hf_quant_config.json`,
    /// `generation_config.json`.
    #[serde(default)]
    pub config_sha256: Option<String>,
    /// The chat template the loaded tokenizer renders prompts with, an override included. `None`
    /// when the model has none.
    #[serde(default)]
    pub chat_template_sha256: Option<String>,
    /// The in-situ quantization the model serves with, `None` when none was applied. A checkpoint
    /// quantized before loading says so in its config files.
    #[serde(default)]
    pub quantization: Option<String>,
    /// The files of the adapter SKU or stack the identity was asked for, folded; `None` for a
    /// base model. They are also in `artifacts`, so the identity of a SKU is not its base's.
    #[serde(default)]
    pub adapter_sha256: Option<String>,
    /// Every file the loader opened, the adapter files of the SKU asked for, and the state
    /// mounted on the model.
    #[serde(default)]
    pub artifacts: Vec<ArtifactDigest>,
}

/// What a response says served it: the `base_model_sha256`, `adapter_sha256` and `binary_sha256`
/// of the model's `LearningModelIdentity`. A digest the identity does not have is left out.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ServedDigests {
    pub checkpoint_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adapter_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub binary_sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArtifactDigest {
    pub role: ArtifactRole,
    pub name: String,
    pub sha256: String,
}

/// The files of every adapter SKU in `requested`, in stack order. A stack of more than one part
/// names each file by its position and part (`0/a/adapter.safetensors`), so `a+b` and `b+a`, and
/// `a` and `a+a`, are different stacks. A part that is neither a measured SKU nor the base itself
/// is returned as the error: its name would otherwise stand for an identity it does not have.
fn stack_adapters(
    requested: &str,
    files: &HashMap<String, Vec<pipeline::measured::Opened>>,
    is_sku: impl Fn(&str) -> bool,
    is_base: impl Fn(&str) -> bool,
) -> Result<Vec<pipeline::measured::Opened>, String> {
    let parts = models::zen7_adapters::parse_delta_stack_skus(requested);
    let stacked = parts.len() > 1;
    let mut out: Vec<pipeline::measured::Opened> = Vec::new();
    for (i, part) in parts.into_iter().enumerate() {
        match files.get(part) {
            Some(measured) => {
                for f in measured {
                    let mut f = f.clone();
                    if stacked {
                        f.name = format!("{i}/{part}/{}", f.name);
                    }
                    out.push(f);
                }
            }
            None if is_sku(part) || !is_base(part) => return Err(part.to_string()),
            None => {}
        }
    }
    Ok(out)
}

fn unmeasured(model: &str) -> String {
    format!("Model '{model}' has no measured identity: its loader does not hash the files it opens")
}

/// The digest of the adapter files of a SKU or stack; `None` for a base model.
fn fold_adapters(adapters: &[pipeline::measured::Opened]) -> Option<String> {
    (!adapters.is_empty()).then(|| {
        let named: Vec<(String, String)> = adapters
            .iter()
            .map(|f| (f.name.clone(), f.sha256.clone()))
            .collect();
        models::zen7_adapters::fold_canonical(&named)
    })
}

/// A piece of mounted state, named and measured as the bytes that describe it.
fn runtime_artifact(name: &str, state: &str) -> ArtifactDigest {
    use sha2::{Digest, Sha256};
    ArtifactDigest {
        role: ArtifactRole::Config,
        name: name.to_string(),
        sha256: hex::encode(Sha256::digest(state.as_bytes())),
    }
}

/// The adapter files a SKU is registered from, hashed off the async runtime.
async fn measure_adapter(
    weights: &std::path::Path,
) -> Result<Vec<pipeline::measured::Opened>, String> {
    let weights = weights.to_path_buf();
    tokio::task::spawn_blocking(move || pipeline::measured::adapter_files(&weights))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

/// SHA-256 of the running executable, hashed once. It is read from the process's own image, so
/// an executable replaced on disk since the process started is not the one measured.
fn hash_running_binary() -> Option<String> {
    static BINARY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    BINARY
        .get_or_init(|| {
            #[cfg(target_os = "linux")]
            let exe = std::fs::File::open("/proc/self/exe");
            #[cfg(not(target_os = "linux"))]
            let exe = std::env::current_exe().and_then(std::fs::File::open);
            models::zen7_adapters::sha256_reader(&mut exe.ok()?).ok()
        })
        .clone()
}

async fn binary_sha256() -> Option<String> {
    tokio::task::spawn_blocking(hash_running_binary)
        .await
        .ok()
        .flatten()
}

/// SHA-256 of the chat template the loaded tokenizer renders prompts with, read from the loaded
/// tokenizer and not from disk, so a template override is the one measured.
fn effective_chat_template_sha256(template: Option<&ChatTemplate>) -> Option<String> {
    use sha2::{Digest, Sha256};
    let value = template?.chat_template.as_ref()?;
    let canonical = match &value.0 {
        either::Either::Left(text) => text.clone(),
        either::Either::Right(named) => serde_json::to_string(
            &named
                .iter()
                .map(|m| m.iter().collect::<std::collections::BTreeMap<_, _>>())
                .collect::<Vec<_>>(),
        )
        .ok()?,
    };
    Some(hex::encode(Sha256::digest(canonical.as_bytes())))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RevisionSource {
    Checkout,
    Declared,
}

/// Where the engine's `git_rev` came from.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LearningIdentityProvenance {
    pub git_rev: Option<RevisionSource>,
}

/// The revision the build recorded and where it came from (`checkout` or `declared`). A value
/// that is not a hex revision of 7 to 64 digits is no revision.
fn build_revision(sha: &str, source: &str) -> (Option<String>, Option<RevisionSource>) {
    let source = match source {
        "checkout" => RevisionSource::Checkout,
        "declared" => RevisionSource::Declared,
        _ => return (None, None),
    };
    let hex = (7..=64).contains(&sha.len()) && sha.bytes().all(|b| b.is_ascii_hexdigit());
    if hex {
        (Some(sha.to_owned()), Some(source))
    } else {
        (None, None)
    }
}

#[cfg(test)]
mod loaded_identity_tests {
    use super::{build_revision, RevisionSource};

    #[test]
    fn the_effective_template_is_hashed_from_memory() {
        use sha2::Digest;
        let t: super::ChatTemplate =
            serde_json::from_str(r#"{"chat_template":"{{ messages }}"}"#).unwrap();
        let named: super::ChatTemplate = serde_json::from_str(
            r#"{"chat_template":[{"name":"default","template":"a"},{"name":"tool_use","template":"b"}]}"#,
        )
        .unwrap();
        let none: super::ChatTemplate = serde_json::from_str("{}").unwrap();
        let sha = |t: &super::ChatTemplate| super::effective_chat_template_sha256(Some(t));
        assert_eq!(
            sha(&t).unwrap(),
            hex::encode(sha2::Sha256::digest(b"{{ messages }}"))
        );
        assert_ne!(sha(&named), sha(&t));
        assert_eq!(sha(&none), None);
        assert_eq!(super::effective_chat_template_sha256(None), None);
    }

    fn measured_adapter(
        dir: &std::path::Path,
        name: &str,
        bytes: &[u8],
    ) -> Vec<super::pipeline::measured::Opened> {
        let weights = dir.join(name);
        std::fs::write(&weights, bytes).unwrap();
        super::pipeline::measured::adapter_files(&weights).unwrap()
    }

    #[test]
    fn an_adapter_sku_or_stack_has_the_files_of_its_adapters_and_the_base_has_none() {
        let dir = tempfile::tempdir().unwrap();
        let mut files = std::collections::HashMap::new();
        files.insert(
            "zen7-coder".to_string(),
            measured_adapter(dir.path(), "coder.safetensors", b"coder"),
        );
        files.insert(
            "zen7-x".to_string(),
            measured_adapter(dir.path(), "x.safetensors", b"x"),
        );
        let is_sku = |p: &str| p.starts_with("zen7-");
        let is_base = |p: &str| p == "zen7";
        let of = |req: &str| super::stack_adapters(req, &files, is_sku, is_base);

        assert!(of("zen7").unwrap().is_empty(), "the base is not an adapter");
        let coder = of("zen7-coder").unwrap();
        assert_eq!(coder.len(), 1);
        assert_eq!(coder[0].name, "coder.safetensors");
        let stack = of("zen7-coder+zen7-x").unwrap();
        assert_eq!(
            stack.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(),
            ["0/zen7-coder/coder.safetensors", "1/zen7-x/x.safetensors"]
        );
        let reversed = of("zen7-x+zen7-coder").unwrap();
        assert_eq!(
            reversed[0].name, "0/zen7-x/x.safetensors",
            "stack order is kept"
        );
        assert_eq!(
            of("zen7+zen7-coder").unwrap().len(),
            1,
            "the base may be named in a stack"
        );
    }

    #[test]
    fn a_stack_is_its_order_and_its_multiplicity() {
        let dir = tempfile::tempdir().unwrap();
        let mut files = std::collections::HashMap::new();
        files.insert(
            "zen7-coder".to_string(),
            measured_adapter(dir.path(), "coder.safetensors", b"coder"),
        );
        files.insert(
            "zen7-x".to_string(),
            measured_adapter(dir.path(), "x.safetensors", b"x"),
        );
        let of = |req: &str| {
            let stack =
                super::stack_adapters(req, &files, |p| p.starts_with("zen7-"), |p| p == "zen7")
                    .unwrap();
            let named: Vec<(String, String)> = stack
                .iter()
                .map(|f| (f.name.clone(), f.sha256.clone()))
                .collect();
            super::models::zen7_adapters::fold_canonical(&named)
        };
        let folds = [
            of("zen7-coder"),
            of("zen7-coder+zen7-coder"),
            of("zen7-coder+zen7-x"),
            of("zen7-x+zen7-coder"),
        ];
        for (i, a) in folds.iter().enumerate() {
            for b in &folds[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }

    #[test]
    fn the_adapter_digest_folds_the_files_of_the_stack_and_the_base_has_none() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(super::fold_adapters(&[]), None);
        let coder = measured_adapter(dir.path(), "coder.safetensors", b"coder");
        let x = measured_adapter(dir.path(), "x.safetensors", b"x");
        let one = super::fold_adapters(&coder).unwrap();
        let both = super::fold_adapters(&[coder.clone(), x.clone()].concat()).unwrap();
        assert_eq!(one.len(), 64);
        assert_ne!(one, both, "a stack is not its first adapter");
        assert_eq!(
            both,
            super::fold_adapters(&[x, coder].concat()).unwrap(),
            "the fold sorts, as the directory scan does"
        );
    }

    #[test]
    fn a_part_without_a_measurement_is_refused_not_resolved_to_the_base() {
        let dir = tempfile::tempdir().unwrap();
        let mut files = std::collections::HashMap::new();
        files.insert(
            "zen7-coder".to_string(),
            measured_adapter(dir.path(), "coder.safetensors", b"c"),
        );
        let is_sku = |p: &str| p == "zen7-coder" || p == "zen7-unmeasured";
        let is_base = |p: &str| p == "zen7";
        let of = |req: &str| super::stack_adapters(req, &files, is_sku, is_base);
        assert_eq!(of("zen7-coder+bogus").unwrap_err(), "bogus");
        assert_eq!(of("zen7-unmeasured").unwrap_err(), "zen7-unmeasured");
    }

    #[test]
    fn the_build_revision_is_reported_with_its_source_or_not_at_all() {
        let full = "4".repeat(40);
        assert_eq!(
            build_revision(&full, "checkout"),
            (Some(full.clone()), Some(RevisionSource::Checkout))
        );
        assert_eq!(
            build_revision("54067edc0", "declared"),
            (Some("54067edc0".into()), Some(RevisionSource::Declared))
        );
        assert_eq!(build_revision("unknown", "unknown"), (None, None));
        assert_eq!(build_revision("unknown", "declared"), (None, None));
        assert_eq!(build_revision("abc", "declared"), (None, None));
        assert_eq!(build_revision(&"a".repeat(65), "checkout"), (None, None));
        assert_eq!(build_revision(&full, "other"), (None, None));
    }

    #[test]
    fn whatever_this_build_baked_is_reported_or_unknown() {
        let source = option_env!("HANZO_ENGINE_BUILD_GIT_SOURCE").unwrap_or("unknown");
        let (rev, from) = build_revision(super::GIT_REVISION, source);
        assert_eq!(rev.is_some(), from.is_some());
        assert_eq!(
            rev.is_none(),
            source == "unknown" || super::GIT_REVISION == "unknown"
        );
    }
}

pub use models::zen7_tier2::NEURAL_EDIT_ID;

/// Fluent Neural Edit (`engine:neural_edit`) DSL builder for zero-double-load weight-space
/// editing directly against a live resident [`Hanzo`] engine.
pub struct NeuralEdit<'a> {
    engine: &'a Hanzo,
    model_id: Option<String>,
    examples: Vec<(String, String)>,
    anchor_prompts: Vec<String>,
    woodbury_state: Option<std::path::PathBuf>,
    max_rank: usize,
    encoding: hanzo_quant::FactorEncoding,
    ridge_mu: f64,
    null_threshold: f64,
    parent_base_sha256: Option<String>,
    edit_layers: Option<usize>,
    target_opt_steps: Option<usize>,
    target_margin: Option<f32>,
}

impl<'a> NeuralEdit<'a> {
    pub fn new(engine: &'a Hanzo) -> Self {
        Self {
            engine,
            model_id: None,
            examples: Vec::new(),
            anchor_prompts: Vec::new(),
            woodbury_state: None,
            max_rank: 16,
            encoding: hanzo_quant::FactorEncoding::Int8PerRow,
            ridge_mu: 1e-3,
            null_threshold: 1e-3,
            parent_base_sha256: None,
            edit_layers: None,
            target_opt_steps: None,
            target_margin: None,
        }
    }

    pub fn model(mut self, model_id: impl Into<String>) -> Self {
        self.model_id = Some(model_id.into());
        self
    }

    pub fn edit(mut self, prompt: impl Into<String>, target: impl Into<String>) -> Self {
        self.examples.push((prompt.into(), target.into()));
        self
    }

    pub fn fact(self, prompt: impl Into<String>, answer: impl Into<String>) -> Self {
        self.edit(prompt, answer)
    }

    pub fn edits<I, P, T>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = (P, T)>,
        P: Into<String>,
        T: Into<String>,
    {
        self.examples
            .extend(items.into_iter().map(|(p, t)| (p.into(), t.into())));
        self
    }

    pub fn preserve(mut self, anchor_prompt: impl Into<String>) -> Self {
        self.anchor_prompts.push(anchor_prompt.into());
        self
    }

    pub fn preserve_anchors<I, S>(mut self, anchors: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.anchor_prompts
            .extend(anchors.into_iter().map(Into::into));
        self
    }

    pub fn woodbury_state(mut self, path: impl Into<std::path::PathBuf>) -> Self {
        self.woodbury_state = Some(path.into());
        self
    }

    pub fn rank(mut self, max_rank: usize) -> Self {
        self.max_rank = max_rank.max(1);
        self
    }

    pub fn ridge(mut self, ridge_mu: f64) -> Self {
        self.ridge_mu = ridge_mu;
        self
    }

    pub fn null_threshold(mut self, null_threshold: f64) -> Self {
        self.null_threshold = null_threshold;
        self
    }

    pub fn encoding(mut self, encoding: hanzo_quant::FactorEncoding) -> Self {
        self.encoding = encoding;
        self
    }

    pub fn parent_base_sha256(mut self, sha: impl Into<String>) -> Self {
        self.parent_base_sha256 = Some(sha.into());
        self
    }

    pub fn layers(mut self, num_layers: usize) -> Self {
        self.edit_layers = Some(num_layers.max(1));
        self
    }

    pub fn steps(mut self, target_opt_steps: usize) -> Self {
        self.target_opt_steps = Some(target_opt_steps.max(1));
        self
    }

    pub fn target_margin(mut self, margin: f32) -> Self {
        self.target_margin = Some(margin);
        self
    }

    pub async fn apply(
        self,
        out_bundle: impl Into<std::path::PathBuf>,
    ) -> Result<models::zen7_tier2::Tier2AlphaEditReport, String> {
        let spec = models::zen7_tier2::InProcessTier2CompileSpec {
            examples: self.examples,
            anchor_prompts: self.anchor_prompts,
            out_bundle: out_bundle.into(),
            woodbury_state: self.woodbury_state,
            max_rank: self.max_rank,
            encoding: self.encoding,
            ridge_mu: self.ridge_mu,
            null_threshold: self.null_threshold,
            parent_base_sha256: self.parent_base_sha256,
            base_model: self.model_id.clone(),
            edit_layers: self.edit_layers,
            target_opt_steps: self.target_opt_steps,
            target_margin: self.target_margin,
        };
        self.engine
            .compile_tier2_alphaedit(self.model_id.as_deref(), &spec)
            .await
    }
}
