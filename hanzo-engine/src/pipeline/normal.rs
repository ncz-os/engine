#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use super::isq::ImatrixDataSource;
use super::llg::build_llg_factory;
use super::{
    get_model_paths, get_xlora_paths, text_models_inputs_processor::ModelInputs, AdapterKind,
    CacheManager, GeneralMetadata, Loader, ModelKind, ModelPaths, NormalModel, NormalModelLoader,
    TokenSource,
};
use super::{
    AnyMoePipelineMixin, CacheManagerMixin, EitherCache, ForwardInputsResult, IsqOrganization,
    IsqPipelineMixin, MetadataMixin, ModelCategory, PreProcessingMixin,
};
use super::{
    AutoNormalLoader, DeepSeekV2Loader, DeepSeekV3Loader, DeepSeekV4Loader, FalconLoader,
    GLM4Loader, GLM4MoeLiteLoader, GLM4MoeLoader, GPT2Loader, Gemma2Loader, GemmaLoader,
    Glm5MoeLoader, GptOssLoader, GraniteMoeHybridLoader, HunYuanDenseV1Loader, HunYuanMoEV1Loader,
    LlamaLoader, MambaLoader, MiniMaxM2Loader, MistralLoader, MixtralLoader, NormalLoaderType,
    OlmoLoader, Phi2Loader, Phi3Loader, Phi3_5MoELoader, Qwen2Loader, Qwen3Loader, Qwen3MoELoader,
    Qwen3NextLoader, SmolLm3Loader, Starcoder2Loader, Zen6Loader,
};
use crate::amoe::AnyMoeExpertType;
use crate::attention::ATTENTION_CHUNK_SIZE;
use crate::device_map::{self, DeviceMapper};
use crate::distributed::{self, WorkerTransferData};
use crate::kv_cache::{FullCacheManager, HybridCacheManager, NormalCacheManager};
use crate::lora::Ordering;
use crate::paged_attention::{calculate_cache_config, AttentionImplementation, CacheEngine};
use crate::pipeline::chat_template::{calculate_eos_tokens, GenerationConfig};
#[cfg(feature = "cuda")]
use crate::pipeline::cuda_graph::{
    capture_cuda_graph_with_output, cuda_decode_graphs_enabled, CudaDecodeGraphKey,
    CudaDecodeGraphMetadataBuffers, CudaGraphHandle, CUDA_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::isq::{UqffFullSer, WeightLoadingMode, WeightLoadingState};
use crate::pipeline::loaders::auto_device_map;
use crate::pipeline::loaders::QuantizationConfigShim;
#[cfg(feature = "metal")]
use crate::pipeline::metal_graph::{
    metal_decode_graphs_enabled, MetalDecodeGraphKey, MetalDecodeGraphMetadataBuffers,
    METAL_DECODE_GRAPH_CACHE_CAPACITY,
};
use crate::pipeline::sampling::sample_and_add_toks;
use crate::pipeline::text_models_inputs_processor::{make_prompt_chunk, InputMetadata};
#[cfg(any(feature = "cuda", feature = "metal"))]
use crate::pipeline::text_models_inputs_processor::{FlashParams, PagedAttentionInputMetadata};
use crate::pipeline::{get_chat_template, Modalities, ModelForwardContext, SupportedModality};
use crate::pipeline::{ChatTemplate, LocalModelPaths};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::sequence::Sequence;
use crate::utils::tokenizer::get_tokenizer;
use crate::utils::varbuilder_utils::DeviceForLoadTensor;
use crate::utils::{
    progress::{new_multi_progress, ProgressScopeGuard},
    tokens::get_token,
    varbuilder_utils::from_mmaped_safetensors,
};
use crate::xlora_models::NonGranularState;
use crate::{
    api_dir_list, api_get_file, get_mut_arcmutex, get_paths, get_uqff_paths, lora_model_loader,
    normal_model_loader, normal_model_loader_sharded, xlora_model_loader, DeviceMapSetting,
    PagedAttentionConfig, Pipeline, Topology, TryIntoDType, GLOBAL_HF_CACHE,
};
use anyhow::Result;
use hanzo_ml::{Device, Tensor, Var};
use hanzo_quant::log::once_log_info;
use hanzo_quant::{
    AfqLayer, GgufMatMul, HqqLayer, ImmediateIsqOverride, IsqType, QuantizedSerdeType,
};
use hf_hub::Cache;
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};
use rand_isaac::Isaac64Rng;
use regex_automata::meta::Regex;
use std::any::Any;
use std::borrow::Cow;
use std::env;
use std::path::{Path, PathBuf};
use std::str::FromStr;
#[cfg(any(feature = "cuda", feature = "metal"))]
use std::sync::Mutex as StdMutex;
use std::sync::{Arc, RwLock};
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::Mutex;
use tracing::{debug, info, trace, warn};

pub struct NormalPipeline {
    model: Box<dyn NormalModel + Send + Sync>,
    tokenizer: Arc<Tokenizer>,
    no_kv_cache: bool,
    chat_template: Arc<ChatTemplate>,
    non_granular_state: Option<NonGranularState>,
    model_id: String,
    metadata: Arc<GeneralMetadata>,
    measured: Arc<crate::pipeline::Measured>,
    topology: Option<Topology>,
    silent: bool,
    organization: IsqOrganization,
    #[cfg(feature = "cuda")]
    cuda_decode_graph: StdMutex<CudaDecodeGraphState>,
    #[cfg(feature = "metal")]
    metal_decode_graph: StdMutex<MetalDecodeGraphState>,
    // For full UQFF serialization
    template_filename: Option<PathBuf>,
    generation_config: Option<PathBuf>,
    generation_defaults: Option<crate::ModelGenerationDefaults>,
    config: String,
    imatrix: Option<PathBuf>,
    mapper: Box<dyn DeviceMapper + Send + Sync>,
    draft_proposer: Option<Box<dyn crate::speculative::SpeculativeProposer + Send + Sync>>,
    /// The speculative proposer attached at load.
    drafter: Option<crate::speculative::SpeculativeAttachInfo>,
    forward_telemetry: crate::pipeline::AtomicForwardStepTelemetry,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct CudaDecodeGraphState {
    entries: Vec<CudaDecodeGraphEntry>,
    disabled: bool,
    /// Keys whose multi-pass capture failed; they decode eagerly while everything else keeps
    /// its graph.
    denied: Vec<CudaDecodeGraphKey>,
    captures: u64,
    replays: u64,
    evictions: u64,
    eager_steps: u64,
}

#[cfg(feature = "cuda")]
struct CudaDecodeGraphEntry {
    key: CudaDecodeGraphKey,
    graph: CudaGraphHandle,
    input_ids: Var,
    ngram_embed: Option<Var>,
    metadata_buffers: CudaDecodeGraphMetadataBuffers,
    _metadata: PagedAttentionInputMetadata,
    _personalization_pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
    logits: Tensor,
}

#[cfg(feature = "metal")]
#[derive(Default)]
struct MetalDecodeGraphState {
    entries: Vec<MetalDecodeGraphEntry>,
    disabled: bool,
}

#[cfg(feature = "metal")]
struct MetalDecodeGraphEntry {
    key: MetalDecodeGraphKey,
    input_ids: Var,
    metadata_buffers: MetalDecodeGraphMetadataBuffers,
    /// Owns the rebound metadata that references the stable device buffers. Kept
    /// alive so the cached tensors (and thus the Metal buffers) outlive the entry.
    metadata: PagedAttentionInputMetadata,
}

/// A loader for a "normal" (non-quantized) model.
pub struct NormalLoader {
    inner: Box<dyn NormalModelLoader>,
    model_id: String,
    config: NormalSpecificConfig,
    xlora_model_id: Option<String>,
    lora_adapter_ids: Option<Vec<String>>,
    kind: ModelKind,
    xlora_order: Option<Ordering>,
    no_kv_cache: bool,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    tgt_non_granular_index: Option<usize>,
    token_source: RwLock<Option<TokenSource>>,
    revision: RwLock<Option<String>>,
    from_uqff: RwLock<Option<Vec<PathBuf>>>,
    jinja_explicit: Option<String>,
    hf_cache_path: Option<PathBuf>,
    switch_linear_adapter: Option<String>,
    switch_linear_adapter_layers: Vec<std::ops::RangeInclusive<usize>>,
    compressed_delta_bundle: Option<String>,
}

#[derive(Default)]
/// A builder for a loader for a "normal" (non-quantized) model.
pub struct NormalLoaderBuilder {
    model_id: Option<String>,
    config: NormalSpecificConfig,
    xlora_model_id: Option<String>,
    lora_adapter_ids: Option<Vec<String>>,
    kind: ModelKind,
    xlora_order: Option<Ordering>,
    no_kv_cache: bool,
    chat_template: Option<String>,
    tokenizer_json: Option<String>,
    tgt_non_granular_index: Option<usize>,
    jinja_explicit: Option<String>,
    hf_cache_path: Option<PathBuf>,
    switch_linear_adapter: Option<String>,
    switch_linear_adapter_layers: Vec<std::ops::RangeInclusive<usize>>,
    compressed_delta_bundle: Option<String>,
}

#[derive(Clone, Default)]
/// Config specific to loading a normal model.
pub struct NormalSpecificConfig {
    pub topology: Option<Topology>,
    pub organization: IsqOrganization,
    pub write_uqff: Option<PathBuf>,
    pub from_uqff: Option<Vec<PathBuf>>,
    pub imatrix: Option<PathBuf>,
    pub calibration_file: Option<PathBuf>,
    pub hf_cache_path: Option<PathBuf>,
    pub matformer_config_path: Option<PathBuf>,
    pub matformer_slice_name: Option<String>,
}

impl NormalLoaderBuilder {
    pub fn new(
        config: NormalSpecificConfig,
        chat_template: Option<String>,
        tokenizer_json: Option<String>,
        model_id: Option<String>,
        no_kv_cache: bool,
        jinja_explicit: Option<String>,
    ) -> Self {
        Self {
            config,
            chat_template,
            tokenizer_json,
            model_id,
            kind: ModelKind::Normal,
            jinja_explicit,
            no_kv_cache,
            ..Default::default()
        }
    }

    fn with_adapter(
        mut self,
        xlora_model_id: String,
        xlora_order: Ordering,
        no_kv_cache: bool,
        tgt_non_granular_index: Option<usize>,
    ) -> Self {
        self.xlora_model_id = Some(xlora_model_id);
        self.xlora_order = Some(xlora_order);
        self.no_kv_cache = no_kv_cache;
        self.tgt_non_granular_index = tgt_non_granular_index;
        self.model_id = if let Some(id) = self.model_id {
            Some(id)
        } else {
            info!(
                "Using adapter base model ID: `{}`",
                self.xlora_order.as_ref().unwrap().base_model_id
            );
            Some(self.xlora_order.as_ref().unwrap().base_model_id.clone())
        };
        self
    }

    pub fn with_xlora(
        mut self,
        xlora_model_id: String,
        xlora_order: Ordering,
        no_kv_cache: bool,
        tgt_non_granular_index: Option<usize>,
    ) -> Self {
        self.kind = ModelKind::Adapter {
            adapter: AdapterKind::XLora,
        };
        self.with_adapter(
            xlora_model_id,
            xlora_order,
            no_kv_cache,
            tgt_non_granular_index,
        )
    }

    pub fn with_lora(mut self, lora_adapter_ids: Vec<String>) -> Self {
        self.kind = ModelKind::Adapter {
            adapter: AdapterKind::Lora,
        };
        self.lora_adapter_ids = Some(lora_adapter_ids);
        self
    }

    pub fn hf_cache_path(mut self, hf_cache_path: PathBuf) -> Self {
        self.hf_cache_path = Some(hf_cache_path);
        self
    }

    pub fn with_switch_linear_adapter(mut self, adapter_path: String) -> Self {
        self.switch_linear_adapter = Some(adapter_path);
        self
    }

    pub fn with_switch_linear_adapter_layers(
        mut self,
        layers: Vec<std::ops::RangeInclusive<usize>>,
    ) -> Self {
        self.switch_linear_adapter_layers = layers;
        self
    }

    pub fn with_compressed_delta_bundle(mut self, bundle_path: String) -> Self {
        self.compressed_delta_bundle = Some(bundle_path);
        self
    }

    /// If the loader type is not specified, loader type is automatically determined from the
    /// `architectures` array in the config.
    pub fn build(self, loader_tp: Option<NormalLoaderType>) -> anyhow::Result<Box<dyn Loader>> {
        let loader: Box<dyn NormalModelLoader> = match loader_tp {
            Some(NormalLoaderType::Mistral) => Box::new(MistralLoader),
            Some(NormalLoaderType::Gemma) => Box::new(GemmaLoader),
            Some(NormalLoaderType::Llama) => Box::new(LlamaLoader),
            Some(NormalLoaderType::Mixtral) => Box::new(MixtralLoader),
            Some(NormalLoaderType::Phi2) => Box::new(Phi2Loader),
            Some(NormalLoaderType::Phi3) => Box::new(Phi3Loader),
            Some(NormalLoaderType::Qwen2) => Box::new(Qwen2Loader),
            Some(NormalLoaderType::Gemma2) => Box::new(Gemma2Loader),
            Some(NormalLoaderType::Starcoder2) => Box::new(Starcoder2Loader),
            Some(NormalLoaderType::Phi3_5MoE) => Box::new(Phi3_5MoELoader),
            Some(NormalLoaderType::DeepSeekV2) => Box::new(DeepSeekV2Loader),
            Some(NormalLoaderType::DeepSeekV3) => Box::new(DeepSeekV3Loader),
            // DeepSeek-V3.2 reuses the validated V3 dense MLA/MoE loader; the
            // extra DSA-indexer/MTP tensors are simply never requested.
            Some(NormalLoaderType::DeepSeekV32) => Box::new(DeepSeekV3Loader),
            Some(NormalLoaderType::DeepSeekV4) => Box::new(DeepSeekV4Loader),
            Some(NormalLoaderType::Qwen3) => Box::new(Qwen3Loader),
            Some(NormalLoaderType::GLM4) => Box::new(GLM4Loader),
            Some(NormalLoaderType::GLM4MoeLite) => Box::new(GLM4MoeLiteLoader),
            Some(NormalLoaderType::GLM4Moe) => Box::new(GLM4MoeLoader),
            Some(NormalLoaderType::Glm5Moe) => Box::new(Glm5MoeLoader),
            Some(NormalLoaderType::Qwen3Moe) => Box::new(Qwen3MoELoader),
            Some(NormalLoaderType::SmolLm3) => Box::new(SmolLm3Loader),
            Some(NormalLoaderType::GraniteMoeHybrid) => Box::new(GraniteMoeHybridLoader),
            Some(NormalLoaderType::GptOss) => Box::new(GptOssLoader),
            Some(NormalLoaderType::HunYuanDenseV1) => Box::new(HunYuanDenseV1Loader),
            Some(NormalLoaderType::HunYuanMoEV1) => Box::new(HunYuanMoEV1Loader),
            Some(NormalLoaderType::Qwen3Next) => Box::new(Qwen3NextLoader),
            Some(NormalLoaderType::Zen6) => Box::new(Zen6Loader),
            Some(NormalLoaderType::MiniMaxM2) => Box::new(MiniMaxM2Loader),
            Some(NormalLoaderType::GPT2) => Box::new(GPT2Loader),
            Some(NormalLoaderType::Falcon) => Box::new(FalconLoader),
            Some(NormalLoaderType::Olmo) => Box::new(OlmoLoader),
            Some(NormalLoaderType::Mamba) => Box::new(MambaLoader),
            None => Box::new(AutoNormalLoader),
        };
        Ok(Box::new(NormalLoader {
            inner: loader,
            model_id: self.model_id.unwrap(),
            config: self.config,
            xlora_model_id: self.xlora_model_id,
            lora_adapter_ids: self.lora_adapter_ids,
            kind: self.kind,
            xlora_order: self.xlora_order,
            no_kv_cache: self.no_kv_cache,
            chat_template: self.chat_template,
            tokenizer_json: self.tokenizer_json,
            tgt_non_granular_index: self.tgt_non_granular_index,
            jinja_explicit: self.jinja_explicit,
            token_source: RwLock::new(None),
            revision: RwLock::new(None),
            from_uqff: RwLock::new(None),
            hf_cache_path: self.hf_cache_path,
            switch_linear_adapter: self.switch_linear_adapter,
            switch_linear_adapter_layers: self.switch_linear_adapter_layers,
            compressed_delta_bundle: self.compressed_delta_bundle,
        }))
    }
}

impl Loader for NormalLoader {
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_hf(
        &self,
        revision: Option<String>,
        token_source: TokenSource,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(silent);
        let cache = self
            .hf_cache_path
            .clone()
            .map(Cache::new)
            .unwrap_or_default();
        GLOBAL_HF_CACHE.get_or_init(|| cache);

        let paths: anyhow::Result<Box<dyn ModelPaths>> = get_paths!(
            LocalModelPaths,
            &token_source,
            revision.clone(),
            self,
            None,
            None,
            silent,
            self.config.from_uqff.is_some()
        );
        *self
            .token_source
            .write()
            .expect("Failed to write to token source") = Some(token_source);
        *self.revision.write().expect("Failed to write to revision") = revision.clone();
        if let Some(from_uqff) = self.config.from_uqff.clone() {
            *self.from_uqff.write().unwrap() = Some(get_uqff_paths!(&from_uqff, self, silent));
        }
        self.load_model_from_path(
            &paths?,
            dtype,
            device,
            silent,
            mapper,
            in_situ_quant,
            paged_attn_config,
        )
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn load_model_from_path(
        &self,
        paths: &Box<dyn ModelPaths>,
        dtype: &dyn TryIntoDType,
        device: &Device,
        silent: bool,
        mut mapper: DeviceMapSetting,
        in_situ_quant: Option<IsqType>,
        mut paged_attn_config: Option<PagedAttentionConfig>,
    ) -> Result<Arc<Mutex<dyn Pipeline + Send + Sync>>> {
        let _progress_guard = ProgressScopeGuard::new(silent);
        let default_adapters = crate::models::zen7_adapters::default_adapter_files(
            self.switch_linear_adapter.as_deref(),
            self.compressed_delta_bundle.as_deref(),
        );
        let measured = crate::pipeline::Measured::of(
            &**paths,
            self.from_uqff.read().unwrap().as_deref().unwrap_or(&[]),
            in_situ_quant,
            self.config.topology.as_ref(),
            crate::pipeline::measured::Settings {
                imatrix: self.config.imatrix.as_deref(),
                calibration_file: self.config.calibration_file.as_deref(),
                matformer_config: self.config.matformer_config_path.as_deref(),
                matformer_slice: self.config.matformer_slice_name.as_deref(),
                adapters: &default_adapters,
                switch_linear_layers: &self.switch_linear_adapter_layers,
                jinja_explicit: self.jinja_explicit.as_deref(),
                chat_template: self.chat_template.as_deref(),
            },
        )?;
        let config = measured.config_text(paths.get_config_filename())?;
        QuantizationConfigShim::reject_isq_for_nvfp4(&config, in_situ_quant)?;

        if !self.inner.supports_paged_attention(&config)? {
            paged_attn_config = None;
        }

        debug!("Prompt chunk size is {ATTENTION_CHUNK_SIZE}.");

        let use_nccl = hanzo_quant::distributed::use_nccl();

        let available_devices = if let Ok(payload) = env::var(distributed::IS_DAEMON_FLAG) {
            let payload: WorkerTransferData = serde_json::from_str(&payload)?;
            let WorkerTransferData::Init { id: _, worker_rank } = payload;
            vec![hanzo_ml::Device::new_cuda(worker_rank + 1)?]
        } else if use_nccl {
            vec![hanzo_ml::Device::new_cuda(0)?]
        } else {
            device_map::get_all_similar_devices(device)?
        };
        #[cfg(feature = "cuda")]
        for device in &available_devices {
            if let Device::Cuda(dev) = device {
                unsafe { dev.disable_event_tracking() };
            }
        }
        let device = if use_nccl || cfg!(feature = "ring") {
            available_devices[0].clone()
        } else {
            device.clone()
        };
        let admission_lease =
            crate::utils::memory_admission::ScopedLoadLease::acquire_for_files_with_isq(
                &device,
                &self.model_id,
                paths.get_weight_filenames(),
                in_situ_quant,
                0,
            )?;

        crate::utils::cuda_mempool::set_pool_retain_all(&device)?;

        // If auto, convert to Map if not using nccl
        let mut max_kv_tokens: Option<usize> = None;
        if use_nccl || cfg!(feature = "ring") {
            mapper = DeviceMapSetting::DummyNccl {
                nm_device: available_devices[0].clone(),
            };
        } else if let DeviceMapSetting::Auto(params) = mapper.clone() {
            max_kv_tokens = Some(params.max_seq_len() * params.max_batch_size());
            // Initial dtype
            let dtype = dtype.try_into_dtype(&available_devices.iter().collect::<Vec<_>>())?;

            // ISQ or UQFF: quantized path
            // Match logic below where UQFF has priority
            let (layer_sizes_in_bytes, non_mapped_size_in_bytes, total_model_size_in_bytes) =
                if let Some(serialized) = &*self.from_uqff.read().unwrap() {
                    let weight_pack_factor = {
                        let ser_artifacts = unsafe {
                            hanzo_quant::safetensors::MmapedSafetensors::multi(serialized)?
                        };
                        let mut total_pack_factors = 0;
                        let total_tensors = ser_artifacts.tensors().len();
                        for (_, artifact) in ser_artifacts.tensors() {
                            let artifact = artifact.data();
                            // NOTE(hanzoai): isq type is ALWAYS byte 4 (5th) of the tensor.
                            let isq_type = artifact[hanzo_quant::UQFF_QUANT_TYPE_OFFSET];
                            let pack_factor = match QuantizedSerdeType::try_from(isq_type as usize)?
                            {
                                QuantizedSerdeType::Hqq => {
                                    HqqLayer::get_isq_type_from_uqff(Cow::Borrowed(artifact))?
                                        .pack_factor(dtype)
                                }
                                QuantizedSerdeType::Gguf => {
                                    GgufMatMul::get_isq_type_from_uqff(Cow::Borrowed(artifact))?
                                        .pack_factor(dtype)
                                }
                                QuantizedSerdeType::Fp8 => IsqType::F8E4M3.pack_factor(dtype),
                                QuantizedSerdeType::Unquant => 1,
                                QuantizedSerdeType::Afq => {
                                    AfqLayer::get_isq_type_from_uqff(Cow::Borrowed(artifact))?
                                        .pack_factor(dtype)
                                }
                                QuantizedSerdeType::F8Q8 => IsqType::F8Q8.pack_factor(dtype),
                                QuantizedSerdeType::Mxfp4 => IsqType::MXFP4.pack_factor(dtype),
                            };
                            total_pack_factors += pack_factor;
                        }

                        total_pack_factors / total_tensors
                    };

                    let layer_sizes_in_bytes = self.inner.layer_sizes_in_bytes(
                        &config,
                        dtype,
                        weight_pack_factor,
                        None,
                    )?;
                    let non_mapped_size_in_bytes = self.inner.non_mapped_size_in_bytes(
                        &config,
                        dtype,
                        weight_pack_factor,
                        None,
                    )?;
                    let layer_sizes_sum = layer_sizes_in_bytes.iter().sum::<usize>();
                    (
                        layer_sizes_in_bytes,
                        non_mapped_size_in_bytes,
                        layer_sizes_sum + non_mapped_size_in_bytes,
                    )
                } else if let Some(isq) = in_situ_quant {
                    let weight_pack_factor = isq.pack_factor(dtype);
                    let layer_sizes_in_bytes = self.inner.layer_sizes_in_bytes(
                        &config,
                        dtype,
                        weight_pack_factor,
                        None,
                    )?;
                    let non_mapped_size_in_bytes = self.inner.non_mapped_size_in_bytes(
                        &config,
                        dtype,
                        weight_pack_factor,
                        None,
                    )?;
                    let layer_sizes_sum = layer_sizes_in_bytes.iter().sum::<usize>();
                    (
                        layer_sizes_in_bytes,
                        non_mapped_size_in_bytes,
                        layer_sizes_sum + non_mapped_size_in_bytes,
                    )
                } else {
                    // Be sure to get the weight pack factor here; we might be loading a prequantized model.
                    let weight_pack_factor =
                        QuantizationConfigShim::get_quant_config_pack_factor(&config, dtype)?;
                    let layer_sizes_in_bytes = self.inner.layer_sizes_in_bytes(
                        &config,
                        dtype,
                        weight_pack_factor,
                        None,
                    )?;
                    let non_mapped_size_in_bytes = self.inner.non_mapped_size_in_bytes(
                        &config,
                        dtype,
                        weight_pack_factor,
                        None,
                    )?;
                    let layer_sizes_sum = layer_sizes_in_bytes.iter().sum::<usize>();
                    (
                        layer_sizes_in_bytes,
                        non_mapped_size_in_bytes,
                        layer_sizes_sum + non_mapped_size_in_bytes,
                    )
                };

            let new = auto_device_map::get_device_layers(
                &*self.inner,
                &config,
                self.inner.num_layers(&config)?,
                layer_sizes_in_bytes,
                non_mapped_size_in_bytes,
                total_model_size_in_bytes,
                &available_devices,
                dtype,
                &params,
                paged_attn_config.as_ref(),
            )?;
            mapper = DeviceMapSetting::Map(new);
        }

        let pipeline_mapper = mapper.into_mapper(
            self.inner.num_layers(&config)?,
            &device,
            self.config.topology.as_ref(),
            &available_devices,
        )?;
        let mapper = mapper.into_mapper(
            self.inner.num_layers(&config)?,
            &device,
            self.config.topology.as_ref(),
            &available_devices,
        )?;
        let mut layer_devices = Vec::new();
        for layer in 0..self.inner.num_layers(&config)? {
            let device = mapper.device_for(layer, false).cloned();
            layer_devices.push(device);
        }
        let dtype = mapper.get_min_dtype(dtype)?;
        measured.applied("dtype", &format!("{dtype:?}"));
        if in_situ_quant.is_some() {
            measured.applied(
                "isq_organization",
                &format!("{:?}", self.config.organization),
            );
        }

        // TODO: PagedAttention is not supported with CPU for now.
        // This check is not really necessary because `get_device_layers` should prevent it.
        let mapping_uses_cpu = mapper.get_unique_devices().iter().any(Device::is_cpu);
        if mapping_uses_cpu && paged_attn_config.is_some() {
            warn!("Device mapping contains a mix of GPU and CPU. There is no CPU support for PagedAttention, disabling PagedAttention.");
            paged_attn_config = None;
        }

        trace!("Model config: {:?}", self.inner.get_config_repr(&config)?);
        if crate::using_flash_attn() {
            once_log_info("FlashAttention is enabled.");
        }

        let topology_overrides = self
            .config
            .topology
            .as_ref()
            .map(|topology| {
                topology
                    .pattern_overrides()
                    .into_iter()
                    .map(|(regex, layer)| ImmediateIsqOverride {
                        predicate: regex,
                        ty: layer.isq,
                        device: layer.device.clone(),
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let has_override_isq = topology_overrides
            .iter()
            .any(|override_entry| override_entry.ty.is_some());
        let topology_requires_post_quant = self
            .config
            .topology
            .as_ref()
            .is_some_and(|topology| topology.requires_post_quantization());

        let allow_immediate_cli = self.config.imatrix.is_none()
            && self.config.calibration_file.is_none()
            && in_situ_quant.is_some();

        let mut immediate_ty = None;
        let mut immediate_predicates = Vec::new();
        if allow_immediate_cli {
            immediate_ty = in_situ_quant;
            immediate_predicates =
                if matches!(self.config.organization, IsqOrganization::MoeExpertsOnly) {
                    self.inner.immediate_isq_predicates_moqe(&config)?
                } else {
                    self.inner.immediate_isq_predicates(&config)?
                };
            info!("Applying ISQ to {in_situ_quant:?}");
            if immediate_predicates.is_empty() {
                warn!("No predicates for this model and ISQ setting detected. ISQ will not be applied to any weights!");
            }
        }

        let use_immediate = allow_immediate_cli || has_override_isq;
        if use_immediate {
            let (pool, num_threads) = hanzo_quant::create_isq_thread_pool(immediate_ty);
            info!("Applying immediate ISQ in parallel on {num_threads} threads.");
            hanzo_quant::set_immediate_isq_with_pool(
                immediate_ty,
                immediate_predicates.clone(),
                topology_overrides.clone(),
                pool,
            );
        }

        // Logic for ISQ here: if no calibration (i.e imatrix), then allow immediate ISQ. Otherwise, back to normal.
        let mut loading_isq = if use_immediate {
            false
        } else {
            in_situ_quant.is_some()
        };
        if self.config.imatrix.is_some() || self.config.calibration_file.is_some() {
            loading_isq = true;
        }
        loading_isq |= topology_requires_post_quant;
        loading_isq |= self.config.from_uqff.is_some();

        if self.config.imatrix.is_some() && self.config.calibration_file.is_some() {
            anyhow::bail!(
                "`imatrix` and `calibration_file` were both specified, this is not allowed."
            );
        }

        // Load onto the regular device if not using isq or if the calibration file is specified.
        // For immediate ISQ on discrete GPUs, load to CPU: the mapper will set the correct target
        // device per-layer, and linear constructors will override to CPU for ISQ-targeted weights.
        // On integrated/unified memory systems (e.g. Grace Blackwell), CPU and GPU share memory,
        // so we load directly to the device.
        let load_device = if !loading_isq || self.config.calibration_file.is_some() {
            loading_isq = false;
            if use_immediate && !crate::utils::normal::is_integrated_gpu(&device) {
                Device::Cpu
            } else {
                device.clone()
            }
        } else {
            Device::Cpu
        };

        let is_xlora = self.kind.is_adapted_and(|a| a.is_x_lora());

        let attention_mechanism = if paged_attn_config.is_some() {
            AttentionImplementation::PagedAttention
        } else {
            AttentionImplementation::Eager
        };

        let multi_progress = Arc::new(new_multi_progress());

        // Load matformer slicing config if provided
        let matformer_slicing_config = if let Some(matformer_path) =
            &self.config.matformer_config_path
        {
            use crate::matformer::{MatformerConfig, MatformerSliceConfig};
            info!("Loading Matformer config from {:?}", matformer_path);
            let config = Arc::new(MatformerConfig::from_file(matformer_path)?);

            if let Some(slice_name) = &self.config.matformer_slice_name {
                info!("Using Matformer slice: {}", slice_name);
                Some(MatformerSliceConfig::new(slice_name.clone(), config))
            } else {
                // If no slice name is provided but config exists, we'll need to handle this
                // For now, return None and let the model handle the default slice selection
                warn!("Matformer config loaded but no slice name specified. Models will use their default slice.");
                None
            }
        } else {
            None
        };

        info!(
            "{}",
            WeightLoadingMode::from(WeightLoadingState {
                from_uqff: self.config.from_uqff.is_some(),
                loading_isq,
                immediate_isq: use_immediate,
                write_uqff: self.config.write_uqff.is_some(),
            })
            .message("model")
        );

        let mut model = if use_nccl || cfg!(feature = "ring") {
            let (mapper, sharded_vb) = distributed::prepare_distributed_mapper(
                dtype,
                &device,
                &available_devices,
                silent,
                &config,
                loading_isq,
                self.config.from_uqff.is_some(),
                self.config.organization,
                &*self.inner,
                &**paths,
            )?;

            // Special case for where things can be more optimially loaded.
            match self.kind {
                ModelKind::Normal => normal_model_loader_sharded!(
                    sharded_vb,
                    config,
                    self.inner,
                    mapper,
                    loading_isq,
                    device.clone(),
                    attention_mechanism,
                    multi_progress.clone(),
                    matformer_slicing_config.clone(),
                    self.switch_linear_adapter_layers.clone(),
                ),
                ModelKind::Adapter {
                    adapter: AdapterKind::XLora,
                } => xlora_model_loader!(
                    paths,
                    Some(dtype),
                    &load_device,
                    layer_devices.clone(),
                    config,
                    self.inner,
                    silent,
                    mapper,
                    loading_isq,
                    device.clone(),
                    multi_progress.clone(),
                    matformer_slicing_config.clone(),
                ),
                ModelKind::Adapter {
                    adapter: AdapterKind::Lora,
                } => lora_model_loader!(
                    paths,
                    Some(dtype),
                    &load_device,
                    layer_devices.clone(),
                    config,
                    self.inner,
                    silent,
                    mapper,
                    loading_isq,
                    self.config.from_uqff.is_some(),
                    device.clone(),
                    attention_mechanism,
                    matches!(self.config.organization, IsqOrganization::MoeExpertsOnly),
                    multi_progress.clone(),
                    matformer_slicing_config.clone(),
                ),
                _ => unreachable!(),
            }
        } else {
            match self.kind {
                ModelKind::Normal => normal_model_loader!(
                    paths,
                    Some(dtype),
                    &load_device,
                    layer_devices.clone(),
                    config,
                    self.inner,
                    silent,
                    mapper,
                    loading_isq,
                    self.config.from_uqff.is_some(),
                    device.clone(),
                    attention_mechanism,
                    matches!(self.config.organization, IsqOrganization::MoeExpertsOnly),
                    multi_progress.clone(),
                    matformer_slicing_config.clone(),
                    self.switch_linear_adapter_layers.clone(),
                ),
                ModelKind::Adapter {
                    adapter: AdapterKind::XLora,
                } => xlora_model_loader!(
                    paths,
                    Some(dtype),
                    &load_device,
                    layer_devices.clone(),
                    config,
                    self.inner,
                    silent,
                    mapper,
                    loading_isq,
                    device.clone(),
                    multi_progress.clone(),
                    matformer_slicing_config.clone(),
                ),
                ModelKind::Adapter {
                    adapter: AdapterKind::Lora,
                } => lora_model_loader!(
                    paths,
                    Some(dtype),
                    &load_device,
                    layer_devices.clone(),
                    config,
                    self.inner,
                    silent,
                    mapper,
                    loading_isq,
                    self.config.from_uqff.is_some(),
                    device.clone(),
                    attention_mechanism,
                    matches!(self.config.organization, IsqOrganization::MoeExpertsOnly),
                    multi_progress.clone(),
                    matformer_slicing_config.clone(),
                ),
                _ => unreachable!(),
            }
        };
        if let Some(ref adapter_path) = self.switch_linear_adapter {
            let spec = crate::models::zen7_adapters::SwitchLinearAdapterSpec::from_path(
                &self.model_id,
                adapter_path,
            )?;
            measured.require(&spec.safetensors_path)?;
            let sku = spec.sku.clone();
            model.register_switch_linear_adapter(spec)?;
            model.set_default_switch_linear_adapter(sku);
        }
        if let Some(ref bundle_path) = self.compressed_delta_bundle {
            let spec = crate::models::zen7_adapters::CompressedDeltaSpec::from_path(
                &self.model_id,
                bundle_path,
            )?;
            measured.require(&spec.safetensors_path)?;
            let sku = spec.sku.clone();
            model.register_compressed_delta_bundle(spec)?;
            model.set_default_compressed_delta_bundle(Some(sku));
        }

        let tokenizer = get_tokenizer(paths.get_tokenizer_filename(), None)?;
        let gen_conf: Option<GenerationConfig> = paths.get_gen_conf_filename().and_then(|f| {
            match serde_json::from_str::<GenerationConfig>(
                &hanzo_quant::pinned::read_to_string(f).unwrap(),
            ) {
                Ok(conf) => Some(conf),
                Err(e) => {
                    warn!("Failed to parse generation_config.json: {}", e);
                    None
                }
            }
        });

        let chat_template_explicit = paths
            .get_chat_template_explicit()
            .as_ref()
            .map(|x| x.to_string_lossy().to_string());
        let chat_template = get_chat_template(
            paths,
            self.jinja_explicit.as_ref(),
            chat_template_explicit.as_ref(),
            self.chat_template.as_ref(),
            None,
        );

        if let Some(calibration_file) = &self.config.calibration_file {
            let calibration_data = hanzo_quant::pinned::read_to_string(calibration_file)?;
            // Tokenize, don't add bos yet
            let tokens = tokenizer
                .encode_fast(calibration_data, false)
                .map_err(anyhow::Error::msg)?
                .get_ids()
                .to_vec();
            info!(
                "Collecting imatrix from calibration file `{}` of {} tokens.",
                calibration_file.display(),
                tokens.len()
            );
            let bos_tok_id = chat_template
                .bos_tok()
                .as_deref()
                .and_then(|tok| tokenizer.token_to_id(tok));

            match self.config.organization {
                IsqOrganization::Default => model.begin_track_stats()?,
                IsqOrganization::MoeExpertsOnly => model.begin_track_stats_moe_experts_only()?,
            }

            const CHUNK_SIZE: usize = 1024;
            let n_chunks = tokens.len().div_ceil(CHUNK_SIZE);
            let start = Instant::now();
            for (i, chunk) in tokens.chunks(CHUNK_SIZE).enumerate() {
                let mut chunk = chunk.to_vec();
                if let Some(bos_tok_id) = bos_tok_id {
                    chunk.insert(0, bos_tok_id);
                }
                let chunk_len = chunk.len();

                let start = Instant::now();
                let inputs = make_prompt_chunk(
                    0,
                    vec![&chunk],
                    &[0],
                    &load_device,
                    None,
                    false,
                    None,
                    Some(pipeline_mapper.as_ref()),
                    None,
                    model.config().sliding_window,
                )?;

                let input = inputs.input.to_device(model.device())?;
                let mut ctx = ModelForwardContext::new(
                    &inputs.positions,
                    &inputs.context_lens,
                    &inputs.position_ids,
                    None,
                    &inputs.flash_meta,
                );
                model.forward(&input, &mut ctx)?;

                match model.cache_mut() {
                    EitherCache::Full(full) => {
                        for layer in &mut *full.lock() {
                            *layer = None
                        }
                    }
                    EitherCache::Normal(normal) => {
                        for layer in &mut *normal.lock().unwrap().0 {
                            layer.reset();
                        }
                    }
                    EitherCache::Hybrid(hybrid) => {
                        hybrid.lock().unwrap().reset();
                    }
                }

                let end = Instant::now();
                info!(
                    "Processed chunk {}/{n_chunks} ({chunk_len} tokens), {:.2}s",
                    i + 1,
                    end.duration_since(start).as_secs_f32()
                );
            }
            load_device.synchronize()?;
            let end = Instant::now();
            info!(
                "Finished collecting imatrix in {:.2}s",
                end.duration_since(start).as_secs_f32()
            );
        }

        // Only if loading from UQFF
        let should_serialize = self.config.write_uqff.is_some();
        let should_quantize_pass = loading_isq;

        if (should_quantize_pass || should_serialize) && self.config.from_uqff.is_none() {
            let imatrix_source = if should_quantize_pass {
                match (
                    self.config.imatrix.as_ref(),
                    self.config.calibration_file.is_some(),
                ) {
                    (None, false) => None,
                    (Some(file), false) => Some(ImatrixDataSource::File(file)),
                    (None, true) => Some(ImatrixDataSource::Collected),
                    (Some(_), true) => unreachable!(),
                }
            } else {
                None
            };

            if should_quantize_pass {
                debug!("Applying ISQ to all ranks.");
            } else {
                debug!("Serializing existing ISQ tensors without additional quantization.");
            }

            let multi_progress = Arc::new(new_multi_progress());

            model.quantize(
                in_situ_quant,
                model.device().clone(),
                self.config.topology.as_ref(),
                silent,
                imatrix_source,
                self.config.organization,
                should_quantize_pass,
                self.config.write_uqff.as_ref(),
                UqffFullSer {
                    tokenizer: &tokenizer,
                    template_filename: paths.get_template_filename(),
                    generation_config: paths.get_gen_conf_filename(),
                    config: config.clone(),
                    processor_filename: &None,
                    preprocessor_filename: &None,
                    modules: None,
                    module_paths: None,
                },
                multi_progress.clone(),
            )?;
        } else if let Some(from_uqff) = &*self.from_uqff.read().unwrap() {
            model.load_from_artifacts(
                device.clone(),
                self.config.topology.as_ref(),
                silent,
                from_uqff,
            )?;
        }

        let paged_attn_config = if matches!(
            self.kind,
            ModelKind::Adapter {
                adapter: AdapterKind::XLora
            }
        ) {
            warn!(
                "Adapter parallel_models do not currently support PagedAttention, running without"
            );
            None
        } else {
            paged_attn_config
        };

        let model_metadata = model.model_config();
        let (cache_config, cache_engine) = if let Some(paged_attn_config) = paged_attn_config {
            // On unified memory the KV is planned against the device budget, charged with the
            // weights: the loader's estimate, the number the device mapper planned with. An ISQ
            // load changes the weights' size, so it falls back to what is left after loading.
            let weight_estimate =
                if crate::utils::normal::is_integrated_gpu(&device) && in_situ_quant.is_none() {
                    Some(
                        self.inner
                            .layer_sizes_in_bytes(&config, dtype, 1, None)?
                            .iter()
                            .sum::<usize>()
                            + self
                                .inner
                                .non_mapped_size_in_bytes(&config, dtype, 1, None)?,
                    )
                } else {
                    None
                };
            let cache_config = calculate_cache_config(
                paged_attn_config.mem_gpu,
                paged_attn_config.block_size,
                dtype,
                paged_attn_config.cache_type,
                model_metadata.as_ref(),
                &device,
                &pipeline_mapper
                    .get_unique_devices()
                    .into_iter()
                    .map(Some)
                    .collect::<Vec<_>>(),
                silent,
                weight_estimate,
                max_kv_tokens,
            )?;

            let mut layer_devices = Vec::new();
            for layer in 0..self.inner.num_layers(&config)? {
                let device = model.get_layers().1.device_for(layer, false).cloned();
                layer_devices.push(device);
            }
            let cache_engine = CacheEngine::new(
                model_metadata.as_ref(),
                &cache_config,
                dtype,
                model.device(),
                layer_devices.clone(),
            )?;

            (Some(cache_config), Some(cache_engine))
        } else {
            (None, None)
        };

        let max_seq_len = model.max_seq_len();
        let qsa_sliding_capable = model.supports_qsa_sliding_window();
        let qsa_unlimited_active = qsa_sliding_capable
            && cache_config.is_none()
            && crate::kv_cache::QsaSlidingWindowConfig::global().is_some();
        let num_hidden_layers = match model.cache() {
            EitherCache::Full(full) => full.lock().len(),
            EitherCache::Normal(normal) => normal.lock().unwrap().0.len(),
            EitherCache::Hybrid(hybrid) => hybrid.lock().unwrap().num_layers(),
        };
        let generation_defaults = gen_conf
            .as_ref()
            .and_then(GenerationConfig::generation_defaults);
        let eos = calculate_eos_tokens(&chat_template, gen_conf.as_ref(), &tokenizer);
        let llg_factory = build_llg_factory(tokenizer.clone(), eos.first().copied())?;
        let sliding_window = model.config().sliding_window;
        #[cfg(feature = "cuda")]
        info!(
            "cuda_decode_graph eligibility: model={} eligible={} enabled={} single_seq_only={}",
            self.model_id,
            model.supports_cuda_decode_graphs(),
            cuda_decode_graphs_enabled(),
            model.cuda_decode_graph_single_seq_only(),
        );
        admission_lease.commit();
        Ok(Arc::new(Mutex::new(NormalPipeline {
            model,
            tokenizer: tokenizer.into(),
            no_kv_cache: self.no_kv_cache,
            chat_template: Arc::new(chat_template),
            non_granular_state: self.tgt_non_granular_index.map(|tgt_non_granular_index| {
                NonGranularState {
                    non_granular_index: Arc::new(Mutex::new(0)),
                    tgt_non_granular_index,
                }
            }),
            model_id: self.model_id.clone(),
            measured,
            metadata: Arc::new(GeneralMetadata {
                max_seq_len,
                llg_factory: Some(llg_factory),
                no_kv_cache: self.no_kv_cache,
                no_prefix_cache: is_xlora || qsa_unlimited_active,
                num_hidden_layers,
                eos_tok: eos,
                kind: self.kind.clone(),
                is_xlora,
                activation_dtype: dtype,
                sliding_window,
                cache_config,
                cache_engine,
                model_metadata: Some(model_metadata),
                modalities: Modalities {
                    input: vec![SupportedModality::Text],
                    output: vec![SupportedModality::Text],
                },
                qsa_sliding_capable,
            }),
            topology: self.config.topology.clone(),
            silent,
            organization: self.config.organization,
            #[cfg(feature = "cuda")]
            cuda_decode_graph: StdMutex::new(CudaDecodeGraphState::default()),
            #[cfg(feature = "metal")]
            metal_decode_graph: StdMutex::new(MetalDecodeGraphState::default()),
            template_filename: paths.get_template_filename().clone(),
            generation_config: paths.get_gen_conf_filename().cloned(),
            generation_defaults,
            config,
            imatrix: self.config.imatrix.clone(),
            mapper: pipeline_mapper,
            draft_proposer: None,
            drafter: None,
            forward_telemetry: crate::pipeline::AtomicForwardStepTelemetry::default(),
        })))
    }

    fn get_id(&self) -> String {
        self.model_id.clone()
    }

    fn get_kind(&self) -> ModelKind {
        self.kind.clone()
    }
}

impl PreProcessingMixin for NormalPipeline {
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
        Some(self.chat_template.clone())
    }
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
        None
    }
}

impl IsqPipelineMixin for NormalPipeline {
    fn re_isq_model(&mut self, dtype: IsqType) -> Result<()> {
        self.measured.requantizing();
        let device = self.device().clone();
        let multi_progress = Arc::new(new_multi_progress());
        self.model.quantize(
            Some(dtype),
            device.clone(),
            self.topology.as_ref(),
            self.silent,
            self.imatrix.as_ref().map(ImatrixDataSource::File),
            self.organization,
            true,
            None,
            UqffFullSer {
                tokenizer: &self.tokenizer,
                template_filename: &self.template_filename,
                generation_config: self.generation_config.as_ref(),
                config: self.config.clone(),
                processor_filename: &None,
                preprocessor_filename: &None,
                modules: None,
                module_paths: None,
            },
            multi_progress.clone(),
        )?;
        self.measured.requantized(dtype);
        Ok(())
    }
}

impl CacheManagerMixin for NormalPipeline {
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]) {
        match self.model.cache() {
            EitherCache::Full(_) => FullCacheManager.clone_in_cache(self, seqs, false),
            EitherCache::Normal(_) => NormalCacheManager.clone_in_cache(self, seqs, false),
            EitherCache::Hybrid(_) => HybridCacheManager.clone_in_cache(self, seqs, false),
        }
    }
    fn clone_out_cache(&self, seqs: &mut [&mut Sequence]) {
        match self.model.cache() {
            EitherCache::Full(_) => FullCacheManager.clone_out_cache(self, seqs, false),
            EitherCache::Normal(_) => NormalCacheManager.clone_out_cache(self, seqs, false),
            EitherCache::Hybrid(_) => HybridCacheManager.clone_out_cache(self, seqs, false),
        }
    }
    fn set_none_cache(
        &self,
        seqs: &mut [&mut Sequence],
        reset_non_granular: bool,
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    ) {
        match self.model.cache() {
            EitherCache::Full(_) => {
                FullCacheManager.set_none_cache(self, seqs, modify_draft_cache, false)
            }
            EitherCache::Normal(_) => NormalCacheManager.set_none_cache(
                self,
                seqs,
                modify_draft_cache,
                load_preallocated_cache,
            ),
            EitherCache::Hybrid(_) => HybridCacheManager.set_none_cache(
                self,
                seqs,
                modify_draft_cache,
                load_preallocated_cache,
            ),
        }
        if reset_non_granular {
            self.reset_non_granular_state()
        }
    }
    fn cache(&self) -> &EitherCache {
        self.model.cache()
    }
}

impl MetadataMixin for NormalPipeline {
    fn device(&self) -> Device {
        self.model.device().clone()
    }
    fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
        Some(self.tokenizer.clone())
    }
    fn name(&self) -> String {
        self.model_id.clone()
    }
    fn measured(&self) -> Option<Arc<crate::pipeline::Measured>> {
        Some(self.measured.clone())
    }
    fn reset_non_granular_state(&self) {
        if let Some(s) = self.non_granular_state.as_ref() {
            *self.cache().full().get_scalings_cache() = None;
            *get_mut_arcmutex!(s.non_granular_index) = 0;
        }
    }
    fn cleanup_cuda_graphs(&self) {
        #[cfg(feature = "cuda")]
        {
            let mut state = self
                .cuda_decode_graph
                .lock()
                .expect("CUDA graph mutex poisoned");
            info!(
                "cuda_decode_graph summary: model={} eligible={} enabled={} single_seq_only={} captures={} replays={} evictions={} eager_steps={} disabled={}",
                self.model_id,
                self.model.supports_cuda_decode_graphs(),
                cuda_decode_graphs_enabled(),
                self.model.cuda_decode_graph_single_seq_only(),
                state.captures,
                state.replays,
                state.evictions,
                state.eager_steps,
                state.disabled,
            );
            state.entries.clear();
        }
        #[cfg(feature = "metal")]
        {
            self.metal_decode_graph
                .lock()
                .expect("Metal graph mutex poisoned")
                .entries
                .clear();
        }
    }
    fn get_metadata(&self) -> Arc<GeneralMetadata> {
        self.metadata.clone()
    }
    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        self.generation_defaults.clone()
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
        Some(&*self.mapper)
    }
}

impl crate::speculative::driver::SpeculativePipelineExt for NormalPipeline {
    fn has_speculative_proposer(&self) -> bool {
        self.draft_proposer.is_some() || self.model.has_speculative_proposer()
    }

    fn speculative_proposal_len(&self) -> Option<usize> {
        match self.draft_proposer.as_ref() {
            Some(proposer) => Some(proposer.proposal_len()),
            None => self.model.speculative_proposal_len(),
        }
    }

    fn speculative_target_hiddens(
        &self,
        rows: &[(usize, usize)],
    ) -> hanzo_ml::Result<Option<Tensor>> {
        if self.draft_proposer.is_some() {
            return Ok(None);
        }
        self.model.speculative_target_hiddens(rows)
    }

    fn speculative_target_hidden_layers(
        &self,
        rows: &[(usize, usize)],
    ) -> hanzo_ml::Result<Option<crate::speculative::HiddenWindow>> {
        // Unconditional delegate: DSpark's proposer lives in `draft_proposer` but reads the
        // TARGET's captured multi-layer hiddens. Non-capture targets return `None` here, so
        // classic draft-model / no-proposer runs are unaffected.
        self.model.speculative_target_hidden_layers(rows)
    }

    fn speculative_propose(
        &mut self,
        ctx: crate::speculative::SpeculativeProposeBatchCtx<'_>,
    ) -> hanzo_ml::Result<Option<crate::speculative::SpeculativeProposalBatch>> {
        if let Some(proposer) = self.draft_proposer.as_mut() {
            return Ok(Some(proposer.propose(ctx, None)?));
        }
        self.model.speculative_propose(ctx)
    }

    fn build_speculative_verify_inputs(
        &self,
        input_meta: InputMetadata,
        prior: Vec<Vec<u32>>,
    ) -> hanzo_ml::Result<Box<dyn Any>> {
        Ok(Box::new(ModelInputs {
            input_ids: input_meta.input,
            input_ids_full: None,
            prior,
            seqlen_offsets: input_meta.positions,
            seqlen_offsets_full: None,
            context_lens: input_meta.context_lens,
            position_ids: input_meta.position_ids,
            paged_attn_meta: input_meta.paged_attn_meta,
            flash_meta: input_meta.flash_meta,
            flash_meta_full: None,
            memory_snapshots: Vec::new(),
            memory_scopes: Vec::new(),
            passes: Vec::new(),
            adapter_skus: Vec::new(),
            latent_edits: Vec::new(),
            latent_edit_recorders: Vec::new(),
        }))
    }
}

#[cfg(any(feature = "cuda", feature = "metal"))]
impl NormalPipeline {
    fn draft_needs_target_hiddens(&self) -> bool {
        self.draft_proposer
            .as_ref()
            .is_some_and(|p| p.needs_target_hiddens())
            && !self.model.is_speculative_capture_paused()
    }
}

#[cfg(feature = "cuda")]
impl NormalPipeline {
    #[allow(clippy::too_many_arguments)]
    fn try_cuda_decode_graph_forward(
        &self,
        input_ids: &Tensor,
        prior: &[Vec<u32>],
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        position_ids: &[usize],
        paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        flash_meta: &FlashParams,
        pinned_snapshot: Option<&Arc<crate::memory::OverlaySnapshot>>,
        memory_scope: &crate::memory::RequestMemoryScope,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> hanzo_ml::Result<Option<Tensor>> {
        use crate::models::zen7_telemetry::{self, DecodeGraphFallbackReason as FallbackReason};
        let Some((kv_cache, metadata)) = paged_attn_meta else {
            return Ok(None);
        };
        let (batch, q_len) = input_ids.dims2()?;
        if q_len != 1 || metadata.is_first_prompt_chunk || metadata.num_cached_tokens.is_some() {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::PrefillOrCachedTokens);
            return Ok(None);
        }
        if !cuda_decode_graphs_enabled()
            || !self.model.supports_cuda_decode_graphs()
            || metadata.disable_cuda_graphs
            || !input_ids.device().is_cuda()
        {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        }
        let effective_passes = self.model.effective_decode_passes(passes);
        if crate::recurrence::step_auto_halt() && effective_passes > 1 {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        }
        if self.model.has_speculative_proposer()
            || (batch == 1 && effective_passes <= 1 && self.draft_needs_target_hiddens())
        {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DraftNeedsTargetHiddens);
            return Ok(None);
        }
        let qsa_cfg = self.model.qsa_decode_graph_config();
        let max_kv_len = metadata
            .max_context_len
            .unwrap_or_else(|| seqlen_offsets.iter().copied().max().unwrap_or(0) + 1);
        if qsa_cfg.is_none() {
            if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
                if lsa_cfg.active_for_seq_len(max_kv_len) {
                    zen7_telemetry::record_decode_graph_fallback(FallbackReason::LsaActive);
                    return Ok(None);
                }
            }
        }
        if self.model.cuda_decode_graph_single_seq_only() && batch != 1 {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
            return Ok(None);
        }
        if seqlen_offsets.len() != batch
            || context_lens.len() != batch
            || position_ids.len() != batch
            || (passes.len() > 1 && passes.windows(2).any(|w| w[0] != w[1]))
        {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        }
        if let Some(reason) = self.model.decode_graph_ineligible_reason(seqlen_offsets) {
            zen7_telemetry::record_decode_graph_fallback(reason);
            return Ok(None);
        }
        let Some(cache_config) = self.metadata.cache_config.as_ref() else {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
            return Ok(None);
        };
        if let Some(cfg) = qsa_cfg {
            let is_packed_u32_kv = cache_config.cache_type.is_packed_quant()
                || kv_cache
                    .iter()
                    .any(|(k, _)| k.dtype() == hanzo_ml::DType::U32);
            if is_packed_u32_kv
                && crate::models::qsa::decode_graph_needs_packed_kv_read(cfg, seqlen_offsets)
            {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::Other);
                return Ok(None);
            }
        }
        let overlay_snap = match pinned_snapshot {
            Some(s) => Some(Arc::clone(s)),
            None => self.model.memory_overlay_snapshot()?,
        };
        if let Some(ref snap) = overlay_snap {
            if snap.has_contextual_gate {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::ContextualMemoryGate);
                return Ok(None);
            }
            if snap.has_value_proj_delta {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::ValueProjDelta);
                return Ok(None);
            }
            if batch > 1 && snap.is_active() {
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::BatchGtOne);
                return Ok(None);
            }
        }
        let overlay_rev = overlay_snap.as_ref().map_or(0, |s| s.rev);
        let active_state_indices = if batch > 1 {
            self.model.active_recurrent_state_indices()
        } else {
            None
        };
        let pool_gen = self.model.recurrent_pool_generation();
        let pers_pin = self.model.pin_decode_personalization(adapter_skus)?;
        let pers_gen = pers_pin.personalization_gen;
        let is_personalized = pers_pin.is_personalized;
        let key = CudaDecodeGraphKey::new(input_ids, metadata, cache_config.block_size)?
            .with_recurrent_slot(self.model.active_recurrent_slot())
            .with_recurrent_pool_gen(pool_gen)
            .with_overlay_rev(overlay_rev)
            .with_passes(effective_passes)
            .with_personalization(pers_pin.personalization_sig, pers_gen)
            .with_qsa_mode(qsa_cfg, seqlen_offsets, metadata, cache_config.block_size);

        let mut state = self
            .cuda_decode_graph
            .lock()
            .expect("CUDA graph mutex poisoned");
        // Drop any graphs captured against an older recurrent pool allocation or older
        // personalization generation before checking the cache so freed device pointers are
        // never replayed and unmounted adapters/deltas release their pins immediately.
        state.entries.retain(|entry| {
            entry.key.recurrent_pool_gen() == pool_gen
                && entry.key.personalization_gen() == pers_gen
        });
        state.denied.retain(|denied| {
            denied.recurrent_pool_gen() == pool_gen && denied.personalization_gen() == pers_gen
        });
        if state.disabled {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        }
        if state.denied.contains(&key) {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureDenied);
            return Ok(None);
        }

        // Defer CUDA graph capture while FP8 (`F8E4M3`) KV scale calibration is still active
        // so `kv_scale_update` is never baked into the captured graph.
        let is_fp8_kv = kv_cache
            .first()
            .is_some_and(|(k, _)| k.dtype() == hanzo_ml::DType::F8E4M3);
        if is_fp8_kv
            && state.eager_steps
                < crate::paged_attention::layers::paged_attention::KV_SCALE_UPDATE_ITERATION as u64
        {
            state.eager_steps += 1;
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::Fp8KvWarmup);
            return Ok(None);
        }

        let ngram_embed = self.model.compute_decode_ngram_embed(
            prior,
            input_ids,
            metadata.decode_tokens_cpu.as_deref(),
            overlay_snap.as_ref(),
            memory_scope,
        )?;

        if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
            let mut entry = state.entries.remove(pos);
            entry.input_ids.set(input_ids)?;
            if let (Some(var), Some(embed)) = (&entry.ngram_embed, &ngram_embed) {
                var.set(embed)?;
            }
            entry.metadata_buffers.copy_from_with_recurrent(
                metadata,
                seqlen_offsets,
                active_state_indices.as_ref(),
            )?;
            entry
                .graph
                .launch()
                .map_err(|err| hanzo_ml::Error::msg(err.to_string()))?;
            self.model
                .advance_hybrid_seqlen_offset(seqlen_offsets, effective_passes);
            self.forward_telemetry.record_decode_replay();
            zen7_telemetry::record_decode_graph_replay(is_personalized);
            state.replays += 1;
            let logits = entry.logits.clone();
            state.entries.push(entry);
            return Ok(Some(logits));
        }

        let Device::Cuda(cuda_device) = input_ids.device() else {
            zen7_telemetry::record_decode_graph_fallback(FallbackReason::DisabledOrUnsupported);
            return Ok(None);
        };
        let (metadata_buffers, rebound_metadata) =
            CudaDecodeGraphMetadataBuffers::new_with_qsa_and_recurrent(
                metadata,
                seqlen_offsets,
                cache_config.block_size,
                qsa_cfg,
                active_state_indices.as_ref(),
            )?;
        let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();

        let mut ctx = ModelForwardContext::new(
            seqlen_offsets,
            context_lens,
            position_ids,
            Some((kv_cache.as_slice(), &rebound_metadata)),
            flash_meta,
        )
        .with_prior(prior)
        .with_passes(passes)
        .with_adapter_skus(adapter_skus);
        let warmup_logits =
            self.model
                .forward_decode_graph(input_ids, ngram_embed.as_ref(), &mut ctx)?;
        input_ids.device().synchronize()?;

        let capture_key = key.clone();
        let capture_res = {
            let _no_obs = crate::recurrence::suppress_observation_for_capture();
            self.capture_cuda_decode_graph(
                key,
                input_ids,
                ngram_embed.as_ref(),
                &warmup_logits,
                seqlen_offsets,
                context_lens,
                position_ids,
                kv_cache,
                metadata_buffers,
                rebound_metadata,
                flash_meta,
                pers_pin,
                passes,
                adapter_skus,
            )
        };
        match capture_res {
            Ok(entry) => {
                if state.entries.len() >= CUDA_DECODE_GRAPH_CACHE_CAPACITY {
                    state.entries.remove(0);
                    state.evictions += 1;
                    zen7_telemetry::record_decode_graph_eviction();
                }
                state.entries.push(entry);
                state.captures += 1;
                state.eager_steps += 1;
                self.forward_telemetry.record_decode_capture();
                zen7_telemetry::record_decode_graph_capture();
            }
            Err(err) => {
                warn!("CUDA decode graph capture failed (passes={effective_passes}): {err}");
                zen7_telemetry::record_decode_graph_fallback(FallbackReason::CaptureFailed);
                let state = &mut *state;
                crate::pipeline::record_capture_failure(
                    &mut state.denied,
                    &mut state.disabled,
                    &mut state.entries,
                    capture_key,
                    effective_passes,
                );
            }
        }
        Ok(Some(warmup_logits))
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_cuda_decode_graph(
        &self,
        key: CudaDecodeGraphKey,
        input_ids: &Tensor,
        ngram_embed: Option<&Tensor>,
        warmup_logits: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        position_ids: &[usize],
        kv_cache: Vec<(Tensor, Tensor)>,
        metadata_buffers: CudaDecodeGraphMetadataBuffers,
        metadata: PagedAttentionInputMetadata,
        flash_meta: &FlashParams,
        personalization_pin: crate::models::zen7_adapters::Zen7PersonalizationPin,
        passes: &[usize],
        adapter_skus: &[Option<String>],
    ) -> hanzo_ml::Result<CudaDecodeGraphEntry> {
        let input_ids = Var::from_tensor(input_ids)?;
        let ngram_embed = ngram_embed.map(Var::from_tensor).transpose()?;
        let graph_input_ids = input_ids.as_detached_tensor();
        let graph_ngram_embed = ngram_embed.as_ref().map(Var::as_detached_tensor);

        let (graph, logits) =
            capture_cuda_graph_with_output(graph_input_ids.device(), warmup_logits, || {
                let mut ctx = ModelForwardContext::new(
                    seqlen_offsets,
                    context_lens,
                    position_ids,
                    Some((kv_cache.as_slice(), &metadata)),
                    flash_meta,
                )
                .with_passes(passes)
                .with_adapter_skus(adapter_skus);
                self.model.forward_decode_graph(
                    &graph_input_ids,
                    graph_ngram_embed.as_ref(),
                    &mut ctx,
                )
            })?;

        Ok(CudaDecodeGraphEntry {
            key,
            graph,
            input_ids,
            ngram_embed,
            metadata_buffers,
            _metadata: metadata,
            _personalization_pin: personalization_pin,
            logits,
        })
    }

    fn disable_cuda_decode_graph(&self, err: &hanzo_ml::Error) {
        let mut state = self
            .cuda_decode_graph
            .lock()
            .expect("CUDA graph mutex poisoned");
        if !state.disabled {
            warn!("CUDA decode graphs disabled after capture/replay error: {err}");
        }
        state.disabled = true;
        state.entries.clear();
    }
}

#[cfg(feature = "metal")]
impl NormalPipeline {
    /// Metal decode fast path, mirroring [`Self::try_cuda_decode_graph_forward`].
    ///
    /// Unlike CUDA, there is no `cudaGraphLaunch` analog: a "replay" re-runs the model
    /// forward with the cached, stable metadata buffers whose contents were refreshed
    /// in place by [`MetalDecodeGraphMetadataBuffers::copy_from`]. Because the bucketed
    /// key guarantees identical shapes/dtypes/launch geometry, the re-encoded command
    /// stream is identical to the warmed step, and the per-token CPU cost is the cheap
    /// re-encode plus the in-place buffer updates rather than rebuilding metadata
    /// tensors. See `metal_graph.rs` for the rationale and validation notes.
    fn try_metal_decode_graph_forward(
        &self,
        input_ids: &Tensor,
        seqlen_offsets: &[usize],
        context_lens: &[(usize, usize)],
        position_ids: &[usize],
        paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
        flash_meta: &FlashParams,
    ) -> hanzo_ml::Result<Option<Tensor>> {
        if !metal_decode_graphs_enabled() || !self.model.supports_metal_decode_graphs() {
            return Ok(None);
        }
        let (batch, q_len) = input_ids.dims2()?;
        if self.model.has_speculative_proposer()
            || (batch == 1 && self.draft_needs_target_hiddens())
        {
            return Ok(None);
        }
        let Some((kv_cache, metadata)) = paged_attn_meta else {
            return Ok(None);
        };
        let max_kv_len = metadata
            .max_context_len
            .unwrap_or_else(|| seqlen_offsets.iter().copied().max().unwrap_or(0) + 1);
        if let Some(ref lsa_cfg) = crate::attention::LsaConfig::global() {
            if lsa_cfg.active_for_seq_len(max_kv_len) {
                return Ok(None);
            }
        }
        if metadata.is_first_prompt_chunk
            || metadata.disable_cuda_graphs
            || metadata.num_cached_tokens.is_some()
        {
            return Ok(None);
        }
        if q_len != 1
            || seqlen_offsets.len() != batch
            || context_lens.len() != batch
            || position_ids.len() != batch
            || !input_ids.device().is_metal()
        {
            return Ok(None);
        }
        let Some(cache_config) = self.metadata.cache_config.as_ref() else {
            return Ok(None);
        };
        let key = MetalDecodeGraphKey::new(input_ids, metadata, cache_config.block_size)?;

        let mut state = self
            .metal_decode_graph
            .lock()
            .expect("Metal graph mutex poisoned");
        if state.disabled {
            return Ok(None);
        }

        if let Some(pos) = state.entries.iter().position(|entry| entry.key == key) {
            // Replay: refresh the stable buffers in place, then re-run the forward.
            let mut entry = state.entries.remove(pos);
            entry.input_ids.set(input_ids)?;
            entry.metadata_buffers.copy_from(metadata, seqlen_offsets)?;
            let graph_input_ids = entry.input_ids.as_detached_tensor();
            let mut ctx = ModelForwardContext::new(
                seqlen_offsets,
                context_lens,
                position_ids,
                Some((kv_cache.as_slice(), &entry.metadata)),
                flash_meta,
            );
            let logits = self.model.forward(&graph_input_ids, &mut ctx)?;
            state.entries.push(entry);
            return Ok(Some(logits));
        }

        // Warm a new entry: allocate the stable device buffers and rebind metadata to
        // them, run the forward once so all pipelines/buffers are realized + cached,
        // then cache the entry. Mirrors the CUDA warmup forward that precedes capture.
        let Device::Metal(_) = input_ids.device() else {
            return Ok(None);
        };
        let warm_input_ids = Var::from_tensor(input_ids)?;
        let (metadata_buffers, bound_metadata) = MetalDecodeGraphMetadataBuffers::new(
            metadata,
            seqlen_offsets,
            cache_config.block_size,
        )?;
        let entry = MetalDecodeGraphEntry {
            key,
            input_ids: warm_input_ids,
            metadata_buffers,
            metadata: bound_metadata,
        };
        let graph_input_ids = entry.input_ids.as_detached_tensor();
        let mut ctx = ModelForwardContext::new(
            seqlen_offsets,
            context_lens,
            position_ids,
            Some((kv_cache.as_slice(), &entry.metadata)),
            flash_meta,
        );
        let warmup_logits = self.model.forward(&graph_input_ids, &mut ctx)?;
        input_ids.device().synchronize()?;

        if state.entries.len() >= METAL_DECODE_GRAPH_CACHE_CAPACITY {
            state.entries.remove(0);
        }
        state.entries.push(entry);
        Ok(Some(warmup_logits))
    }

    fn disable_metal_decode_graph(&self, err: &hanzo_ml::Error) {
        let mut state = self
            .metal_decode_graph
            .lock()
            .expect("Metal graph mutex poisoned");
        if !state.disabled {
            warn!("Metal decode graphs disabled after warm/replay error: {err}");
        }
        state.disabled = true;
        state.entries.clear();
    }
}

#[async_trait::async_trait]
impl Pipeline for NormalPipeline {
    fn recurrence(&self) -> Option<crate::recurrence::Limits> {
        self.model.recurrence()
    }

    fn recurrence_trained_passes(&self) -> Option<usize> {
        self.model.recurrence_trained_passes()
    }

    fn recurrence_span_layers(&self) -> Option<usize> {
        self.model.recurrence_span_layers()
    }

    fn recurrence_abandon_layer(&self, keep_passes: usize) -> Option<usize> {
        self.model.recurrence_abandon_layer(keep_passes)
    }

    fn recurrence_required_recurrent_pools(&self, passes: usize) -> Option<usize> {
        self.model.recurrence_required_recurrent_pools(passes)
    }

    fn supports_session_memory(&self) -> bool {
        self.model.supports_session_memory()
            && !self.model.has_default_switch_linear_adapter()
            && !self.model.has_default_compressed_delta_bundle()
    }

    fn latent_edit_capabilities(&self) -> crate::latent_edit::LatentEditCapabilities {
        self.model.latent_edit_capabilities(&self.device())
    }

    fn memory_overlay_snapshot(
        &self,
    ) -> hanzo_ml::Result<Option<Arc<crate::memory::OverlaySnapshot>>> {
        self.model.memory_overlay_snapshot()
    }

    fn memory_overlay_handle(&self) -> Option<crate::memory::LiveMemoryOverlayHandle> {
        self.model.memory_overlay_handle()
    }

    fn register_switch_linear_adapter(
        &mut self,
        spec: crate::models::zen7_adapters::SwitchLinearAdapterSpec,
    ) -> anyhow::Result<()> {
        self.model.register_switch_linear_adapter(spec)
    }

    fn has_switch_linear_adapter(&self, sku: &str) -> bool {
        self.model.has_switch_linear_adapter(sku)
    }

    fn register_compressed_delta_bundle(
        &mut self,
        spec: crate::models::zen7_adapters::CompressedDeltaSpec,
    ) -> anyhow::Result<()> {
        self.model.register_compressed_delta_bundle(spec)
    }
    fn unmount_compressed_delta_bundle(&mut self, sku: &str) -> bool {
        self.model.unmount_compressed_delta_bundle(sku)
    }

    fn has_compressed_delta_bundle(&self, sku: &str) -> bool {
        self.model.has_compressed_delta_bundle(sku)
    }

    fn compressed_delta_resident_bytes(&self) -> usize {
        self.model.compressed_delta_resident_bytes()
    }

    fn compile_tier2_alphaedit(
        &self,
        spec: &crate::models::zen7_tier2::InProcessTier2CompileSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2AlphaEditReport> {
        self.model
            .compile_tier2_alphaedit(&self.tokenizer, Some(self.chat_template.as_ref()), spec)
    }

    fn evaluate_tier2_delta(
        &self,
        spec: &crate::models::zen7_tier2::Tier2DeltaEvalSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2DeltaEvalReport> {
        self.model
            .evaluate_tier2_delta(&self.tokenizer, Some(self.chat_template.as_ref()), spec)
    }

    fn compressed_delta_cache_tag(&self, sku: Option<&str>) -> Option<String> {
        self.model.compressed_delta_cache_tag(sku)
    }

    fn has_active_speculative_proposer(&self) -> bool {
        // Gates the step-start staged-token clear (pipeline/mod.rs): without this
        // override the default `false` wipes every staged DSpark/draft proposal
        // before its verify forward — bootstrap-forever, zero accepted drafts
        // (the exact bug class fixed for the GGUF/MTP path earlier).
        self.draft_proposer.is_some() || self.model.has_speculative_proposer()
    }

    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, hanzo_ml::Error> {
        let ModelInputs {
            input_ids,
            input_ids_full,
            prior,
            seqlen_offsets,
            seqlen_offsets_full,
            context_lens,
            position_ids,
            paged_attn_meta,
            flash_meta,
            flash_meta_full,
            memory_snapshots,
            memory_scopes,
            passes,
            adapter_skus,
            latent_edits,
            latent_edit_recorders,
        } = *inputs.downcast().expect("Downcast failed.");
        #[cfg(any(feature = "cuda", feature = "metal"))]
        let dynamic_memory = latent_edits.iter().any(Option::is_some)
            || memory_scopes.iter().any(|s| s.session.is_some());
        #[cfg(feature = "metal")]
        let adapter_active = dynamic_memory
            || self.model.has_default_switch_linear_adapter()
            || self.model.has_default_compressed_delta_bundle()
            || adapter_skus.iter().any(|s| {
                s.as_deref().is_some_and(|sku| {
                    self.model.has_switch_linear_adapter(sku)
                        || self.model.has_compressed_delta_bundle(sku)
                })
            });
        #[cfg(feature = "metal")]
        let overlay_active = adapter_active
            || memory_snapshots
                .iter()
                .any(|s| s.as_ref().is_some_and(|snap| snap.is_active()))
            || self
                .model
                .memory_overlay_snapshot()
                .ok()
                .flatten()
                .is_some_and(|s| s.is_active());
        let metadata = self.get_metadata();
        let paged_attn_meta = match (&metadata.cache_engine, &paged_attn_meta) {
            (Some(cache_engine), Some(meta)) => Some((cache_engine, meta)),
            (Some(_), None) => {
                // This can happen if Rust-side user code is wrong
                hanzo_ml::bail!("Forward step expected a PagedAttention input metadata. This was not provided, please ensure that the scheduler config is correctly configured for PagedAttention.")
            }
            (None, Some(_)) => {
                // This should never happen but we handle it anyway
                hanzo_ml::bail!("Forward step got a PagedAttention input metadata but there is no cache engine. Please raise an issue.")
            }
            (None, None) => None,
        };
        let logits = match self.model.is_xlora() {
            false => {
                let max_passes = passes
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or_else(|| self.recurrence().map_or(1, |l| l.default));
                if let Some((engine, _)) = paged_attn_meta.as_ref() {
                    engine.ensure_passes(max_passes)?;
                }
                let paged_attn_meta = paged_attn_meta
                    .as_ref()
                    .map(|meta| (meta.0.get_kv_cache().clone(), meta.1.clone()));

                #[cfg(feature = "cuda")]
                if !return_raw_logits && !dynamic_memory {
                    let decode_scope = memory_scopes
                        .first()
                        .cloned()
                        .unwrap_or_else(crate::memory::RequestMemoryScope::public_only);
                    let decode_pinned_snapshot = memory_snapshots.first().and_then(|s| s.as_ref());
                    match self.try_cuda_decode_graph_forward(
                        &input_ids,
                        &prior,
                        &seqlen_offsets,
                        &context_lens,
                        &position_ids,
                        paged_attn_meta.as_ref().map(|(a, b)| (a.clone(), b)),
                        &flash_meta,
                        decode_pinned_snapshot,
                        &decode_scope,
                        &passes,
                        &adapter_skus,
                    ) {
                        Ok(Some(logits)) => {
                            return Ok(ForwardInputsResult::CausalGeneration { logits })
                        }
                        Ok(None) => {}
                        Err(err) => self.disable_cuda_decode_graph(&err),
                    }
                }

                #[cfg(feature = "cuda")]
                if input_ids.dims().len() == 2 && input_ids.dims()[1] == 1 {
                    if let Ok(mut state) = self.cuda_decode_graph.lock() {
                        state.eager_steps += 1;
                    }
                }

                #[cfg(feature = "metal")]
                if !return_raw_logits && !overlay_active {
                    match self.try_metal_decode_graph_forward(
                        &input_ids,
                        &seqlen_offsets,
                        &context_lens,
                        &position_ids,
                        paged_attn_meta.as_ref().map(|(a, b)| (a.clone(), b)),
                        &flash_meta,
                    ) {
                        Ok(Some(logits)) => {
                            return Ok(ForwardInputsResult::CausalGeneration { logits })
                        }
                        Ok(None) => {}
                        Err(err) => self.disable_metal_decode_graph(&err),
                    }
                }

                let mut ctx = ModelForwardContext::new(
                    &seqlen_offsets,
                    &context_lens,
                    &position_ids,
                    paged_attn_meta
                        .as_ref()
                        .map(|(kv_cache, meta)| (kv_cache.as_slice(), meta)),
                    &flash_meta,
                )
                .with_prior(&prior)
                .with_memory(&memory_snapshots, &memory_scopes)
                .with_passes(&passes)
                .with_adapter_skus(&adapter_skus)
                .with_latent_edits(&latent_edits, &latent_edit_recorders);
                self.model.forward(&input_ids, &mut ctx)?
            }
            true => self.model.xlora_forward(
                &input_ids,
                input_ids_full.as_ref().unwrap_or(&input_ids),
                &seqlen_offsets,
                seqlen_offsets_full.as_ref().unwrap_or(&seqlen_offsets),
                self.no_kv_cache,
                &self.non_granular_state,
                context_lens,
                position_ids,
                &flash_meta,
                flash_meta_full.as_ref().unwrap_or(&flash_meta),
            )?,
        };
        if return_raw_logits {
            Ok(ForwardInputsResult::RawLogits { logits })
        } else {
            Ok(ForwardInputsResult::CausalGeneration { logits })
        }
    }
    fn note_forward_sequences(&self, seq_ids: &[usize]) {
        let paused = !seq_ids.is_empty()
            && self.draft_proposer.as_ref().is_some_and(|p| {
                seq_ids.len() > crate::speculative::guard::LATENCY_BATCH_MAX
                    || seq_ids.iter().all(|id| p.is_paused_for_seq(Some(*id)))
            });
        self.model.note_speculative_forward(seq_ids);
        self.model.set_speculative_capture_paused(paused);
    }

    fn attach_speculative(
        &mut self,
        config: crate::speculative::SpeculativeConfig,
    ) -> hanzo_ml::Result<()> {
        self.measured
            .attach_drafter(&config)
            .map_err(|e| hanzo_ml::Error::msg(e.to_string()))?;
        if self.get_metadata().cache_engine.is_none()
            && !matches!(
                config,
                crate::speculative::SpeculativeConfig::Off
                    | crate::speculative::SpeculativeConfig::Dspark { .. }
                    | crate::speculative::SpeculativeConfig::Dflash { .. }
                    | crate::speculative::SpeculativeConfig::PromptLookup { .. }
            )
        {
            hanzo_ml::bail!(
                "speculative decoding currently requires PagedAttention for this pipeline."
            );
        }
        if let crate::speculative::SpeculativeConfig::PromptLookup {
            ngram_min,
            ngram_max,
            gamma,
        } = config
        {
            let proposer =
                crate::speculative::PromptLookupProposer::new(ngram_min, ngram_max, gamma)?;
            let info = crate::speculative::SpeculativeAttachInfo::prompt_lookup(
                ngram_min, ngram_max, gamma,
            );
            crate::speculative::logging::log_attach(&info);
            self.drafter = Some(info);
            self.draft_proposer = Some(Box::new(proposer));
            return Ok(());
        }
        if let crate::speculative::SpeculativeConfig::Dspark {
            path,
            confidence_threshold,
        } = config
        {
            // DSpark parallel-block draft on the normal (safetensors) Qwen3 pipeline. Load the
            // draft checkpoint, enable multi-layer hidden capture on the target model, and
            // register the proposer. Draft dtype: F32 on CPU (numeric parity for tests), BF16
            // on accelerators — draft dtype only affects accept rate, never correctness (the
            // target verify decides every emitted token; draft_block casts target hiddens in).
            let dir = std::path::PathBuf::from(&path);
            let cfg =
                crate::models::qwen3_dspark::DSparkConfig::from_json_file(dir.join("config.json"))?;
            let device = self.model.device().clone();
            let dtype = if device.is_cpu() {
                hanzo_ml::DType::F32
            } else {
                hanzo_ml::DType::BF16
            };
            let weights = dir.join("model.safetensors");
            let vb = crate::models::qwen3_dspark::dspark_varbuilder(&weights, dtype, &device)?;
            let capture_layers: Vec<usize> =
                cfg.target_layer_ids.iter().map(|&x| x as usize).collect();
            let block_size = cfg.block_size;
            let draft = crate::models::qwen3_dspark::Qwen3DSpark::load(cfg, vb)?;
            let proposer =
                crate::models::qwen3_dspark::DsparkProposer::new(draft, confidence_threshold);
            // DSpark attends the whole confirmed prefix, so the capture keeps all of it.
            self.model
                .request_speculative_capture(crate::speculative::CaptureRequest {
                    layers: capture_layers,
                    retain: None,
                    dtype: Some(dtype),
                });
            let info =
                crate::speculative::SpeculativeAttachInfo::dspark(block_size, confidence_threshold);
            crate::speculative::logging::log_attach(&info);
            self.drafter = Some(info);
            self.draft_proposer = Some(Box::new(proposer));
            return Ok(());
        }
        if let crate::speculative::SpeculativeConfig::Dflash { path, block_size } = config {
            let heads = self.model.speculative_shared_heads().ok_or_else(|| {
                hanzo_ml::Error::msg(
                    "DFlash 2 decodes through the target's embedding and output head, which this model does not lend",
                )
            })?;
            let proposer = crate::models::qwen3_dflash::DFlash2Proposer::from_checkpoint(
                std::path::Path::new(&path),
                block_size,
                self.model.device(),
                heads,
            )?;
            self.model
                .request_speculative_capture(proposer.capture_request());
            let info = crate::speculative::SpeculativeAttachInfo::dflash(proposer.block_size());
            crate::speculative::logging::log_attach(&info);
            self.drafter = Some(info);
            self.draft_proposer = Some(Box::new(proposer));
            return Ok(());
        }
        if let crate::speculative::SpeculativeConfig::DraftModel { draft, gamma } = config {
            {
                let target_tok = self.tokenizer().ok_or_else(|| {
                    hanzo_ml::Error::msg(
                        "target pipeline has no tokenizer for speculative decoding",
                    )
                })?;
                let draft_guard = draft
                    .try_lock()
                    .map_err(|_| hanzo_ml::Error::msg("draft pipeline is not exclusively owned"))?;
                let draft_tok = draft_guard.tokenizer().ok_or_else(|| {
                    hanzo_ml::Error::msg("draft pipeline has no tokenizer for speculative decoding")
                })?;
                if target_tok.get_vocab(true) != draft_tok.get_vocab(true) {
                    hanzo_ml::bail!(
                        "target and draft tokenizer vocabularies differ; classic speculative decoding requires identical tokenizers."
                    );
                }
            }
            let proposer = crate::speculative::DraftModelProposer::new(draft, gamma)?;
            let info = crate::speculative::SpeculativeAttachInfo::draft_model(gamma);
            crate::speculative::logging::log_attach(&info);
            self.drafter = Some(info);
            self.draft_proposer = Some(Box::new(proposer));
            return Ok(());
        }
        if let Some(info) = self.model.attach_speculative(config)? {
            self.model.log_speculative_attach(&info);
            self.drafter = Some(info);
        }
        Ok(())
    }

    fn drafter(&self) -> Option<crate::speculative::SpeculativeAttachInfo> {
        self.drafter.clone()
    }

    fn take_forward_step_telemetry(&self) -> crate::sequence::ForwardStepTelemetry {
        self.forward_telemetry.take()
    }

    fn retain_speculative_seqs(&mut self, live: &[usize]) {
        if let Some(proposer) = self.draft_proposer.as_mut() {
            proposer.retain_seqs(live);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_sample_speculative_causal_gen(
        &mut self,
        seqs: &mut [&mut Sequence],
        logits: &[Tensor],
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        metadata: Option<crate::pipeline::text_models_inputs_processor::PagedAttentionMeta>,
    ) -> hanzo_ml::Result<bool> {
        use crate::speculative::driver::SpeculativePipelineExt;
        if !self.has_speculative_proposer() {
            crate::speculative::driver::clear_staged_speculative_tokens(seqs);
            return Ok(false);
        }

        let general_metadata = self.get_metadata();
        if let Some(cache_engine) = general_metadata.cache_engine.as_ref() {
            let Some(metadata) = metadata else {
                crate::speculative::driver::clear_staged_speculative_tokens(seqs);
                return Ok(false);
            };
            let cache = crate::speculative::cache::PagedSpeculativeCacheAccess::new(
                &metadata,
                cache_engine,
                self.cache(),
            );
            return crate::speculative::driver::try_sample_speculative_causal_gen(
                self,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                &cache,
            )
            .await;
        }

        // Non-paged path (DSpark on normal Qwen3): drive the SAME generic loop over the
        // normal KV backend. Snapshot the shared cache handle first (it clones the Arc), so the
        // immutable model borrow ends before the `&mut self` driver call.
        let normal_cache = self
            .model
            .cache()
            .normal_arc()
            .map(|arc| (arc, self.model.max_seq_len()));
        if let Some((cache_arc, max_seq_len)) = normal_cache {
            let cache = crate::speculative::cache::NormalSpeculativeCacheAccess::new(
                cache_arc,
                max_seq_len,
            );
            return crate::speculative::driver::try_sample_speculative_causal_gen(
                self,
                seqs,
                logits,
                prefix_cacher,
                disable_eos_stop,
                rng,
                &cache,
            )
            .await;
        }

        crate::speculative::driver::clear_staged_speculative_tokens(seqs);
        Ok(false)
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Result<(), hanzo_ml::Error> {
        sample_and_add_toks(self, seqs, logits, prefix_cacher, disable_eos_stop, rng).await
    }
    fn category(&self) -> ModelCategory {
        ModelCategory::Text
    }
}

impl AnyMoePipelineMixin for NormalPipeline {
    fn amoe_finish_training(&mut self, gate_model_id: Option<String>) -> hanzo_ml::Result<()> {
        self.model.finish_training(gate_model_id)
    }
    fn amoe_layer_vars(&self) -> Vec<Vec<Var>> {
        self.model.get_vars()
    }
    fn amoe_base_model_trainable_params(&self) -> usize {
        self.model.trainable_params()
    }
    fn amoe_take_cached_gating_outputs(&mut self) -> Vec<Tensor> {
        self.model.take_cached_gating_outputs()
    }
    fn amoe_create_layers(
        &mut self,
        model_ids: Vec<String>,
        token: &TokenSource,
        revision: Option<String>,
        match_regex: &str,
        config: crate::amoe::AnyMoeConfig,
        dtype: hanzo_ml::DType,
        dev: &Device,
        (prefix, mlp): (String, String),
        layers: Vec<usize>,
        expert_type: AnyMoeExpertType,
        silent: bool,
        gate_model_id: Option<String>,
    ) -> hanzo_ml::Result<()> {
        let mut vbs = Vec::new();
        // Precompile regex here
        let regex = Regex::new(match_regex).map_err(hanzo_ml::Error::msg)?;
        for model_id in model_ids {
            let model_id_str = &model_id;
            let model_id = Path::new(&model_id);

            let api = {
                let cache = GLOBAL_HF_CACHE.get().cloned().unwrap_or_default();
                let mut api = ApiBuilder::from_cache(cache)
                    .with_progress(!silent)
                    .with_token(get_token(token).map_err(hanzo_ml::Error::msg)?);
                if let Some(cache_dir) = crate::hf_hub_cache_dir() {
                    api = api.with_cache_dir(cache_dir);
                }
                api.build().map_err(hanzo_ml::Error::msg)?
            };
            let revision = revision.clone().unwrap_or("main".to_string());
            let api = api.repo(Repo::with_revision(
                model_id_str.clone(),
                RepoType::Model,
                revision.clone(),
            ));

            let mut filenames = vec![];
            for rfilename in api_dir_list!(api, model_id, true, &revision)
                .filter(|x| x.ends_with(".safetensors"))
            {
                filenames.push(api_get_file!(api, &rfilename, model_id, &revision));
            }

            let regex = regex.clone();
            let match_regex_clone = match_regex.to_string();
            let layers_clone = layers.clone();
            let vb = from_mmaped_safetensors(
                filenames,
                vec![],
                Some(dtype),
                dev,
                vec![None],
                silent,
                None,
                move |key| {
                    if regex.is_match(&key) {
                        // Idx of the last char of the layer id, +1
                        // Assumes N.MLP
                        let last_layer_idx = key.find(&match_regex_clone).unwrap() - 1;
                        let first_layer_idx = key[..last_layer_idx].rfind('.').unwrap();
                        let layer_n = key[first_layer_idx + 1..last_layer_idx]
                            .parse::<usize>()
                            .unwrap();
                        layers_clone.contains(&layer_n) || layers_clone.is_empty()
                    } else {
                        false
                    }
                },
                Arc::new(|_| DeviceForLoadTensor::Base),
            )?;
            vbs.push(vb);
        }

        let gate_vb = if let Some(gate_model_id) = gate_model_id {
            let model_id_str = &gate_model_id;
            let model_id = Path::new(&gate_model_id);

            let api = {
                let cache = GLOBAL_HF_CACHE.get().cloned().unwrap_or_default();
                let mut api = ApiBuilder::from_cache(cache)
                    .with_progress(!silent)
                    .with_token(get_token(token).map_err(hanzo_ml::Error::msg)?);
                if let Some(cache_dir) = crate::hf_hub_cache_dir() {
                    api = api.with_cache_dir(cache_dir);
                }
                api.build().map_err(hanzo_ml::Error::msg)?
            };
            let revision = revision.clone().unwrap_or("main".to_string());
            let api = api.repo(Repo::with_revision(
                model_id_str.clone(),
                RepoType::Model,
                revision.clone(),
            ));

            let mut gate_filenames = vec![];
            for rfilename in api_dir_list!(api, model_id, true, &revision)
                .filter(|x| x.ends_with(".safetensors"))
            {
                gate_filenames.push(api_get_file!(api, &rfilename, model_id, &revision));
            }
            assert_eq!(
                gate_filenames.len(),
                1,
                "Gate model ID must contain only one .safetensors file"
            );

            let vb = from_mmaped_safetensors(
                gate_filenames.clone(),
                vec![],
                Some(dtype),
                dev,
                vec![None],
                silent,
                None,
                |_| true,
                Arc::new(|_| DeviceForLoadTensor::Base),
            )?;
            info!(
                "Loaded gating layers from `{}`",
                gate_filenames[0].display()
            );
            Some(vb)
        } else {
            None
        };

        self.model.create_anymoe_layers(
            vbs.clone(),
            config.clone(),
            (prefix.clone(), mlp.clone()),
            layers.clone(),
            expert_type.clone(),
            gate_vb.clone(),
        )?;

        Ok(())
    }
    fn amoe_supported(&self) -> bool {
        self.model.amoe_supported()
    }
}
