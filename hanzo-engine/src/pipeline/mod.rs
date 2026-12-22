mod amoe;
mod animation;
mod asr;
mod auto;
pub mod chat_template;
#[cfg(feature = "cuda")]
pub(crate) mod cuda_graph;
mod diffusion;
mod diffusion_lm;
mod embedding;
#[cfg(test)]
pub(crate) use embedding::ensure_uqff_exportable;
mod ggml;
mod gguf;
pub(crate) mod hf;
mod inputs_processor;
mod isq;
mod jepa_encoder;
pub(crate) mod llg;
mod loaders;
mod macros;
pub mod measured;
#[cfg(feature = "metal")]
pub(crate) mod metal_graph;
mod multimodal;
mod normal;
mod paths;
mod processing;
mod response;
#[cfg(feature = "rocm")]
pub(crate) mod rocm_graph;
pub(crate) mod sampling;
mod speech;

pub use super::diffusion_models::DiffusionGenerationParams;
use crate::amoe::{AnyMoeConfig, AnyMoeExpertType, AnyMoeTrainingInputs, AnyMoeTrainingResult};
use crate::device_map::DeviceMapper;
use crate::layers_masker::PastKvLenCache;
use crate::paged_attention::{CacheConfig, CacheEngine, ModelConfigLike};
use crate::prefix_cacher::PrefixCacheManagerV2;
use crate::PagedAttentionConfig;
pub use amoe::{AnyMoeLoader, AnyMoePipeline};
pub use animation::{AnimationLoader, AnimationModelPaths, AnimationPipeline};
pub use asr::AsrLoader;
pub use auto::{AutoLoader, AutoLoaderBuilder};
use chat_template::ChatTemplate;
pub use diffusion::{DiffusionLoader, DiffusionLoaderBuilder};
pub use diffusion_lm::DiffusionLmLoader;
pub(crate) use embedding::{resolve_embedding_auto_dtype, EmbeddingLoadContext};
pub use embedding::{EmbeddingLoader, EmbeddingLoaderBuilder, EmbeddingSpecificConfig};
pub use ggml::{GGMLLoader, GGMLLoaderBuilder, GGMLSpecificConfig};
pub use gguf::{GGUFLoader, GGUFLoaderBuilder, GGUFSpecificConfig};
use image::DynamicImage;
pub use inputs_processor::InputProcessorOutput;
pub use isq::{
    expand_isq_value, parse_isq_value, parse_uqff_shard, resolve_uqff_shorthand, IsqModel,
    IsqOrganization, UQFF_MULTI_FILE_DELIMITER,
};
pub(crate) use isq::{IsqModelLoader, UqffFullSer};
pub use jepa_encoder::JepaEncoderLoader;
use llguidance::toktrie::TokEnv;
pub(crate) use loaders::QuantizationConfigShim;
pub use loaders::{
    animation_loader, AdapterKind, AnimationComponents, AnimationLoaderType, AnimationModelLoader,
    AutoDeviceMapParams, AutoEmbeddingLoader, AutoMultimodalLoader, AutoNormalLoader, BertLoader,
    DeepSeekV2Loader, DeepSeekV3Loader, DeepSeekV4Loader, DeviceMappedModelLoader,
    DiffusionLoaderType, DiffusionModel, DiffusionModelLoader, DitComponents, EchoMimicV3Loader,
    EmbeddingGemma2Loader, EmbeddingGemmaLoader, EmbeddingLoaderType, EmbeddingModel,
    EmbeddingModelLoader, EmbeddingModelPaths, EmbeddingModule, EmbeddingModulePaths,
    EmbeddingModuleType, FalconLoader, FluxLoader, GLM4Loader, GLM4MoeLiteLoader, GLM4MoeLoader,
    GPT2Loader, Gemma2Loader, Gemma3Loader, Gemma3nLoader, Gemma4Loader, GemmaLoader,
    Glm5MoeLoader, GptOssLoader, GraniteMoeHybridLoader, HunYuanDenseV1Loader, HunYuanMoEV1Loader,
    Idefics2Loader, Idefics3Loader, LLaVALoader, LLaVANextLoader, LlamaLoader, Loader,
    LocalModelPaths, MambaLoader, MiniCpmOLoader, MiniMaxM2Loader, Mistral3Loader, MistralLoader,
    MixtralLoader, ModelKind, ModelPaths, MultimodalLoaderType, MultimodalModel,
    MultimodalModelLoader, MuseTalkAnimationLoader, MuseTalkComponents, NomicBertLoader,
    NormalLoaderType, NormalLoadingMetadata, NormalModel, NormalModelLoader, OlmoLoader,
    Phi2Loader, Phi3Loader, Phi3VLoader, Phi3_5MoELoader, Phi4MMLoader, PrettyName,
    QuantizationKind, Qwen2Loader, Qwen2VLLoader, Qwen2_5VLLoader, Qwen3EmbeddingLoader,
    Qwen3Loader, Qwen3MoELoader, Qwen3NextLoader, Qwen3OmniLoader, Qwen3VLLoader, Qwen3VLMoELoader,
    Qwen3_5Loader, Qwen3_5MoeLoader, QwenImageLoader, SmolLm3Loader, Starcoder2Loader, TokenSource,
    VLlama4Loader, VLlamaLoader, VoxtralLoader, XLMRobertaLoader, Zen6Loader,
};
#[allow(clippy::too_many_arguments)]
pub(crate) fn get_device_layers_for_loader(
    loader: &dyn loaders::DeviceMappedModelLoader,
    config: &str,
    num_layers: usize,
    layer_sizes_in_bytes: Vec<usize>,
    non_mapped_size_in_bytes: usize,
    total_model_size_in_bytes: usize,
    devices: &[Device],
    dtype: DType,
    params: &loaders::AutoDeviceMapParams,
    paged_attn_config: Option<&PagedAttentionConfig>,
) -> Result<crate::device_map::DeviceMapMetadata> {
    loaders::auto_device_map::get_device_layers(
        loader,
        config,
        num_layers,
        layer_sizes_in_bytes,
        non_mapped_size_in_bytes,
        total_model_size_in_bytes,
        devices,
        dtype,
        params,
        paged_attn_config,
    )
}
use hanzo_quant::IsqType;
pub use measured::Measured;
pub use multimodal::{MultimodalLoader, MultimodalLoaderBuilder, MultimodalSpecificConfig};
pub use normal::{NormalLoader, NormalLoaderBuilder, NormalSpecificConfig};
pub(crate) use paths::{get_chat_template, get_model_paths, get_xlora_paths};
pub use paths::{AdapterPaths, LoraAdapterPaths};
pub(crate) use processing::{
    apply_chat_template, BasicProcessor, MessagesAction, Processor, ProcessorCreator,
};
use rand_isaac::Isaac64Rng;
pub use speech::{SpeechLoader, SpeechPipeline};
use std::any::Any;
use std::collections::HashMap;
use std::fmt::Debug;
use std::sync::atomic::AtomicUsize;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokenizers::Tokenizer;

use anyhow::Result;
use hanzo_ml::{DType, Device, DeviceLocation, IndexOp, Tensor, Var};

use crate::sequence::Sequence;

pub use self::inputs_processor::{
    text_models_inputs_processor, InputsProcessor, InputsProcessorType,
};
use self::text_models_inputs_processor::{
    FlashParams, PagedAttentionInputMetadata, PagedAttentionMeta,
};

/// Compute the next paged prefill chunk end position for `start..total`.
///
/// For hybrid (recurrent + attention) models, forces block-aligned stops at:
/// 1. `snapshot_target` (when set to a valid block-aligned shared prefix boundary `< total`,
///    e.g. a KV prefix hit like `1248` that missed the recurrent snapshot cache), and
/// 2. `aligned = ((total - 1) / block_size) * block_size` (the longest reusable block boundary
///    before the final token),
/// so every hybrid prefill captures recurrent snapshots at both hot shared-prefix boundaries
/// and the prompt's own aligned boundary — on all backends, not only CUDA/ROCm.
pub(crate) fn next_hybrid_prefill_chunk_end(
    start: usize,
    total: usize,
    max_chunk_size: usize,
    block_size: usize,
    has_hybrid: bool,
    snapshot_target: Option<usize>,
) -> usize {
    let raw_end = start.saturating_add(max_chunk_size).min(total);
    if !has_hybrid || block_size == 0 || total <= block_size {
        return raw_end;
    }
    if let Some(target) = snapshot_target {
        if target > 0 && target % block_size == 0 && start < target && target < raw_end {
            return target;
        }
    }
    let aligned = (total.saturating_sub(1) / block_size) * block_size;
    if start < aligned && aligned < raw_end {
        return aligned;
    }
    raw_end
}

/// Tokens `start..end` of input sequence `seq`, one row of a prefill forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefillChunk {
    pub seq: usize,
    pub start: usize,
    pub end: usize,
}

/// One sequence's prompt as the prefill sees it: cached prefix, total tokens, snapshot target.
pub(crate) type PrefillSpan = (usize, usize, Option<usize>);

/// The next single prefill round for `spans`: at most one chunk per unfinished sequence
/// (`max_chunk` None: the rest of it).
///
/// When `max_chunk` is a finite token budget (`< usize::MAX`), every returned forward is ALSO
/// capped so its total padded tokens (`forward.len() * max_chunk_len_in_forward`) never exceed
/// `max_chunk` (always admitting at least one sequence per forward). This prevents concurrent
/// long prefills (e.g. 4x65k + 16 short prompts) from blowing up peak activation memory or
/// exceeding CUDA's 32-bit element limit (`i32::MAX`) in intermediate FFN/MoE/attention tensors.
///
/// A hybrid model's recurrent layers read no padding and take a forward as all-new or
/// all-continuing, so there a round becomes one or more uniform forwards per
/// `(starts at token 0, chunk length)`.
pub(crate) fn next_prefill_round(
    spans: &[PrefillSpan],
    max_chunk: Option<usize>,
    block_size: usize,
    has_hybrid: bool,
) -> Vec<Vec<PrefillChunk>> {
    let round: Vec<PrefillChunk> = spans
        .iter()
        .enumerate()
        .filter(|&(_, &(start, total, _))| start < total)
        .map(|(seq, &(start, total, target))| {
            let end = max_chunk.map_or(total, |chunk| {
                next_hybrid_prefill_chunk_end(start, total, chunk, block_size, has_hybrid, target)
            });
            PrefillChunk { seq, start, end }
        })
        .collect();
    if round.is_empty() {
        return Vec::new();
    }
    let token_budget = max_chunk.filter(|&budget| budget < usize::MAX);
    if !has_hybrid {
        let Some(budget) = token_budget else {
            return vec![round];
        };
        let mut groups: Vec<(usize, Vec<PrefillChunk>)> = Vec::new();
        for chunk in round {
            let chunk_len = chunk.end - chunk.start;
            if let Some((group_max, group)) = groups.iter_mut().find(|(g_max, g)| {
                let new_max = (*g_max).max(chunk_len);
                (g.len() + 1).saturating_mul(new_max) <= budget
            }) {
                *group_max = (*group_max).max(chunk_len);
                group.push(chunk);
            } else {
                groups.push((chunk_len, vec![chunk]));
            }
        }
        return groups.into_iter().map(|(_, g)| g).collect();
    }
    let key = |c: &PrefillChunk| (c.start == 0, c.end - c.start);
    let mut groups: Vec<Vec<PrefillChunk>> = Vec::new();
    for chunk in round {
        let chunk_len = chunk.end - chunk.start;
        match groups.iter_mut().find(|g| {
            key(&g[0]) == key(&chunk)
                && token_budget
                    .is_none_or(|budget| (g.len() + 1).saturating_mul(chunk_len) <= budget)
        }) {
            Some(group) => group.push(chunk),
            None => groups.push(vec![chunk]),
        }
    }
    groups
}

/// The forwards that prefill `spans`, in run order. Each round advances every unfinished
/// sequence by one chunk (`max_chunk` None: the rest of it). A hybrid model's recurrent layers
/// read no padding and take a forward as all-new or all-continuing, so there a round becomes one
/// forward per (starts at token 0, chunk length).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn prefill_forwards(
    spans: &[PrefillSpan],
    max_chunk: Option<usize>,
    block_size: usize,
    has_hybrid: bool,
) -> Vec<Vec<PrefillChunk>> {
    let mut current: Vec<PrefillSpan> = spans.to_vec();
    let mut forwards = Vec::new();
    loop {
        let round = next_prefill_round(&current, max_chunk, block_size, has_hybrid);
        if round.is_empty() {
            return forwards;
        }
        for forward in &round {
            for chunk in forward {
                current[chunk.seq].0 = chunk.end;
            }
        }
        forwards.extend(round);
    }
}

/// Build the strict isolation scope for paged recurrent-prefix snapshots from model metadata
/// and request tenant salt.
pub(crate) fn recurrent_prefix_scope_from_parts(
    model_name: &str,
    meta: &GeneralMetadata,
    cache_salt: Option<&str>,
) -> crate::prefix_cacher::RecurrentPrefixScope {
    fn mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    mix(&mut h, &(model_name.len() as u64).to_le_bytes());
    mix(&mut h, model_name.as_bytes());
    mix(&mut h, &(meta.num_hidden_layers as u64).to_le_bytes());
    mix(&mut h, &(meta.max_seq_len as u64).to_le_bytes());
    mix(&mut h, format!("{:?}", meta.activation_dtype).as_bytes());
    mix(
        &mut h,
        &(meta.sliding_window.unwrap_or(usize::MAX) as u64).to_le_bytes(),
    );
    if let Some(cfg) = meta.model_metadata.as_ref() {
        for v in [
            cfg.hidden_size(),
            cfg.num_attn_heads(),
            cfg.num_kv_heads(),
            cfg.k_head_dim(),
            cfg.v_head_dim(),
        ] {
            mix(&mut h, &(v as u64).to_le_bytes());
        }
    }

    let weight_quant = match &meta.kind {
        ModelKind::GgufQuantized { quant } | ModelKind::GgufAdapter { quant, .. } => {
            Some(format!("{quant}"))
        }
        _ => None,
    };
    let kv_quant = meta
        .cache_config
        .as_ref()
        .map(|cfg| format!("{:?}", cfg.cache_type));
    let quantization = match (weight_quant, kv_quant) {
        (Some(w), Some(k)) => Some(format!("w:{w}|kv:{k}")),
        (Some(w), None) => Some(format!("w:{w}")),
        (None, Some(k)) => Some(format!("kv:{k}")),
        (None, None) => None,
    };

    let adapter = match &meta.kind {
        ModelKind::Adapter { adapter } | ModelKind::GgufAdapter { adapter, .. } => {
            Some(format!("{adapter}"))
        }
        _ if meta.is_xlora => Some("XLora".to_string()),
        _ => None,
    };

    crate::prefix_cacher::RecurrentPrefixScope {
        model_fingerprint: h,
        quantization,
        adapter,
        cache_salt: cache_salt.map(str::to_owned),
    }
}

/// Build the strict isolation scope for paged recurrent-prefix snapshots on a live pipeline.
pub(crate) fn recurrent_prefix_scope(
    pipeline: &(impl Pipeline + ?Sized),
    seq: &Sequence,
) -> crate::prefix_cacher::RecurrentPrefixScope {
    let meta = pipeline.get_metadata();
    recurrent_prefix_scope_from_parts(&pipeline.name(), &meta, seq.cache_salt())
}

/// Default maximum prompt tokens processed per yielded paged-attention prefill step.
pub const DEFAULT_PAGED_PREFILL_CHUNK_SIZE: usize = 4096;

/// Process-wide override set via CLI `--prefill-chunk-size` (`0` means unset).
static PAGED_PREFILL_CHUNK_SIZE_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Configure the paged-attention prefill chunk size (`None` clears the explicit override
/// so env vars / default apply; `Some(n)` clamps to `>= 1`).
pub fn set_paged_prefill_chunk_size(size: Option<usize>) {
    PAGED_PREFILL_CHUNK_SIZE_OVERRIDE.store(
        size.map_or(0, |n| n.max(1)),
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Resolve the active paged-attention prefill chunk size in precedence order:
/// 1. Explicit override set via [`set_paged_prefill_chunk_size`] (`--prefill-chunk-size`)
/// 2. `ENGINE_PREFILL_CHUNK_SIZE`
/// 3. `HANZO_PREFILL_CHUNK_SIZE`
/// 4. [`DEFAULT_PAGED_PREFILL_CHUNK_SIZE`] (`4096`)
pub fn resolve_paged_prefill_chunk_size() -> usize {
    let explicit = PAGED_PREFILL_CHUNK_SIZE_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if explicit > 0 {
        return explicit;
    }
    for key in ["ENGINE_PREFILL_CHUNK_SIZE", "HANZO_PREFILL_CHUNK_SIZE"] {
        if let Ok(raw) = std::env::var(key) {
            if let Ok(parsed) = raw.trim().parse::<usize>() {
                if parsed > 0 {
                    return parsed;
                }
            }
        }
    }
    DEFAULT_PAGED_PREFILL_CHUNK_SIZE
}
pub use crate::kv_cache::{
    Cache, CacheManager, EitherCache, HybridLayerCache, KvCache, LayerCaches, NormalCache,
    NormalCacheType,
};

pub(crate) type DeviceTensorMap = HashMap<DeviceLocation, Tensor>;

pub(crate) fn metadata_rope_positions<'a>(
    metadata: &'a PagedAttentionInputMetadata,
    device: &Device,
) -> Option<&'a Tensor> {
    metadata
        .rope_positions
        .as_ref()
        .and_then(|positions| positions.get(&device.location()))
}

#[allow(dead_code)]
pub(crate) enum ForwardCache<'a> {
    Normal(&'a mut [KvCache]),
    Paged {
        kv_cache: &'a [(Tensor, Tensor)],
        metadata: &'a PagedAttentionInputMetadata,
    },
    None,
}

#[allow(dead_code)]
impl<'a> ForwardCache<'a> {
    pub(crate) fn from_paged(
        metadata: Option<(&'a [(Tensor, Tensor)], &'a PagedAttentionInputMetadata)>,
    ) -> Self {
        match metadata {
            Some((kv_cache, metadata)) => Self::Paged { kv_cache, metadata },
            None => Self::None,
        }
    }

    pub(crate) fn paged_metadata(
        &self,
    ) -> Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)> {
        match self {
            Self::Paged { kv_cache, metadata } => Some((kv_cache.to_vec(), metadata)),
            Self::Normal(_) | Self::None => None,
        }
    }

    pub(crate) fn paged_layer(
        &self,
        layer_idx: usize,
    ) -> Option<((Tensor, Tensor), &PagedAttentionInputMetadata)> {
        match self {
            Self::Paged { kv_cache, metadata } => Some((kv_cache[layer_idx].clone(), metadata)),
            Self::Normal(_) | Self::None => None,
        }
    }

    pub(crate) fn rope_positions(&self, device: &Device) -> Option<&Tensor> {
        match self {
            Self::Paged { metadata, .. } => metadata_rope_positions(metadata, device),
            Self::Normal(_) | Self::None => None,
        }
    }

    pub(crate) fn is_first_prompt_chunk(&self) -> bool {
        match self {
            Self::Paged { metadata, .. } => metadata.is_first_prompt_chunk,
            Self::Normal(_) | Self::None => true,
        }
    }

    pub(crate) fn normal_mut(&mut self) -> Option<&mut [KvCache]> {
        match self {
            Self::Normal(cache) => Some(cache),
            Self::Paged { .. } | Self::None => None,
        }
    }
}

#[allow(dead_code)]
pub(crate) enum ForwardPositions<'a> {
    Text { seqlen_offsets: &'a [usize] },
    Mrope { position_ids: &'a Tensor },
    None,
}

pub(crate) enum ForwardMaskCache<'a> {
    Normal(&'a [KvCache]),
    Paged(&'a [usize]),
}

impl PastKvLenCache for ForwardMaskCache<'_> {
    fn get_past_kv_len(&self) -> hanzo_ml::Result<usize> {
        match self {
            Self::Normal(cache) => Ok(cache
                .iter()
                .map(KvCache::current_seq_len)
                .max()
                .unwrap_or(0)),
            Self::Paged(offsets) => offsets.get_past_kv_len(),
        }
    }
}

pub(crate) struct ModelForwardContext<'a> {
    cache: ForwardCache<'a>,
    positions: ForwardPositions<'a>,
    rope_positions: DeviceTensorMap,
    context_lens: &'a [(usize, usize)],
    position_ids: &'a [usize],
    flash_params: &'a FlashParams,
    /// The tokens before each sequence's chunk that an n-gram embedding hashes with its first
    /// tokens (`ModelInputs::prior`); empty for models that need none.
    prior: &'a [Vec<u32>],
    /// Per-sequence request-pinned Zen7 programmable memory overlay snapshots.
    memory_snapshots: &'a [Option<Arc<crate::memory::OverlaySnapshot>>],
    /// Per-sequence authorized tenant namespace scopes for programmable memory banks.
    memory_scopes: &'a [crate::memory::RequestMemoryScope],
    /// Per-sequence pass counts of a looped model; empty means the model's default.
    passes: &'a [usize],
    /// Per-sequence active SwitchLinear MoE LoRA adapter SKUs; empty means base / default.
    adapter_skus: &'a [Option<String>],
    /// Per-sequence request-scoped latent edit plans (`hanzoai/engine#311`).
    latent_edits: &'a [Option<Arc<crate::latent_edit::LatentEditPlan>>],
    /// Per-sequence latent edit receipt recorders.
    latent_edit_recorders: &'a [Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>],
}

#[allow(dead_code)]
impl<'a> ModelForwardContext<'a> {
    pub(crate) fn new(
        seqlen_offsets: &'a [usize],
        context_lens: &'a [(usize, usize)],
        position_ids: &'a [usize],
        metadata: Option<(&'a [(Tensor, Tensor)], &'a PagedAttentionInputMetadata)>,
        flash_params: &'a FlashParams,
    ) -> Self {
        Self {
            cache: ForwardCache::from_paged(metadata),
            positions: ForwardPositions::Text { seqlen_offsets },
            rope_positions: HashMap::new(),
            context_lens,
            position_ids,
            flash_params,
            prior: &[],
            memory_snapshots: &[],
            memory_scopes: &[],
            passes: &[],
            adapter_skus: &[],
            latent_edits: &[],
            latent_edit_recorders: &[],
        }
    }

    pub(crate) fn with_cache(
        cache: ForwardCache<'a>,
        seqlen_offsets: &'a [usize],
        context_lens: &'a [(usize, usize)],
        position_ids: &'a [usize],
        flash_params: &'a FlashParams,
    ) -> Self {
        Self {
            cache,
            positions: ForwardPositions::Text { seqlen_offsets },
            rope_positions: HashMap::new(),
            context_lens,
            position_ids,
            flash_params,
            prior: &[],
            memory_snapshots: &[],
            memory_scopes: &[],
            passes: &[],
            adapter_skus: &[],
            latent_edits: &[],
            latent_edit_recorders: &[],
        }
    }

    /// The same context carrying each sequence's n-gram prior.
    pub(crate) fn with_prior(self, prior: &'a [Vec<u32>]) -> Self {
        Self { prior, ..self }
    }

    /// The same context pinned to per-sequence immutable memory overlay snapshots and tenant scopes.
    pub(crate) fn with_memory(
        self,
        memory_snapshots: &'a [Option<Arc<crate::memory::OverlaySnapshot>>],
        memory_scopes: &'a [crate::memory::RequestMemoryScope],
    ) -> Self {
        Self {
            memory_snapshots,
            memory_scopes,
            ..self
        }
    }

    /// The same context carrying each sequence's pass count.
    pub(crate) fn with_passes(self, passes: &'a [usize]) -> Self {
        Self { passes, ..self }
    }

    /// The same context carrying each sequence's active SwitchLinear MoE LoRA adapter SKU.
    pub(crate) fn with_adapter_skus(self, adapter_skus: &'a [Option<String>]) -> Self {
        Self {
            adapter_skus,
            ..self
        }
    }

    /// The same context carrying per-sequence request-scoped latent edit plans and recorders.
    pub(crate) fn with_latent_edits(
        self,
        latent_edits: &'a [Option<Arc<crate::latent_edit::LatentEditPlan>>],
        latent_edit_recorders: &'a [Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>],
    ) -> Self {
        Self {
            latent_edits,
            latent_edit_recorders,
            ..self
        }
    }

    pub(crate) fn passes(&self) -> &[usize] {
        self.passes
    }

    pub(crate) fn adapter_skus(&self) -> &[Option<String>] {
        self.adapter_skus
    }

    pub(crate) fn latent_edits(&self) -> &[Option<Arc<crate::latent_edit::LatentEditPlan>>] {
        self.latent_edits
    }

    pub(crate) fn latent_edit_recorders(
        &self,
    ) -> &[Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>] {
        self.latent_edit_recorders
    }

    pub(crate) fn prior(&self) -> &[Vec<u32>] {
        self.prior
    }

    pub(crate) fn memory_snapshots(&self) -> &[Option<Arc<crate::memory::OverlaySnapshot>>] {
        self.memory_snapshots
    }

    pub(crate) fn memory_scopes(&self) -> &[crate::memory::RequestMemoryScope] {
        self.memory_scopes
    }

    pub(crate) fn cache(&self) -> &ForwardCache<'a> {
        &self.cache
    }

    pub(crate) fn cache_mut(&mut self) -> &mut ForwardCache<'a> {
        &mut self.cache
    }

    pub(crate) fn is_paged(&self) -> bool {
        matches!(self.cache, ForwardCache::Paged { .. })
    }

    pub(crate) fn seqlen_offsets(&self) -> &[usize] {
        match self.positions {
            ForwardPositions::Text { seqlen_offsets } => seqlen_offsets,
            ForwardPositions::Mrope { .. } | ForwardPositions::None => &[],
        }
    }

    pub(crate) fn context_lens(&self) -> &[(usize, usize)] {
        self.context_lens
    }

    pub(crate) fn context_lens_vec(&self) -> Vec<(usize, usize)> {
        self.context_lens.to_vec()
    }

    pub(crate) fn position_ids(&self) -> &[usize] {
        self.position_ids
    }

    pub(crate) fn position_ids_vec(&self) -> Vec<usize> {
        self.position_ids.to_vec()
    }

    pub(crate) fn flash_params(&self) -> &FlashParams {
        self.flash_params
    }

    pub(crate) fn paged_metadata(
        &self,
    ) -> Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)> {
        self.cache.paged_metadata()
    }

    pub(crate) fn paged_input_metadata(&self) -> Option<&PagedAttentionInputMetadata> {
        match &self.cache {
            ForwardCache::Paged { metadata, .. } => Some(*metadata),
            ForwardCache::Normal(_) | ForwardCache::None => None,
        }
    }

    pub(crate) fn paged_layer(
        &self,
        layer_idx: usize,
    ) -> Option<((Tensor, Tensor), &PagedAttentionInputMetadata)> {
        self.cache.paged_layer(layer_idx)
    }

    pub(crate) fn rope_positions(&mut self, device: &Device) -> hanzo_ml::Result<Option<&Tensor>> {
        if self.cache.rope_positions(device).is_some() {
            return Ok(self.cache.rope_positions(device));
        }
        let ForwardPositions::Text { seqlen_offsets } = self.positions else {
            return Ok(None);
        };
        let location = device.location();
        if let std::collections::hash_map::Entry::Vacant(entry) =
            self.rope_positions.entry(location)
        {
            let positions = seqlen_offsets
                .iter()
                .copied()
                .map(u32::try_from)
                .collect::<Result<Vec<_>, _>>()
                .map_err(hanzo_ml::Error::wrap)?;
            entry.insert(Tensor::from_vec(positions, seqlen_offsets.len(), device)?);
        }
        Ok(self.rope_positions.get(&location))
    }

    pub(crate) fn rope_positions_from_offsets(
        &self,
        seqlen_offsets: &[usize],
        device: &Device,
    ) -> hanzo_ml::Result<Tensor> {
        let positions = seqlen_offsets
            .iter()
            .copied()
            .map(u32::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(hanzo_ml::Error::wrap)?;
        Tensor::from_vec(positions, seqlen_offsets.len(), device)
    }

    pub(crate) fn is_first_prompt_chunk(&self) -> bool {
        self.cache.is_first_prompt_chunk()
    }

    pub(crate) fn mask_cache<'b>(&'b self, normal_cache: &'b [KvCache]) -> ForwardMaskCache<'b> {
        match self.cache {
            ForwardCache::Paged { .. } => ForwardMaskCache::Paged(self.seqlen_offsets()),
            ForwardCache::Normal(_) | ForwardCache::None => ForwardMaskCache::Normal(normal_cache),
        }
    }

    pub(crate) fn logits(&self, logits: &Tensor) -> hanzo_ml::Result<Tensor> {
        LogitsSelection::from_context_lens(logits, self.context_lens, &[logits.device().clone()])?
            .select(logits)
    }
}

#[derive(Clone, Debug)]
pub(crate) enum LogitsSelection {
    Decode {
        start: usize,
        len: usize,
    },
    Indices {
        indices: DeviceTensorMap,
        batch: usize,
        len: usize,
    },
    All,
}

impl LogitsSelection {
    pub(crate) fn from_context_lens(
        source: &Tensor,
        context_lens: &[(usize, usize)],
        devices: &[Device],
    ) -> hanzo_ml::Result<Self> {
        let dims = source.dims();
        if dims.len() < 2 {
            hanzo_ml::bail!("logits selection source must have rank >= 2");
        }
        let batch = dims[0];
        let seq_len = dims[1];
        if context_lens.len() != batch {
            hanzo_ml::bail!(
                "logits selection batch mismatch: {} spans for batch {batch}",
                context_lens.len()
            );
        }
        let Some((first_start, first_len)) = context_lens.first().copied() else {
            hanzo_ml::bail!("logits selection requires at least one span");
        };
        for (start, len) in context_lens.iter().copied() {
            let end = start
                .checked_add(len)
                .ok_or_else(|| hanzo_ml::Error::msg("logits selection span overflow"))?;
            if end > seq_len {
                hanzo_ml::bail!(
                    "logits selection span ({start}, {len}) exceeds sequence length {seq_len}"
                );
            }
        }
        if context_lens.iter().all(|span| *span == (0, seq_len)) {
            return Ok(Self::All);
        }
        if context_lens
            .iter()
            .all(|span| *span == (first_start, first_len))
        {
            return Ok(Self::Decode {
                start: first_start,
                len: first_len,
            });
        }

        if context_lens.iter().any(|(_, len)| *len != first_len) {
            hanzo_ml::bail!("ragged logits selection spans are not supported");
        }

        let mut flat_indices = Vec::with_capacity(batch * first_len);
        for (batch_idx, (start, len)) in context_lens.iter().copied().enumerate() {
            let end = start + len;
            for pos in start..end {
                let idx = batch_idx
                    .checked_mul(seq_len)
                    .and_then(|idx| idx.checked_add(pos))
                    .ok_or_else(|| hanzo_ml::Error::msg("logits selection index overflow"))?;
                flat_indices.push(u32::try_from(idx).map_err(hanzo_ml::Error::wrap)?);
            }
        }

        let cpu_indices = Tensor::from_vec(flat_indices, (batch * first_len,), &Device::Cpu)?;
        let mut indices = HashMap::new();
        for device in devices {
            indices.insert(device.location(), cpu_indices.to_device(device)?);
        }
        Ok(Self::Indices {
            indices,
            batch,
            len: first_len,
        })
    }

    pub(crate) fn select(&self, logits: &Tensor) -> hanzo_ml::Result<Tensor> {
        match self {
            Self::All => Ok(logits.clone()),
            Self::Decode { start, len } => {
                let seq_len = logits.dim(1)?;
                if *start == 0 && *len == seq_len {
                    Ok(logits.clone())
                } else {
                    logits.narrow(1, *start, *len)
                }
            }
            Self::Indices {
                indices,
                batch,
                len,
            } => {
                let (logits_batch, seq_len, hidden) = logits.dims3()?;
                if logits_batch != *batch {
                    hanzo_ml::bail!(
                        "logits selection batch mismatch: logits batch {logits_batch}, selection batch {batch}"
                    );
                }
                let indices = indices
                    .get(&logits.device().location())
                    .ok_or_else(|| hanzo_ml::Error::msg("missing logits selection indices"))?;
                let flat = logits.reshape((logits_batch * seq_len, hidden))?;
                flat.index_select(indices, 0)?
                    .reshape((*batch, *len, hidden))
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq)]
pub enum SupportedModality {
    Text,
    Audio,
    Vision,
    Video,
    Embedding,
}

impl Debug for SupportedModality {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text => write!(f, "📝 Text"),
            Self::Audio => write!(f, "🔊 Audio"),
            Self::Vision => write!(f, "🖼️ Vision"),
            Self::Video => write!(f, "🎬 Video"),
            Self::Embedding => write!(f, "🔢 Embedding"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Modalities {
    pub input: Vec<SupportedModality>,
    pub output: Vec<SupportedModality>,
}

pub struct GeneralMetadata {
    pub max_seq_len: usize,
    /// Only None if it doesn't make sense for the model
    pub llg_factory: Option<Arc<llguidance::ParserFactory>>,
    pub no_kv_cache: bool,
    pub no_prefix_cache: bool,
    pub num_hidden_layers: usize,
    pub eos_tok: Vec<u32>,
    pub kind: ModelKind,
    // TODO: Replace is_xlora queries to check via kind instead:
    pub is_xlora: bool,
    pub activation_dtype: DType,
    pub sliding_window: Option<usize>,
    // PagedAttention stuff
    pub cache_config: Option<CacheConfig>,
    pub cache_engine: Option<CacheEngine>,
    pub model_metadata: Option<Arc<dyn ModelConfigLike + Send + Sync>>,
    pub modalities: Modalities,
    /// True when the loaded model carries QSA sparse-attention indexers capable of O(1)
    /// Unlimited QSA Sliding Window streaming on the eager hybrid cache path (Zen 6 / Zen 7).
    pub qsa_sliding_capable: bool,
}

impl GeneralMetadata {
    /// Whether this pipeline is actively streaming through O(1) Unlimited QSA Sliding Window
    /// (requires a QSA-equipped Zen 6 / Zen 7 model running on the eager hybrid cache path
    /// without PagedAttention, plus an active [`crate::kv_cache::QsaSlidingWindowConfig`]).
    pub fn qsa_unlimited_window_active(&self) -> bool {
        self.qsa_sliding_capable
            && self.cache_config.is_none()
            && crate::kv_cache::QsaSlidingWindowConfig::global().is_some()
    }

    /// The longest sequence this pipeline can hold: the model's window, or the paged KV pool when
    /// that is smaller. A prompt past it can never be scheduled, so admission refuses it.
    pub fn context_len(&self) -> usize {
        self.cache_config.as_ref().map_or(self.max_seq_len, |c| {
            // `BlockPool` reserves physical block 0 as the null block, so at most
            // `num_gpu_blocks - 1` blocks are allocatable to sequences.
            let usable_blocks = if c.num_gpu_blocks > 1 {
                c.num_gpu_blocks - 1
            } else {
                c.num_gpu_blocks
            };
            self.max_seq_len.min(c.block_size * usable_blocks)
        })
    }

    pub fn tok_env(&self) -> Option<TokEnv> {
        self.llg_factory.as_ref().map(|f| f.tok_env().clone())
    }
}

#[derive(Clone, Copy)]
pub enum CacheInstruction {
    In,
    Out,
    /// load_preallocated_cache means to load the preallocated cache, if applicable.
    Reset {
        load_preallocated_cache: bool,
        reset_non_granular: bool,
    },
    Nothing,
}

pub trait PreProcessingMixin: MetadataMixin {
    fn get_processor(&self) -> Arc<dyn Processor> {
        Arc::new(BasicProcessor)
    }
    /// Only None if it doesnt make sense for the model
    fn get_chat_template(&self) -> Option<Arc<ChatTemplate>>;
    fn get_input_processor_config(&self) -> Option<Arc<dyn Any>>;
}

pub trait IsqPipelineMixin {
    fn re_isq_model(&mut self, dtype: IsqType) -> Result<()>;
}

pub trait CacheManagerMixin {
    /// Clone the cache FROM the sequences' cache TO the model cache. Only called for completion seqs.
    /// It is not a guarantee that this will be called for each completion step.
    fn clone_in_cache(&self, seqs: &mut [&mut Sequence]);
    /// Clone the cache FROM the model cache TO the sequences. Called for prompt and completion seqs.
    /// It is not a guarantee that this will be called for each step.
    fn clone_out_cache(&self, seqs: &mut [&mut Sequence]);
    /// Set the model cache to all None. Only called for prompt seqs.
    /// It is not a guarantee that this will be called for each prompt step.
    /// This may also reset the non granular state if applicable.
    fn set_none_cache(
        &self,
        seqs: &mut [&mut Sequence],
        reset_non_granular: bool,
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    );
    fn cache(&self) -> &EitherCache;
    /// Whether the model cache is hybrid (recurrent layers beside attention).
    /// A pipeline that holds no cache at all (embeddings) answers false
    /// without being asked for one.
    fn has_hybrid_cache(&self) -> bool {
        self.cache().is_hybrid()
    }
}

pub trait MetadataMixin {
    fn device(&self) -> Device;
    /// Only None if it doesnt make sense for the model
    fn tokenizer(&self) -> Option<Arc<Tokenizer>>;
    fn name(&self) -> String;
    /// The files this model's loader opened, hashed at load. `None` for a pipeline whose loader
    /// does not measure them, which has no identity to report.
    fn measured(&self) -> Option<Arc<Measured>> {
        None
    }
    fn reset_non_granular_state(&self);
    /// Destroy decode graphs at teardown, while the engine thread's cuTile modules are still loaded.
    fn cleanup_cuda_graphs(&self) {}
    fn get_metadata(&self) -> Arc<GeneralMetadata>;
    fn generation_defaults(&self) -> Option<crate::ModelGenerationDefaults> {
        None
    }
    fn device_mapper(&self) -> Option<&dyn DeviceMapper>;
}

/// Implemented by the base model of an AnyMoe.
pub trait AnyMoePipelineMixin {
    /// Get vars for each gating layer
    fn amoe_layer_vars(&self) -> Vec<Vec<Var>> {
        unreachable!()
    }
    fn amoe_finish_training(&mut self, _gate_model_id: Option<String>) -> hanzo_ml::Result<()> {
        unreachable!()
    }
    fn amoe_base_model_trainable_params(&self) -> usize {
        unreachable!()
    }
    fn amoe_supported(&self) -> bool {
        false
    }
    /// Per-layer cached outputs.
    fn amoe_take_cached_gating_outputs(&mut self) -> Vec<Tensor> {
        unreachable!()
    }
    /// Inject the MoE layers
    #[allow(clippy::too_many_arguments)]
    fn amoe_create_layers(
        &mut self,
        _model_ids: Vec<String>,
        _token: &TokenSource,
        _revision: Option<String>,
        _match_regex: &str,
        _config: AnyMoeConfig,
        _dtype: DType,
        _dev: &Device,
        (_prefix, _mlp): (String, String),
        _layers: Vec<usize>,
        _expert_type: AnyMoeExpertType,
        _silent: bool,
        _gate_model_id: Option<String>,
    ) -> hanzo_ml::Result<()> {
        unreachable!()
    }
    /// Pre-train the gating layers
    #[allow(clippy::too_many_arguments)]
    fn amoe_pre_train(
        &self,
        _inputs: AnyMoeTrainingInputs,
        (_prefix, _mlp): (String, String),
        _model_ids: Vec<String>,
        _token: TokenSource,
        _revision: Option<String>,
        _layers: Vec<usize>,
        _silent: bool,
    ) -> Result<Option<AnyMoeTrainingResult>, hanzo_ml::Error> {
        unreachable!()
    }
}

/// Category of the model. This can also be used to extract model-category specific tools,
/// such as the multimodal model prompt prefixer.
#[derive(Clone)]
pub enum ModelCategory {
    Text,
    Multimodal {
        prefixer: Arc<dyn MultimodalPromptPrefixer>,
    },
    Diffusion,
    Audio,
    Speech,
    Animation,
    Embedding,
}

impl std::fmt::Debug for ModelCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelCategory::Text => write!(f, "ModelCategory::Text"),
            ModelCategory::Multimodal { .. } => {
                write!(f, "ModelCategory::Multimodal {{ prefixer: .. }}")
            }
            ModelCategory::Diffusion => write!(f, "ModelCategory::Diffusion"),
            ModelCategory::Audio => write!(f, "ModelCategory::Audio"),
            ModelCategory::Speech => write!(f, "ModelCategory::Speech"),
            ModelCategory::Animation => write!(f, "ModelCategory::Animation"),
            ModelCategory::Embedding => write!(f, "ModelCategory::Embedding"),
        }
    }
}

impl PartialEq for ModelCategory {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Text, Self::Text) => true,
            (Self::Multimodal { .. }, Self::Multimodal { .. }) => true,
            (Self::Audio, Self::Audio) => true,
            (Self::Speech, Self::Speech) => true,
            (Self::Animation, Self::Animation) => true,
            (Self::Diffusion, Self::Diffusion) => true,
            (Self::Embedding, Self::Embedding) => true,
            (
                Self::Text
                | Self::Multimodal { .. }
                | Self::Diffusion
                | Self::Audio
                | Self::Speech
                | Self::Animation
                | Self::Embedding,
                _,
            ) => false,
        }
    }
}

/// Prepend a vision tag appropriate for the model to the prompt. Image indexing is assumed that start at 0.
pub trait MultimodalPromptPrefixer: Send + Sync {
    /// Prefix for inclusion in messages (may do nothing if the chat template handles it).
    fn prefix_image(&self, _image_indices: Vec<usize>, prompt: &str) -> String {
        prompt.to_string()
    }
    /// Prefix for inclusion in messages (may do nothing if the chat template handles it).
    fn prefix_audio(&self, _audio_indexes: Vec<usize>, prompt: &str) -> String {
        prompt.to_string()
    }
    /// Prefix for inclusion in messages (may do nothing if the chat template handles it).
    fn prefix_video(&self, _video_indexes: Vec<usize>, prompt: &str) -> String {
        prompt.to_string()
    }
}

#[derive(Clone)]
pub enum CacheBackendMetadata {
    DefaultInstructions {
        pre_op: CacheInstruction,
        post_op: CacheInstruction,
    },
    PagedAttention {
        metadata: PagedAttentionMeta,
    },
}

#[derive(Clone, Debug)]
pub enum ForwardInputsResult {
    RawLogits {
        logits: Tensor,
    },
    Embeddings {
        embeddings: Tensor,
    },
    CausalGeneration {
        logits: Tensor,
    },
    Image {
        images: Vec<DynamicImage>,
    },
    Speech {
        pcms: Vec<Arc<Vec<f32>>>,
        rates: Vec<usize>,
        channels: Vec<usize>,
    },
    Frames {
        frames: Vec<Arc<Vec<DynamicImage>>>,
        fps: Vec<f64>,
    },
    Transcription {
        texts: Vec<String>,
    },
}

impl ForwardInputsResult {
    fn index_bs(&self, bs_idx: usize) -> hanzo_ml::Result<Self> {
        match self {
            Self::CausalGeneration { logits } => Ok(Self::CausalGeneration {
                logits: logits.i(bs_idx)?,
            }),
            Self::Embeddings { embeddings } => Ok(Self::Embeddings {
                embeddings: embeddings.i(bs_idx)?,
            }),
            Self::RawLogits { logits } => Ok(Self::RawLogits {
                logits: logits.i(bs_idx)?,
            }),
            Self::Image { images } => Ok(Self::Image {
                images: vec![images[bs_idx].clone()],
            }),
            Self::Speech {
                pcms,
                rates,
                channels,
            } => Ok(Self::Speech {
                pcms: vec![pcms[bs_idx].clone()],
                rates: vec![rates[bs_idx]],
                channels: vec![channels[bs_idx]],
            }),
            Self::Frames { frames, fps } => Ok(Self::Frames {
                frames: vec![frames[bs_idx].clone()],
                fps: vec![fps[bs_idx]],
            }),
            Self::Transcription { texts } => Ok(Self::Transcription {
                texts: vec![texts[bs_idx].clone()],
            }),
        }
    }

    fn to_device(&self, device: &Device) -> hanzo_ml::Result<Self> {
        match self {
            Self::CausalGeneration { logits } => Ok(Self::CausalGeneration {
                logits: logits.to_device(device)?,
            }),
            Self::RawLogits { logits } => Ok(Self::RawLogits {
                logits: logits.to_device(device)?,
            }),
            Self::Embeddings { embeddings } => Ok(Self::Embeddings {
                embeddings: embeddings.to_device(device)?,
            }),
            Self::Image { .. } => Ok(self.clone()),
            Self::Speech { .. } => Ok(self.clone()),
            Self::Frames { .. } => Ok(self.clone()),
            Self::Transcription { .. } => Ok(self.clone()),
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct FileListCache {
    files: Vec<String>,
}
/// Takes a decode graph that failed to capture out of service.
///
/// A multi-pass shape fails for reasons of that shape and pass count (the loop's extra laps
/// change what the capture records), so only its `key` is denied: the graphs already cached and
/// every other shape, a 1-pass request included, keep replaying. A 1-pass failure is the plain
/// forward failing, which says nothing about one shape, so graphs are disabled and cleared.
/// Returns whether graphs were disabled.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
pub(crate) fn record_capture_failure<K: PartialEq, E>(
    denied: &mut Vec<K>,
    disabled: &mut bool,
    entries: &mut Vec<E>,
    key: K,
    passes: usize,
) -> bool {
    if passes > 1 {
        if !denied.contains(&key) {
            denied.push(key);
        }
        return false;
    }
    *disabled = true;
    entries.clear();
    true
}

/// One sequence's part in a forward step, as far as `passes="auto"` halting is concerned.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HaltRow {
    pub auto: bool,
    pub prompt: bool,
}

/// Whether a forward step may halt early on convergence under legacy `passes="auto"`.
///
/// A halt clamps every row of the step to the executed lap count, so only a lone Auto prompt row
/// in a single-chunk prefill may halt: a fixed-pass row batched with it must keep its own count,
/// and every chunk of a chunked prefill must run the same count so the cache banks stay aligned.
pub(crate) fn auto_halt_allowed(rows: &[HaltRow], single_chunk: bool) -> bool {
    single_chunk && matches!(rows, [r] if r.auto && r.prompt)
}

/// Whether a forward step may halt early under the active [`crate::recurrence::LoopMode`].
///
/// - [`crate::recurrence::LoopMode::Fixed`]: delegates to [`auto_halt_allowed`] (prefill-only).
/// - [`crate::recurrence::LoopMode::Adaptive`]: permits early convergence exit for both a lone
///   single-chunk prompt AND a lone adaptive decode step; whenever a step halts early,
///   [`apply_loop_trace`] monotonically narrows `seq.set_passes(executed)` so active cache banks
///   remain 100% aligned.
pub(crate) fn adaptive_halt_allowed(
    rows: &[HaltRow],
    single_chunk: bool,
    mode: crate::recurrence::LoopMode,
) -> bool {
    match mode {
        crate::recurrence::LoopMode::Fixed => auto_halt_allowed(rows, single_chunk),
        crate::recurrence::LoopMode::Adaptive => single_chunk && matches!(rows, [r] if r.auto),
    }
}

/// Tell the target what the next forward is: the sequences it runs and, for a hybrid target,
/// whether it verifies staged drafts, which is when the recurrent layers must keep a trail.
/// Points the hybrid cache's recurrent slots at one forward's rows, in row order. A row without
/// a slot unbinds them, so the recurrent layers refuse the forward instead of reading stale slots.
fn bind_recurrent_slots<P: Pipeline + ?Sized>(
    pipeline: &P,
    input_seqs: &[&mut Sequence],
    seq_indices: &[usize],
) {
    if !pipeline.has_hybrid_cache() {
        return;
    }
    let mut hybrid_cache = pipeline.cache().hybrid();
    let Some(device) = hybrid_cache.caches.iter().find_map(|c| match c {
        HybridLayerCache::Recurrent(pool) => Some(pool.device().clone()),
        _ => None,
    }) else {
        return;
    };
    #[allow(clippy::cast_possible_truncation)]
    let host: Option<Vec<u32>> = seq_indices
        .iter()
        .map(|&idx| {
            input_seqs[idx]
                .recurrent_state_idx()
                .map(|slot| slot as u32)
        })
        .collect();
    let bound = host.and_then(|host| {
        let device = Tensor::from_vec(host.clone(), (host.len(),), &device).ok()?;
        Some((device, host))
    });
    let (device, host) = bound.unzip();
    hybrid_cache.set_state_indices(device);
    hybrid_cache.set_state_indices_host(host);
}

fn announce_forward<P: Pipeline + ?Sized>(
    pipeline: &P,
    input_seqs: &[&mut Sequence],
    seq_indices: &[usize],
    single_chunk: bool,
) {
    let ids: Vec<usize> = seq_indices
        .iter()
        .map(|&idx| *input_seqs[idx].id())
        .collect();
    pipeline.note_forward_sequences(&ids);
    let rows: Vec<HaltRow> = seq_indices
        .iter()
        .map(|&idx| HaltRow {
            auto: input_seqs[idx].auto_passes(),
            prompt: input_seqs[idx].is_prompt(),
        })
        .collect();
    let step_mode = if seq_indices
        .iter()
        .any(|&idx| input_seqs[idx].loop_mode() == crate::recurrence::LoopMode::Adaptive)
    {
        crate::recurrence::LoopMode::Adaptive
    } else {
        crate::recurrence::loop_mode()
    };
    let step_policy = seq_indices
        .iter()
        .filter_map(|&idx| input_seqs[idx].inference_policy())
        .next()
        .unwrap_or_default()
        .merge_with_default(&crate::policy::default_inference_policy());
    let allow_auto_halt = adaptive_halt_allowed(&rows, single_chunk, step_mode)
        || (single_chunk && step_policy.early_halt_rms.is_some());
    crate::policy::set_step_policy(step_policy);
    crate::recurrence::begin_step_observation_with_mode(allow_auto_halt, step_mode);
    if pipeline.has_hybrid_cache() {
        let verify_len =
            crate::speculative::staging::staged_batch_width(input_seqs).map(|width| width + 1);
        pipeline.cache().hybrid().expect_verify(verify_len);
    }
}

/// Lock-free single-forward telemetry bitmask set inside `forward_inputs` and consumed by
/// `finish_forward_step` in `Pipeline::step`.
#[derive(Debug, Default)]
pub(crate) struct AtomicForwardStepTelemetry(std::sync::atomic::AtomicU8);

impl AtomicForwardStepTelemetry {
    const DECODE_CAPTURE: u8 = 1 << 0;
    const DECODE_REPLAY: u8 = 1 << 1;
    const PREFILL_CAPTURE: u8 = 1 << 2;
    const PREFILL_REPLAY: u8 = 1 << 3;

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn record_decode_capture(&self) {
        self.0
            .fetch_or(Self::DECODE_CAPTURE, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    pub(crate) fn record_decode_replay(&self) {
        self.0
            .fetch_or(Self::DECODE_REPLAY, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn record_prefill_capture(&self) {
        self.0
            .fetch_or(Self::PREFILL_CAPTURE, std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn record_prefill_replay(&self) {
        self.0
            .fetch_or(Self::PREFILL_REPLAY, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn take(&self) -> crate::sequence::ForwardStepTelemetry {
        let bits = self.0.swap(0, std::sync::atomic::Ordering::Relaxed);
        crate::sequence::ForwardStepTelemetry {
            cuda_decode_graph_capture: bits & Self::DECODE_CAPTURE != 0,
            cuda_decode_graph_replay: bits & Self::DECODE_REPLAY != 0,
            cuda_prefill_graph_capture: bits & Self::PREFILL_CAPTURE != 0,
            cuda_prefill_graph_replay: bits & Self::PREFILL_REPLAY != 0,
        }
    }
}

fn finish_forward_step<P: Pipeline + ?Sized>(
    pipeline: &P,
    input_seqs: &mut [&mut Sequence],
    seq_indices: &[usize],
) {
    crate::policy::clear_step_policy();
    let telemetry = pipeline.take_forward_step_telemetry();
    let loop_trace = crate::recurrence::take_step_trace();
    // Capture the physical group's budget before any row can narrow its next step.
    let batch_depth = if loop_trace.is_some() {
        seq_indices
            .iter()
            .map(|&i| input_seqs[i].passes())
            .max()
            .unwrap_or(0)
    } else {
        0
    };
    let lsa_cfg = crate::attention::LsaConfig::global();
    let mut narrowed_slots: Vec<(usize, usize)> = Vec::new();
    for &idx in seq_indices {
        let seq = &mut input_seqs[idx];
        let lsa_active = lsa_cfg
            .as_ref()
            .is_some_and(|cfg| cfg.active_for_seq_len(seq.get_toks().len()));
        seq.record_forward_step_telemetry(telemetry, lsa_active);
        if let Some(ref trace) = loop_trace {
            if let Some(selected) = apply_loop_trace(seq, trace, batch_depth) {
                if let Some(abandon_from) = pipeline.recurrence_abandon_layer(selected) {
                    if let Some(slot_idx) = seq.recurrent_state_idx() {
                        narrowed_slots.push((slot_idx, abandon_from));
                    }
                    let num_layers = if pipeline.has_hybrid_cache() {
                        pipeline.cache().hybrid().num_layers()
                    } else {
                        seq.normal_cache().len()
                    };
                    let clear_end = num_layers.min(seq.normal_cache().len());
                    for entry in &mut seq.normal_cache()[abandon_from.min(clear_end)..clear_end] {
                        *entry = None;
                    }
                }
            }
        }
    }
    if !narrowed_slots.is_empty() && pipeline.has_hybrid_cache() {
        let mut hybrid = pipeline.cache().hybrid();
        for (slot_idx, abandon_from) in narrowed_slots {
            if let Err(e) = hybrid.reset_seq_higher_passes(slot_idx, abandon_from) {
                tracing::warn!(
                    "Failed resetting abandoned higher-pass recurrent slots for slot {slot_idx} from layer {abandon_from}: {e}"
                );
            }
        }
    }
}

/// Folds one forward step's lap trace into a sequence. The telemetry reads the request's budget
/// before an Auto halt narrows the depth the sequence runs at, so budget, selected depth and
/// executed laps stay separate.
///
/// Returns `Some(selected)` when an early halt monotonically narrowed `seq.passes()` so callers
/// can immediately clear the abandoned higher-pass cache banks (`selected..prev_passes`).
fn apply_loop_trace(
    seq: &mut Sequence,
    trace: &crate::recurrence::StepLapTrace,
    batch_depth: usize,
) -> Option<usize> {
    let prev = seq.passes();
    let halted =
        trace.halted_early && seq.auto_passes() && (1..prev).contains(&trace.passes_executed);
    let selected = if halted { trace.passes_executed } else { prev };
    seq.record_batched_loop_step(trace, selected, batch_depth);
    if halted {
        seq.set_passes(selected);
        return Some(selected);
    }
    None
}

#[async_trait::async_trait]
pub trait Pipeline:
    Send
    + Sync
    + PreProcessingMixin
    + IsqPipelineMixin
    + CacheManagerMixin
    + MetadataMixin
    + AnyMoePipelineMixin
{
    fn forward_inputs(
        &mut self,
        inputs: Box<dyn Any>,
        return_raw_logits: bool,
    ) -> Result<ForwardInputsResult, hanzo_ml::Error>;

    /// Names the sequences the next `forward_inputs` call runs. A target that keeps
    /// per-sequence speculative state attributes it by these ids; the default ignores them.
    fn note_forward_sequences(&self, _seq_ids: &[usize]) {}

    /// Consumes telemetry recorded by the most recent `forward_inputs` call.
    fn take_forward_step_telemetry(&self) -> crate::sequence::ForwardStepTelemetry {
        crate::sequence::ForwardStepTelemetry::default()
    }

    /// Maximum prompt tokens executed per yielded paged-attention prefill step.
    fn paged_prefill_chunk_size(&self) -> usize {
        resolve_paged_prefill_chunk_size()
    }

    fn attach_speculative(
        &mut self,
        _config: crate::speculative::SpeculativeConfig,
    ) -> Result<(), hanzo_ml::Error> {
        hanzo_ml::bail!("This pipeline does not support speculative decoding attachment.")
    }

    /// Run this rank's pipeline-parallel worker loop: receive an activation from the left
    /// neighbour, run this rank's local layers, forward to the right, repeat. The head (rank 0)
    /// runs the normal generation loop instead; non-head ranks call this.
    fn pipeline_parallel_worker(&self) -> Result<(), hanzo_ml::Error> {
        hanzo_ml::bail!("This pipeline does not support pipeline parallelism.")
    }

    /// Release per-sequence speculative-proposer state for sequences that are no longer running.
    /// Called from the engine reap path each step; default no-op for pipelines without a proposer.
    fn retain_speculative_seqs(&mut self, _live: &[usize]) {}

    /// Whether a speculative proposer is attached. Governs whether the non-paged decode
    /// step preserves staged draft tokens (to verify) rather than clearing them.
    fn has_active_speculative_proposer(&self) -> bool {
        false
    }

    /// The speculative proposer attached at load, as it was logged.
    fn drafter(&self) -> Option<crate::speculative::SpeculativeAttachInfo> {
        None
    }

    /// The sparse-attention indexer's key budget per query, for a model that carries one.
    fn indexer_budget(&self) -> Option<usize> {
        None
    }

    /// The pass counts of a looped model; `None` when it runs once.
    fn recurrence(&self) -> Option<crate::recurrence::Limits> {
        None
    }

    /// The trained pass count of a looped checkpoint (e.g. 3); `None` when unlooped.
    fn recurrence_trained_passes(&self) -> Option<usize> {
        None
    }

    /// Number of decoder layers inside the looped core span (`core_end - core_start`); `None` when unlooped.
    fn recurrence_span_layers(&self) -> Option<usize> {
        None
    }

    /// First cache layer index belonging to passes `>= keep_passes` (abandoned on early halt).
    fn recurrence_abandon_layer(&self, _keep_passes: usize) -> Option<usize> {
        None
    }

    /// Number of leading layer recurrent pools required for a sequence running `passes` passes.
    fn recurrence_required_recurrent_pools(&self, _passes: usize) -> Option<usize> {
        None
    }

    fn supports_session_memory(&self) -> bool {
        false
    }
    /// Capability descriptor for native request-scoped latent editing (`hanzoai/engine#311`).
    fn latent_edit_capabilities(&self) -> crate::latent_edit::LatentEditCapabilities {
        let backend = crate::recurrence::device_backend_name(&self.device());
        crate::latent_edit::LatentEditCapabilities::unsupported(
            self.name(),
            backend,
            "this model pipeline does not implement native request-scoped latent editing",
        )
    }

    /// Returns `true` when this pipeline natively implements masked-diffusion generation (e.g. LLaDA).
    fn is_masked_diffusion(&self) -> bool {
        false
    }

    /// Capture an immutable request-pinned snapshot of the model's active programmable memory
    /// overlay (if any) at request admission time.
    fn memory_overlay_snapshot(
        &self,
    ) -> hanzo_ml::Result<Option<Arc<crate::memory::OverlaySnapshot>>> {
        Ok(None)
    }

    /// Return a thread-safe handle to this pipeline's live MVCC `SparseMemoryOverlay` (if any)
    /// so `/v1/memory/banks` can inspect and atomically swap `.hmem` banks without stalling decode.
    fn memory_overlay_handle(&self) -> Option<crate::memory::LiveMemoryOverlayHandle> {
        None
    }

    /// Registers a per-expert SwitchLinear MoE LoRA adapter (`zen7-coder`, `zen7-cyber`, ...) on
    /// this pipeline so requests targeting `spec.sku` share the resident base weights and PLE.
    fn register_switch_linear_adapter(
        &mut self,
        _spec: crate::models::zen7_adapters::SwitchLinearAdapterSpec,
    ) -> anyhow::Result<()> {
        anyhow::bail!("This pipeline does not support SwitchLinear MoE LoRA adapters")
    }

    /// Returns `true` when `sku` resolves to a registered SwitchLinear MoE LoRA adapter on this
    /// pipeline.
    fn has_switch_linear_adapter(&self, _sku: &str) -> bool {
        false
    }

    /// Registers a compact dense behavioral / null-space residual bundle (`CompressedDeltaBundle`)
    /// on this pipeline so requests targeting `spec.sku` share the resident base weights and PLE.
    fn register_compressed_delta_bundle(
        &mut self,
        _spec: crate::models::zen7_adapters::CompressedDeltaSpec,
    ) -> anyhow::Result<()> {
        anyhow::bail!("This pipeline does not support CompressedDeltaBundle dense residuals")
    }
    fn unmount_compressed_delta_bundle(&mut self, _sku: &str) -> bool {
        false
    }

    /// Returns `true` when `sku` resolves to a registered/mounted CompressedDeltaBundle on this
    /// pipeline.
    fn has_compressed_delta_bundle(&self, _sku: &str) -> bool {
        false
    }

    /// Total bytes of mounted `CompressedDeltaBundle` tensors currently resident on this pipeline.
    fn compressed_delta_resident_bytes(&self) -> usize {
        0
    }

    /// Runs zero-double-load in-process Tier 2 Closed-Form Dual AlphaEdit (+ optional persistent
    /// Woodbury RLS) directly on this pipeline's resident model weights and tokenizer.
    fn compile_tier2_alphaedit(
        &self,
        _spec: &crate::models::zen7_tier2::InProcessTier2CompileSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2AlphaEditReport> {
        anyhow::bail!("This pipeline does not support in-process Tier 2 AlphaEdit compilation")
    }

    /// Evaluates a compiled Tier 2 `CompressedDeltaBundle` directly on this pipeline's resident
    /// model weights without disturbing active serving state.
    fn evaluate_tier2_delta(
        &self,
        _spec: &crate::models::zen7_tier2::Tier2DeltaEvalSpec,
    ) -> anyhow::Result<crate::models::zen7_tier2::Tier2DeltaEvalReport> {
        anyhow::bail!("This pipeline does not support in-process Tier 2 delta evaluation")
    }

    /// Returns the domain-separated cryptographic cache-salt tag (`delta_bundle:<sha256>`) for
    /// `sku` (falling back to the pipeline's default compressed delta bundle, if any).
    fn compressed_delta_cache_tag(&self, _sku: Option<&str>) -> Option<String> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    async fn try_sample_speculative_causal_gen(
        &mut self,
        _input_seqs: &mut [&mut Sequence],
        _logits: &[Tensor],
        _prefix_cacher: &mut PrefixCacheManagerV2,
        _disable_eos_stop: bool,
        _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        _metadata: Option<PagedAttentionMeta>,
    ) -> Result<bool, hanzo_ml::Error> {
        Ok(false)
    }

    /// Returns the total of model execution time.
    #[allow(clippy::too_many_arguments)]
    async fn step(
        &mut self,
        input_seqs: &mut [&mut Sequence],
        is_prompt: bool,
        return_raw_logits: bool,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        backend_metadata: CacheBackendMetadata,
    ) -> Result<Duration, hanzo_ml::Error> {
        match backend_metadata {
            CacheBackendMetadata::DefaultInstructions { pre_op, post_op } => {
                // Non-paged decode: keep staged speculative tokens when a proposer is
                // active — they're the drafts to verify this step (the input processor
                // appends them; the driver verifies/clears them). Without a proposer,
                // reset any stale staged state. (The paged path uses a different backend
                // arm, so this only governs the non-paged, e.g. DeepSeek-V4 MTP, path.)
                if !is_prompt && !return_raw_logits && !self.has_active_speculative_proposer() {
                    crate::speculative::driver::clear_staged_speculative_tokens(input_seqs);
                }

                let inputs_iter =
                    std::iter::once(self.get_processor().inputs_processor().process_inputs(
                        self.tokenizer(),
                        input_seqs,
                        is_prompt,
                        self.get_metadata().is_xlora,
                        &self.device(),
                        self.get_metadata().no_kv_cache,
                        None,
                        return_raw_logits,
                        self.get_metadata().sliding_window,
                        self.get_input_processor_config(),
                        None,
                        self.device_mapper(),
                    ));

                let mut logits = vec![None; input_seqs.len()];
                let len_inputs = 1;
                let mut raw_out_logits = vec![vec![None; len_inputs]; input_seqs.len()];
                let mut embedding_logits = vec![None; input_seqs.len()];

                let mut exec_duration = Duration::ZERO;
                for (i, inputs) in inputs_iter.into_iter().enumerate() {
                    let InputProcessorOutput {
                        inputs,
                        seq_indices,
                    } = inputs.map_err(hanzo_ml::Error::msg)?;
                    if i == 0 {
                        match pre_op {
                            CacheInstruction::In => self.clone_in_cache(input_seqs),
                            CacheInstruction::Nothing => (),
                            CacheInstruction::Reset {
                                load_preallocated_cache,
                                reset_non_granular,
                            } => self.set_none_cache(
                                input_seqs,
                                reset_non_granular,
                                false,
                                load_preallocated_cache,
                            ),
                            _ => unreachable!("Unreachable PRE cache op."),
                        }
                    }

                    announce_forward(self, input_seqs, &seq_indices, len_inputs == 1);
                    let start = Instant::now();
                    let raw_logits = self.forward_inputs(inputs, return_raw_logits)?;
                    let end = Instant::now();
                    exec_duration += end.duration_since(start);
                    finish_forward_step(self, input_seqs, &seq_indices);

                    for (logit_idx, seq_idx) in seq_indices.into_iter().enumerate() {
                        if let ForwardInputsResult::RawLogits { logits } = &raw_logits {
                            raw_out_logits[seq_idx][i] =
                                Some(logits.i(logit_idx)?.to_device(&Device::Cpu)?);
                        } else if let ForwardInputsResult::Embeddings { embeddings } = &raw_logits {
                            embedding_logits[seq_idx] =
                                Some(embeddings.i(logit_idx)?.to_device(&Device::Cpu)?);
                        } else {
                            logits[seq_idx] = Some(raw_logits.index_bs(logit_idx)?);
                        }
                    }
                }

                match post_op {
                    CacheInstruction::Out => self.clone_out_cache(input_seqs),
                    CacheInstruction::Nothing => (),
                    CacheInstruction::Reset {
                        load_preallocated_cache,
                        reset_non_granular,
                    } => self.set_none_cache(
                        input_seqs,
                        reset_non_granular,
                        false,
                        load_preallocated_cache,
                    ),
                    _ => unreachable!("Unreachable POST cache op."),
                }

                if raw_out_logits[0][0].is_some() {
                    let start = Instant::now();
                    response::send_raw_responses(
                        input_seqs,
                        raw_out_logits
                            .into_iter()
                            .map(|raw| raw.into_iter().flatten().collect::<Vec<_>>())
                            .collect(),
                    )
                    .await?;
                    let end = Instant::now();
                    exec_duration += end.duration_since(start);

                    return Ok(exec_duration);
                }
                if embedding_logits[0].is_some() {
                    let start = Instant::now();
                    response::send_embedding_responses(
                        input_seqs,
                        embedding_logits
                            .into_iter()
                            .map(|raw| {
                                raw.unwrap()
                                    .to_dtype(DType::F32)
                                    .unwrap()
                                    .to_vec1::<f32>()
                                    .unwrap()
                            })
                            .collect(),
                    )
                    .await?;
                    let end = Instant::now();
                    exec_duration += end.duration_since(start);

                    return Ok(exec_duration);
                }

                let start = Instant::now();
                let logits_on_cpu = logits.len() > 1
                    && !crate::pipeline::sampling::can_batch_sample_on_cuda(input_seqs, &logits);
                let logits = logits
                    .into_iter()
                    .map(|l| {
                        let l = l.expect("missing forward result");
                        if logits_on_cpu {
                            l.to_device(&Device::Cpu)
                        } else {
                            Ok(l)
                        }
                    })
                    .collect::<hanzo_ml::Result<Vec<_>>>()?;

                match &logits[0] {
                    ForwardInputsResult::RawLogits { .. }
                    | ForwardInputsResult::Embeddings { .. } => unreachable!(),
                    ForwardInputsResult::CausalGeneration { .. } => {
                        let logits = logits
                            .into_iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::CausalGeneration { logits } = r
                                else {
                                    unreachable!(
                                        "All results must have same type, `CausalGeneration`"
                                    )
                                };
                                logits
                            })
                            .collect::<Vec<_>>();
                        if is_prompt
                            || return_raw_logits
                            || !self
                                .try_sample_speculative_causal_gen(
                                    input_seqs,
                                    &logits,
                                    prefix_cacher,
                                    disable_eos_stop,
                                    rng.clone(),
                                    None,
                                )
                                .await?
                        {
                            if !is_prompt && !return_raw_logits {
                                for seq in input_seqs.iter() {
                                    seq.record_plain_decode_step();
                                }
                            }
                            self.sample_causal_gen(
                                input_seqs,
                                logits,
                                prefix_cacher,
                                disable_eos_stop,
                                rng,
                            )
                            .await?;
                        }
                    }
                    ForwardInputsResult::Image { .. } => {
                        response::send_image_responses(
                            input_seqs,
                            logits
                                .into_iter()
                                .map(|r| {
                                    #[allow(irrefutable_let_patterns)]
                                    let ForwardInputsResult::Image { images } = r
                                    else {
                                        unreachable!("All results must have same type, `Image`")
                                    };
                                    images
                                        .into_iter()
                                        .next()
                                        .expect("Must have at least 1 element.")
                                })
                                .collect::<Vec<_>>(),
                        )
                        .await?;
                    }
                    ForwardInputsResult::Speech { .. } => {
                        let rates = logits
                            .iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Speech { rates, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Speech`")
                                };
                                assert_eq!(rates.len(), 1, "Each sequence must have 1 PCM output.");
                                *rates.first().unwrap()
                            })
                            .collect::<Vec<_>>();
                        let channels = logits
                            .iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Speech { channels, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Speech`")
                                };
                                assert_eq!(
                                    channels.len(),
                                    1,
                                    "Each sequence must have 1 PCM output."
                                );
                                *channels.first().unwrap()
                            })
                            .collect::<Vec<_>>();
                        let pcms = logits
                            .into_iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Speech { pcms, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Speech`")
                                };
                                assert_eq!(pcms.len(), 1, "Each sequence must have 1 PCM output.");
                                pcms.into_iter().nth(0).unwrap()
                            })
                            .collect::<Vec<_>>();
                        response::send_speech_responses(input_seqs, &pcms, &rates, &channels)
                            .await?;
                    }
                    ForwardInputsResult::Frames { .. } => {
                        let fps = logits
                            .iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Frames { fps, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Frames`")
                                };
                                assert_eq!(fps.len(), 1, "Each sequence must have 1 frame set.");
                                *fps.first().unwrap()
                            })
                            .collect::<Vec<_>>();
                        let frames = logits
                            .into_iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Frames { frames, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Frames`")
                                };
                                assert_eq!(frames.len(), 1, "Each sequence must have 1 frame set.");
                                frames.into_iter().nth(0).unwrap()
                            })
                            .collect::<Vec<_>>();
                        response::send_frames_responses(input_seqs, &frames, &fps).await?;
                    }
                    ForwardInputsResult::Transcription { .. } => {
                        response::send_transcription_responses(
                            input_seqs,
                            logits
                                .into_iter()
                                .map(|r| {
                                    #[allow(irrefutable_let_patterns)]
                                    let ForwardInputsResult::Transcription { texts } = r
                                    else {
                                        unreachable!(
                                            "All results must have same type, `Transcription`"
                                        )
                                    };
                                    texts
                                        .into_iter()
                                        .next()
                                        .expect("Must have at least 1 element.")
                                })
                                .collect::<Vec<_>>(),
                        )
                        .await?;
                    }
                }
                let end = Instant::now();
                exec_duration += end.duration_since(start);

                Ok(exec_duration)
            }
            CacheBackendMetadata::PagedAttention { metadata } => {
                let speculative_metadata = metadata.clone();
                let has_hybrid = self.has_hybrid_cache();
                let pa_block_size = metadata.block_size.max(1);
                let has_multimodal = input_seqs
                    .iter()
                    .any(|seq| seq.has_images() || seq.has_audios() || seq.has_videos());
                let max_chunk_size =
                    if is_prompt && !return_raw_logits && !self.get_metadata().is_xlora {
                        if !has_multimodal {
                            Some(self.paged_prefill_chunk_size().max(1))
                        } else if has_hybrid {
                            // Keep multimodal prompts intact across image placeholders while
                            // still allowing hybrid models to split at block-aligned snapshot
                            // boundaries when needed.
                            Some(usize::MAX)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                struct PromptOrig {
                    tokens: Vec<u32>,
                    prefix_cache_len: usize,
                    start_offset: usize,
                    total_len: usize,
                    snapshot_target: Option<usize>,
                    prefill_started_before: bool,
                }
                let originals = if is_prompt {
                    input_seqs
                        .iter()
                        .map(|seq| {
                            let tokens = seq.get_toks().to_vec();
                            let total_len = tokens.len();
                            let prefix_cache_len = seq.prefix_cache_len();
                            let start_offset = seq
                                .prefill_chunk_offset()
                                .max(prefix_cache_len)
                                .min(total_len);
                            PromptOrig {
                                tokens,
                                prefix_cache_len,
                                start_offset,
                                total_len,
                                snapshot_target: seq.recurrent_snapshot_target(),
                                prefill_started_before: seq.prefill_started(),
                            }
                        })
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                // Execute AT MOST ONE prefill round (one chunk per sequence) per `step()`,
                // then yield back to the scheduler so active decode streams can interleave
                // between chunks instead of stalling for an entire long prompt.
                let round_forwards = if is_prompt {
                    let spans = originals
                        .iter()
                        .map(|o| (o.start_offset, o.total_len, o.snapshot_target))
                        .collect::<Vec<_>>();
                    next_prefill_round(&spans, max_chunk_size, pa_block_size, has_hybrid)
                } else {
                    Vec::new()
                };
                let is_single_full_chunk = !is_prompt
                    || (round_forwards.len() == 1
                        && round_forwards[0].len() == input_seqs.len()
                        && round_forwards[0].iter().all(|c| {
                            let orig = &originals[c.seq];
                            !orig.prefill_started_before
                                && c.start == orig.prefix_cache_len
                                && c.end == orig.total_len
                        }));
                let needs_chunk_slice = is_prompt
                    && (round_forwards.len() > 1
                        || round_forwards.iter().flatten().any(|c| {
                            let orig = &originals[c.seq];
                            c.start != orig.prefix_cache_len || c.end != orig.total_len
                        }));
                let (mut logits, mut raw_out_logits, mut embedding_logits, mut exec_duration) = {
                    let inputs_iter = if needs_chunk_slice {
                        let saved_prefill_toks: Vec<Option<Vec<u32>>> = input_seqs
                            .iter_mut()
                            .map(|seq| seq.take_prefill_toks())
                            .collect();
                        let mut inputs = Vec::with_capacity(round_forwards.len());
                        for forward in &round_forwards {
                            let rows = forward.iter().map(|c| c.seq).collect::<Vec<_>>();
                            for chunk in forward {
                                let seq = &mut input_seqs[chunk.seq];
                                seq.set_prefix_cache_len(chunk.start);
                                seq.set_prefill_toks(
                                    originals[chunk.seq].tokens[..chunk.end].to_vec(),
                                );
                            }
                            let mut forward_seqs = input_seqs
                                .iter_mut()
                                .enumerate()
                                .filter_map(|(idx, seq)| rows.contains(&idx).then_some(&mut **seq))
                                .collect::<Vec<_>>();
                            let mut processed =
                                self.get_processor().inputs_processor().process_inputs(
                                    self.tokenizer(),
                                    forward_seqs.as_mut_slice(),
                                    is_prompt,
                                    self.get_metadata().is_xlora,
                                    &self.device(),
                                    self.get_metadata().no_kv_cache,
                                    None,
                                    return_raw_logits,
                                    self.get_metadata().sliding_window,
                                    self.get_input_processor_config(),
                                    Some(metadata.clone()),
                                    self.device_mapper(),
                                );
                            drop(forward_seqs);
                            if let Ok(processed) = &mut processed {
                                for seq_idx in &mut processed.seq_indices {
                                    *seq_idx = rows[*seq_idx];
                                }
                            }
                            inputs.push(processed);
                        }
                        for ((seq, orig), saved_toks) in input_seqs
                            .iter_mut()
                            .zip(originals.iter())
                            .zip(saved_prefill_toks.into_iter())
                        {
                            seq.set_prefix_cache_len(orig.prefix_cache_len);
                            if let Some(toks) = saved_toks {
                                seq.set_prefill_toks(toks);
                            } else {
                                seq.reset_prefill_toks();
                            }
                        }
                        inputs
                    } else {
                        vec![self.get_processor().inputs_processor().process_inputs(
                            self.tokenizer(),
                            input_seqs,
                            is_prompt,
                            self.get_metadata().is_xlora,
                            &self.device(),
                            self.get_metadata().no_kv_cache,
                            None,
                            return_raw_logits,
                            self.get_metadata().sliding_window,
                            self.get_input_processor_config(),
                            Some(metadata),
                            self.device_mapper(),
                        )]
                    };
                    let mut logits = vec![None; input_seqs.len()];
                    let len_inputs = inputs_iter.len();
                    let mut raw_out_logits = vec![vec![None; len_inputs]; input_seqs.len()];
                    let mut embedding_logits = vec![None; input_seqs.len()];

                    let mut exec_duration = Duration::ZERO;
                    for (i, inputs) in inputs_iter.into_iter().enumerate() {
                        let InputProcessorOutput {
                            inputs,
                            seq_indices,
                        } = inputs.map_err(hanzo_ml::Error::msg)?;

                        bind_recurrent_slots(self, input_seqs, &seq_indices);
                        announce_forward(self, input_seqs, &seq_indices, is_single_full_chunk);
                        let start = Instant::now();
                        let raw_logits = self.forward_inputs(inputs, return_raw_logits)?;
                        let end = Instant::now();
                        exec_duration += end.duration_since(start);
                        finish_forward_step(self, input_seqs, &seq_indices);

                        if is_prompt {
                            if let Some(forward_chunks) = round_forwards.get(i) {
                                for chunk in forward_chunks {
                                    let seq = &mut input_seqs[chunk.seq];
                                    seq.set_prefill_started(true);
                                    seq.set_prefill_chunk_offset(chunk.end);
                                    if seq
                                        .recurrent_snapshot_target()
                                        .is_some_and(|target| chunk.end >= target)
                                        || chunk.end >= originals[chunk.seq].total_len
                                    {
                                        seq.set_recurrent_snapshot_target(None);
                                    }
                                }
                            } else {
                                for &seq_idx in &seq_indices {
                                    let seq = &mut input_seqs[seq_idx];
                                    seq.set_prefill_started(true);
                                    seq.set_prefill_chunk_offset(originals[seq_idx].total_len);
                                    seq.set_recurrent_snapshot_target(None);
                                }
                            }
                        }

                        if is_prompt && has_hybrid {
                            let hybrid_cache = self.cache().hybrid();
                            for &seq_idx in &seq_indices {
                                let seq = &input_seqs[seq_idx];
                                if seq.narrowed_from_budget() {
                                    continue;
                                }
                                let Some(slot_idx) = seq.recurrent_state_idx() else {
                                    continue;
                                };
                                let Some(seq_len) = hybrid_cache.recurrent_offset(slot_idx) else {
                                    continue;
                                };
                                let Some(orig) = originals.get(seq_idx) else {
                                    continue;
                                };
                                if seq_len == 0
                                    || seq_len % pa_block_size != 0
                                    || seq_len > orig.tokens.len()
                                {
                                    continue;
                                }
                                if let Ok(snapshots) =
                                    hybrid_cache.snapshot_recurrent_state(slot_idx)
                                {
                                    if !snapshots.is_empty() {
                                        let num_blocks = seq_len / pa_block_size;
                                        let block_hashes =
                                            crate::paged_attention::block_hash::compute_block_hashes(
                                                &orig.tokens,
                                                pa_block_size,
                                                seq.mm_features(),
                                                &seq.prefix_hash_keys(),
                                            );
                                        if block_hashes.len() >= num_blocks {
                                            let scope = recurrent_prefix_scope(self, seq);
                                            prefix_cacher.add_paged_recurrent_prefix(
                                                scope,
                                                block_hashes[..num_blocks].to_vec(),
                                                snapshots,
                                            );
                                        }
                                    }
                                }
                            }
                        }

                        for (logit_idx, seq_idx) in seq_indices.into_iter().enumerate() {
                            if let ForwardInputsResult::RawLogits { logits } = &raw_logits {
                                raw_out_logits[seq_idx][i] =
                                    Some(logits.i(logit_idx)?.to_device(&Device::Cpu)?);
                            } else if let ForwardInputsResult::Embeddings { embeddings } =
                                &raw_logits
                            {
                                embedding_logits[seq_idx] =
                                    Some(embeddings.i(logit_idx)?.to_device(&Device::Cpu)?);
                            } else {
                                logits[seq_idx] = Some(raw_logits.index_bs(logit_idx)?);
                            }
                        }
                    }
                    (logits, raw_out_logits, embedding_logits, exec_duration)
                };

                // Only sample / emit first tokens for sequences that completed their final
                // prefill chunk on this step. Unfinished chunked prefills return immediately
                // so the scheduler can interleave active decode streams between chunks.
                let finished_indices: Option<Vec<usize>> = if is_prompt {
                    let done: Vec<usize> = originals
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, orig)| {
                            (input_seqs[idx].prefill_chunk_offset() >= orig.total_len)
                                .then_some(idx)
                        })
                        .collect();
                    if done.is_empty() {
                        return Ok(exec_duration);
                    }
                    (done.len() < input_seqs.len()).then_some(done)
                } else {
                    None
                };
                let (mut active_seqs_buf, logits, raw_out_logits, embedding_logits) =
                    if let Some(finished_indices) = finished_indices {
                        let mut active_logits = Vec::with_capacity(finished_indices.len());
                        let mut active_raw = Vec::with_capacity(finished_indices.len());
                        let mut active_emb = Vec::with_capacity(finished_indices.len());
                        for &idx in &finished_indices {
                            active_logits.push(logits[idx].take());
                            active_raw.push(std::mem::take(&mut raw_out_logits[idx]));
                            active_emb.push(embedding_logits[idx].take());
                        }
                        let active_seqs: Vec<&mut Sequence> = input_seqs
                            .iter_mut()
                            .enumerate()
                            .filter_map(|(idx, seq)| {
                                finished_indices.contains(&idx).then_some(&mut **seq)
                            })
                            .collect();
                        (active_seqs, active_logits, active_raw, active_emb)
                    } else {
                        let active_seqs: Vec<&mut Sequence> =
                            input_seqs.iter_mut().map(|seq| &mut **seq).collect();
                        (active_seqs, logits, raw_out_logits, embedding_logits)
                    };
                let input_seqs = active_seqs_buf.as_mut_slice();

                if raw_out_logits[0][0].is_some() {
                    let start = Instant::now();
                    response::send_raw_responses(
                        input_seqs,
                        raw_out_logits
                            .into_iter()
                            .map(|raw| raw.into_iter().flatten().collect::<Vec<_>>())
                            .collect(),
                    )
                    .await?;
                    let end = Instant::now();
                    exec_duration += end.duration_since(start);

                    return Ok(exec_duration);
                }
                if embedding_logits[0].is_some() {
                    let start = Instant::now();
                    response::send_embedding_responses(
                        input_seqs,
                        embedding_logits
                            .into_iter()
                            .map(|raw| {
                                raw.unwrap()
                                    .to_dtype(DType::F32)
                                    .unwrap()
                                    .to_vec1::<f32>()
                                    .unwrap()
                            })
                            .collect(),
                    )
                    .await?;
                    let end = Instant::now();
                    exec_duration += end.duration_since(start);

                    return Ok(exec_duration);
                }

                let start = Instant::now();
                let logits_on_cpu = logits.len() > 1
                    && !crate::pipeline::sampling::can_batch_sample_on_cuda(input_seqs, &logits);
                let logits = logits
                    .into_iter()
                    .map(|l| {
                        let l = l.expect("missing forward result");
                        if logits_on_cpu {
                            l.to_device(&Device::Cpu)
                        } else {
                            Ok(l)
                        }
                    })
                    .collect::<hanzo_ml::Result<Vec<_>>>()?;
                match &logits[0] {
                    ForwardInputsResult::RawLogits { .. }
                    | ForwardInputsResult::Embeddings { .. } => unreachable!(),
                    ForwardInputsResult::CausalGeneration { .. } => {
                        let logits = logits
                            .into_iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::CausalGeneration { logits } = r
                                else {
                                    unreachable!("All results must have same type")
                                };
                                logits
                            })
                            .collect::<Vec<_>>();
                        if is_prompt
                            || return_raw_logits
                            || !self
                                .try_sample_speculative_causal_gen(
                                    input_seqs,
                                    &logits,
                                    prefix_cacher,
                                    disable_eos_stop,
                                    rng.clone(),
                                    Some(speculative_metadata),
                                )
                                .await?
                        {
                            if !is_prompt && !return_raw_logits {
                                for seq in input_seqs.iter() {
                                    seq.record_plain_decode_step();
                                }
                            }
                            self.sample_causal_gen(
                                input_seqs,
                                logits,
                                prefix_cacher,
                                disable_eos_stop,
                                rng,
                            )
                            .await?;
                        }
                    }
                    ForwardInputsResult::Image { .. } => {
                        response::send_image_responses(
                            input_seqs,
                            logits
                                .into_iter()
                                .map(|r| {
                                    #[allow(irrefutable_let_patterns)]
                                    let ForwardInputsResult::Image { images } = r
                                    else {
                                        unreachable!("All results must have same type, `Image`")
                                    };
                                    images
                                        .into_iter()
                                        .next()
                                        .expect("Must have at least 1 element.")
                                })
                                .collect::<Vec<_>>(),
                        )
                        .await?;
                    }
                    ForwardInputsResult::Speech { .. } => {
                        let rates = logits
                            .iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Speech { rates, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Speech`")
                                };
                                assert_eq!(rates.len(), 1, "Each sequence must have 1 PCM output.");
                                *rates.first().unwrap()
                            })
                            .collect::<Vec<_>>();
                        let channels = logits
                            .iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Speech { channels, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Speech`")
                                };
                                assert_eq!(
                                    channels.len(),
                                    1,
                                    "Each sequence must have 1 PCM output."
                                );
                                *channels.first().unwrap()
                            })
                            .collect::<Vec<_>>();
                        let pcms = logits
                            .into_iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Speech { pcms, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Speech`")
                                };
                                assert_eq!(pcms.len(), 1, "Each sequence must have 1 PCM output.");
                                pcms.into_iter().nth(0).unwrap()
                            })
                            .collect::<Vec<_>>();
                        response::send_speech_responses(input_seqs, &pcms, &rates, &channels)
                            .await?;
                    }
                    ForwardInputsResult::Frames { .. } => {
                        let fps = logits
                            .iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Frames { fps, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Frames`")
                                };
                                assert_eq!(fps.len(), 1, "Each sequence must have 1 frame set.");
                                *fps.first().unwrap()
                            })
                            .collect::<Vec<_>>();
                        let frames = logits
                            .into_iter()
                            .map(|r| {
                                #[allow(irrefutable_let_patterns)]
                                let ForwardInputsResult::Frames { frames, .. } = r
                                else {
                                    unreachable!("All results must have same type, `Frames`")
                                };
                                assert_eq!(frames.len(), 1, "Each sequence must have 1 frame set.");
                                frames.into_iter().nth(0).unwrap()
                            })
                            .collect::<Vec<_>>();
                        response::send_frames_responses(input_seqs, &frames, &fps).await?;
                    }
                    ForwardInputsResult::Transcription { .. } => {
                        response::send_transcription_responses(
                            input_seqs,
                            logits
                                .into_iter()
                                .map(|r| {
                                    #[allow(irrefutable_let_patterns)]
                                    let ForwardInputsResult::Transcription { texts } = r
                                    else {
                                        unreachable!(
                                            "All results must have same type, `Transcription`"
                                        )
                                    };
                                    texts
                                        .into_iter()
                                        .next()
                                        .expect("Must have at least 1 element.")
                                })
                                .collect::<Vec<_>>(),
                        )
                        .await?;
                    }
                }
                let end = Instant::now();
                exec_duration += end.duration_since(start);

                Ok(exec_duration)
            }
        }
    }

    async fn sample_causal_gen(
        &self,
        seqs: &mut [&mut Sequence],
        logits: Vec<Tensor>,
        prefix_cacher: &mut PrefixCacheManagerV2,
        disable_eos_stop: bool,
        rng: Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Result<(), hanzo_ml::Error>;

    fn category(&self) -> ModelCategory;

    /// Return encoder cache hit/miss counters (hits, misses) if this pipeline has an encoder cache.
    fn encoder_cache_counters(&self) -> Option<(Arc<AtomicUsize>, Arc<AtomicUsize>)> {
        None
    }
}

pub(crate) fn extract_logits(
    logits: &Tensor,
    context_lens: Vec<(usize, usize)>,
) -> hanzo_ml::Result<Tensor> {
    let mut toks = Vec::new();
    for (dim, (start, len)) in logits.chunk(logits.dims()[0], 0)?.iter().zip(context_lens) {
        toks.push(dim.narrow(1, start, len)?);
    }
    Tensor::cat(&toks, 0)
}

#[cfg(test)]
mod tests {
    use crate::MessageContent;
    use either::Either;
    use indexmap::IndexMap;
    use serde_json::Value;

    macro_rules! hashmap {
        (@single $($x:tt)*) => (());
        (@count $($rest:expr),*) => (<[()]>::len(&[$(hashmap!(@single $rest)),*]));

        ($($key:expr => $value:expr,)+) => { hashmap!($($key => $value),+) };
        ($($key:expr => $value:expr),*) => {
            {
                let _cap = hashmap!(@count $($key),*);
                let mut _map = ::indexmap::IndexMap::with_capacity(_cap);
                $(
                    let _ = _map.insert($key, Value::String($value));
                )*
                _map
            }
        };
    }

    #[cfg(test)]
    #[track_caller]
    fn test_with_inputs(
        templates: &[(bool, &str, &str, &str, &str)],
        expected_outputs: &[&str],
        inputs: Vec<IndexMap<String, MessageContent>>,
    ) {
        use crate::pipeline::chat_template::ChatTemplateValue;

        use super::chat_template::apply_chat_template_to;
        let mut failed = Vec::new();
        let n_templates = templates.len();
        for ((has_system, bos, eos, unk, template), expected) in
            templates.iter().zip(expected_outputs)
        {
            let output = match apply_chat_template_to(
                if !has_system {
                    inputs[1..].to_vec()
                } else {
                    inputs.clone()
                },
                true,
                None,
                None, // reasoning_effort
                None, // preserve_thinking
                &ChatTemplateValue(Either::Left(template.to_string())),
                Some(bos.to_string()),
                Some(eos.to_string()),
                Some(unk.to_string()),
                Vec::new(),
            ) {
                Ok(v) => v,
                Err(e) => {
                    failed.push(format!("Failed with {e}."));
                    continue;
                }
            };
            if output != *expected {
                failed.push(format!(
                    "Expected: `{}` \n\nGot:      `{}`",
                    expected.replace('\n', "\\n"),
                    output.replace('\n', "\\n")
                ));
            }
        }
        if !failed.is_empty() {
            for (i, line) in failed.iter().enumerate() {
                println!("------------ Template {i} ------------");
                println!("{line}");
            }
            println!("------------------------");
            panic!("{}/{n_templates} chat templates failed.", failed.len());
        }
    }

    #[test]
    /// Generating these cases:
    /// ```py
    /// >>> t=transformers.AutoTokenizer.from_pretrained(...)
    /// # If non-system prompt model
    /// >>> t.apply_chat_template([{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi there"},{"role":"user","content":"Who are you"},{"role":"assistant","content":"   I am an assistant   "},{"role":"user","content":"Another question"}], add_generation_prompt=True, tokenize=False)
    /// # If system prompt model
    /// >>> t.apply_chat_template([{"role":"system","content":"You are a helpful assistant"},{"role":"user","content":"Hello"},{"role":"assistant","content":"Hi there"},{"role":"user","content":"Who are you"},{"role":"assistant","content":"   I am an assistant   "},{"role":"user","content":"Another question"}], add_generation_prompt=True, tokenize=False)
    /// ```
    fn test_chat_templates() {
        let templates = [
            // ChatML: https://huggingface.co/teknium/OpenHermes-2.5-Mistral-7B
            (true, "<s>", "</s>", "<unk>", "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"),
            // mistralai/Mistral-7B-Instruct-v0.1
            (false, "<s>", "</s>", "<unk>", "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token + ' ' }}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"),
            // meta-llama/Llama-2-13b-chat-hf
            (true, "<s>", "</s>", "<unk>", "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' '  + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}"),
            // mistralai/Mixtral-8x7B-Instruct-v0.1
            (false, "<s>", "</s>", "<unk>", "{{ bos_token }}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token}}{% else %}{{ raise_exception('Only user and assistant roles are supported!') }}{% endif %}{% endfor %}"),
            // google/gemma-7b-it
            (false, "<bos>", "<eos>", "<unk>", "{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}"),
            // HuggingFaceM4/idefics2-8b-chatty
            (true, "<s>", "</s>", "<unk>", "{% for message in messages %}{{message['role'].capitalize()}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"),
        ];
        let expected_outputs = [
            // ChatML: https://huggingface.co/teknium/OpenHermes-2.5-Mistral-7B
            "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\nHi there<|im_end|>\n<|im_start|>user\nWho are you<|im_end|>\n<|im_start|>assistant\n   I am an assistant   <|im_end|>\n<|im_start|>user\nAnother question<|im_end|>\n<|im_start|>assistant\n",
            // mistralai/Mistral-7B-Instruct-v0.1
            "<s>[INST] Hello [/INST]Hi there</s> [INST] Who are you [/INST]   I am an assistant   </s> [INST] Another question [/INST]",
            // meta-llama/Llama-2-13b-chat-hf
            "<s>[INST] <<SYS>>\nYou are a helpful assistant\n<</SYS>>\n\nHello [/INST] Hi there </s><s>[INST] Who are you [/INST] I am an assistant </s><s>[INST] Another question [/INST]",
            // mistralai/Mixtral-8x7B-Instruct-v0.1
            "<s>[INST] Hello [/INST]Hi there</s>[INST] Who are you [/INST]   I am an assistant   </s>[INST] Another question [/INST]",
            // google/gemma-7b-it
            "<bos><start_of_turn>user\nHello<end_of_turn>\n<start_of_turn>model\nHi there<end_of_turn>\n<start_of_turn>user\nWho are you<end_of_turn>\n<start_of_turn>model\nI am an assistant<end_of_turn>\n<start_of_turn>user\nAnother question<end_of_turn>\n<start_of_turn>model\n",
        ];
        let messages = [
            ["system", "You are a helpful assistant"],
            ["user", "Hello"],
            ["assistant", "Hi there"],
            ["user", "Who are you"],
            ["assistant", "   I am an assistant   "],
            ["user", "Another question"],
        ];
        let mut inputs = Vec::new();
        for [role, content] in messages {
            let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
                IndexMap::new();
            message.insert("role".to_string(), Either::Left(role.to_string()));
            message.insert("content".to_string(), Either::Left(content.to_string()));
            inputs.push(message);
        }
        test_with_inputs(&templates, &expected_outputs, inputs);
    }

    #[test]
    /// Generating these cases:
    /// ```py
    /// >>> processor=transformers.AutoProcessor.from_pretrained(...)
    /// >>> processor.apply_chat_template([
    ///         {"role":"system","content":[{"type":"text", "text": "You are a helpful assistant"}]},
    ///         {"role":"user","content":[{"type":"image"}, {"type":"text", "text": "Hello, please describe the above."}]},
    ///         {"role":"assistant","content":[{"type":"text", "text": "Hi there"}]},
    ///         {"role":"user","content":[{"type":"text", "text": "Who are you"}]},
    ///         {"role":"assistant","content":[{"type":"text", "text": "   I am an assistant   "}]},
    ///         {"role":"user","content":[{"type":"text", "text": "Another question"}]}
    ///     ], add_generation_prompt=True, tokenize=False)
    /// ```
    fn test_image_chat_templates() {
        let templates = [
            // HuggingFaceM4/idefics2-8b-chatty
            (true, "<s>", "</s>", "<unk>", "{% for message in messages %}{{message['role'].capitalize()}}{% if message['content'][0]['type'] == 'image' %}{{':'}}{% else %}{{': '}}{% endif %}{% for line in message['content'] %}{% if line['type'] == 'text' %}{{line['text']}}{% elif line['type'] == 'image' %}{{ '<image>' }}{% endif %}{% endfor %}<end_of_utterance>\n{% endfor %}{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"),
        ];
        let expected_outputs = [
            // HuggingFaceM4/idefics2-8b-chatty
            "System: You are a helpful assistant<end_of_utterance>\nUser:<image>Hello, please describe the above.<end_of_utterance>\nAssistant: Hi there<end_of_utterance>\nUser:<image>This is me, who are you<end_of_utterance>\nAssistant:    I am an assistant   <end_of_utterance>\nUser:<image>Another question, what is this?<end_of_utterance>\nAssistant:",
        ];

        let mut inputs = Vec::new();

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("system".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![hashmap! {
                "type".to_string() => "text".to_string(),
                "text".to_string() => "You are a helpful assistant".to_string()
            }]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("user".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![
                hashmap! {
                    "type".to_string() => "image".to_string()
                },
                hashmap! {
                    "type".to_string() => "text".to_string(),
                    "text".to_string() => "Hello, please describe the above.".to_string()
                },
            ]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("assistant".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![hashmap! {
                "type".to_string() => "text".to_string(),
                "text".to_string() => "Hi there".to_string()
            }]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("user".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![
                hashmap! {
                    "type".to_string() => "image".to_string()
                },
                hashmap! {
                    "type".to_string() => "text".to_string(),
                    "text".to_string() => "This is me, who are you".to_string()
                },
            ]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("assistant".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![hashmap! {
                "type".to_string() => "text".to_string(),
                "text".to_string() => "   I am an assistant   ".to_string()
            }]),
        );
        inputs.push(message);

        let mut message: IndexMap<String, Either<String, Vec<IndexMap<String, Value>>>> =
            IndexMap::new();
        message.insert("role".to_string(), Either::Left("user".to_string()));
        message.insert(
            "content".to_string(),
            Either::Right(vec![
                hashmap! {
                    "type".to_string() => "image".to_string()
                },
                hashmap! {
                    "type".to_string() => "text".to_string(),
                    "text".to_string() => "Another question, what is this?".to_string()
                },
            ]),
        );
        inputs.push(message);

        test_with_inputs(&templates, &expected_outputs, inputs);
    }

    #[test]
    fn hybrid_prefill_chunk_plan_hits_demand_snapshot_target_1248_and_aligned_1280() {
        let collect_chunks = |start: usize,
                              total: usize,
                              max_chunk_size: usize,
                              block_size: usize,
                              has_hybrid: bool,
                              target: Option<usize>| {
            let mut cur = start;
            let mut chunks = Vec::new();
            while cur < total {
                let end = super::next_hybrid_prefill_chunk_end(
                    cur,
                    total,
                    max_chunk_size,
                    block_size,
                    has_hybrid,
                    target,
                );
                assert!(end > cur && end <= total);
                chunks.push((cur, end));
                cur = end;
            }
            chunks
        };

        // 1,310-token prompt after a miss at cached prefix length 1,248 (39 * 32):
        // splits at 1248 (demand target) AND 1280 (aligned prompt boundary) on both CUDA and Metal/CPU.
        assert_eq!(
            collect_chunks(0, 1310, 4096, 32, true, Some(1248)),
            vec![(0, 1248), (1248, 1280), (1280, 1310)]
        );
        assert_eq!(
            collect_chunks(0, 1310, usize::MAX, 32, true, Some(1248)),
            vec![(0, 1248), (1248, 1280), (1280, 1310)]
        );

        // Partial hit at 576 when KV prefix matched 1248: advances 576 -> 1248 -> 1280 -> 1310.
        assert_eq!(
            collect_chunks(576, 1310, 4096, 32, true, Some(1248)),
            vec![(576, 1248), (1248, 1280), (1280, 1310)]
        );

        // Initial cold 1,310-token prompt (no target yet): splits at aligned 1280.
        assert_eq!(
            collect_chunks(0, 1310, 4096, 32, true, None),
            vec![(0, 1280), (1280, 1310)]
        );

        // Non-hybrid model stays single-chunk within max_chunk_size.
        assert_eq!(
            collect_chunks(0, 1310, 4096, 32, false, Some(1248)),
            vec![(0, 1310)]
        );
    }

    #[test]
    fn hybrid_prefill_never_mixes_new_and_continuing_rows() {
        use super::{prefill_forwards, PrefillChunk};
        let chunk = |seq, start, end| PrefillChunk { seq, start, end };

        // A fresh 32-token prompt beside a prompt that hit 320 cached tokens of 352: the
        // scheduler buckets them together (32 uncached tokens each), the recurrent layers cannot.
        assert_eq!(
            prefill_forwards(&[(0, 32, None), (320, 352, None)], Some(4096), 32, true),
            vec![vec![chunk(0, 0, 32)], vec![chunk(1, 320, 352)]]
        );
        assert_eq!(
            prefill_forwards(&[(0, 32, None), (320, 352, None)], Some(4096), 32, false),
            vec![vec![chunk(0, 0, 32), chunk(1, 320, 352)]]
        );
        // Equal fresh prompts still share every forward.
        assert_eq!(
            prefill_forwards(&[(0, 1310, None), (0, 1310, None)], Some(4096), 32, true),
            vec![
                vec![chunk(0, 0, 1280), chunk(1, 0, 1280)],
                vec![chunk(0, 1280, 1310), chunk(1, 1280, 1310)],
            ]
        );
        // Without a chunk size (raw logits) a hybrid batch is still split, never padded.
        assert_eq!(
            prefill_forwards(&[(0, 40, None), (0, 72, None)], None, 32, true),
            vec![vec![chunk(0, 0, 40)], vec![chunk(1, 0, 72)]]
        );

        // Every batch the scheduler can hand over: each forward is uniform, and each sequence's
        // chunks tile its uncached span in order.
        let spans_of = |seed: usize| -> Vec<super::PrefillSpan> {
            (0..1 + seed % 4)
                .map(|i| {
                    let x = seed.wrapping_mul(2654435761).rotate_left(7 * i as u32 + 3);
                    let prefix = (x % 5) * 32 * (x % 3);
                    let total = prefix + 1 + (x >> 8) % 300;
                    let target = (x % 7 == 0).then_some(((prefix + total) / 64) * 32);
                    (prefix, total, target)
                })
                .collect()
        };
        for seed in 0..2000 {
            let spans = spans_of(seed);
            for max_chunk in [Some(64), Some(4096), Some(usize::MAX), None] {
                let forwards = prefill_forwards(&spans, max_chunk, 32, true);
                let mut next: Vec<usize> = spans.iter().map(|s| s.0).collect();
                for forward in &forwards {
                    let head = forward[0];
                    for c in forward {
                        assert_eq!(c.start == 0, head.start == 0, "{spans:?} {forwards:?}");
                        assert_eq!(c.end - c.start, head.end - head.start, "{spans:?}");
                        assert_eq!(c.start, next[c.seq], "{spans:?} {forwards:?}");
                        assert!(c.end > c.start);
                        next[c.seq] = c.end;
                    }
                }
                let totals: Vec<usize> = spans.iter().map(|s| s.1).collect();
                assert_eq!(next, totals, "{spans:?} {forwards:?}");
            }
        }
    }

    #[test]
    fn concurrent_65k_and_short_prefills_stay_within_token_budget_and_cuda_i32_limit() {
        use super::{next_prefill_round, prefill_forwards, DEFAULT_PAGED_PREFILL_CHUNK_SIZE};

        // Regression test for 4 x ~65k-token prompts + 16 short (128-token) prompts.
        let mut spans: Vec<super::PrefillSpan> = Vec::with_capacity(20);
        for _ in 0..4 {
            spans.push((0, 65_536, None));
        }
        for _ in 0..16 {
            spans.push((0, 128, None));
        }

        const ZEN7_VOCAB: usize = 248_320;
        const ZEN7_HIDDEN: usize = 2_048;
        const ZEN7_TOPK: usize = 8;

        for has_hybrid in [true, false] {
            let round = next_prefill_round(
                &spans,
                Some(DEFAULT_PAGED_PREFILL_CHUNK_SIZE),
                32,
                has_hybrid,
            );
            // Each forward's padded token count must stay <= 4096 (not 4*4096=16384 or 20*4096=81920).
            for fwd in &round {
                let max_len = fwd.iter().map(|c| c.end - c.start).max().unwrap_or(0);
                let padded_tokens = fwd.len() * max_len;
                assert!(
                    padded_tokens <= DEFAULT_PAGED_PREFILL_CHUNK_SIZE,
                    "has_hybrid={has_hybrid}: forward padded_tokens={padded_tokens} exceeded budget"
                );
                // Verify intermediate MoE activation tensor and per-seq lm_head logits stay far
                // below CUDA's 32-bit element limit (`i32::MAX = 2,147,483,647`).
                let moe_elems = padded_tokens * ZEN7_TOPK * ZEN7_HIDDEN;
                let last_token_logits_elems = fwd.len() * ZEN7_VOCAB;
                assert!(moe_elems <= i32::MAX as usize);
                assert!(last_token_logits_elems <= i32::MAX as usize);
            }
            // The 16 short prompts (16 * 128 = 2048 <= 4096) still batch efficiently together.
            assert!(
                round.iter().any(|fwd| fwd.len() == 16),
                "has_hybrid={has_hybrid}: 16 short 128-token prompts should pack into one forward"
            );

            // Full tiling must still cover every sequence completely.
            let all_fwds = prefill_forwards(
                &spans,
                Some(DEFAULT_PAGED_PREFILL_CHUNK_SIZE),
                32,
                has_hybrid,
            );
            let mut progress = vec![0usize; spans.len()];
            for fwd in &all_fwds {
                let max_len = fwd.iter().map(|c| c.end - c.start).max().unwrap_or(0);
                assert!(fwd.len() * max_len <= DEFAULT_PAGED_PREFILL_CHUNK_SIZE);
                for c in fwd {
                    assert_eq!(c.start, progress[c.seq]);
                    progress[c.seq] = c.end;
                }
            }
            let expected: Vec<usize> = spans.iter().map(|s| s.1).collect();
            assert_eq!(progress, expected);
        }
    }

    #[test]
    fn recurrent_prefix_scope_isolates_model_adapter_quant_and_salt() {
        use crate::paged_attention::{CacheConfig, PagedCacheType};
        use crate::pipeline::{
            AdapterKind, GeneralMetadata, Modalities, ModelKind, QuantizationKind,
        };
        use hanzo_ml::DType;

        let make_meta = |kind: ModelKind, cache_type: PagedCacheType| GeneralMetadata {
            max_seq_len: 32768,
            llg_factory: None,
            no_kv_cache: false,
            no_prefix_cache: false,
            num_hidden_layers: 40,
            eos_tok: vec![1],
            kind,
            is_xlora: false,
            activation_dtype: DType::BF16,
            sliding_window: None,
            cache_config: Some(CacheConfig {
                block_size: 32,
                num_gpu_blocks: 256,
                cache_type,
            }),
            cache_engine: None,
            model_metadata: None,
            modalities: Modalities {
                input: vec![],
                output: vec![],
            },
            qsa_sliding_capable: false,
        };

        let base_meta = make_meta(
            ModelKind::GgufQuantized {
                quant: QuantizationKind::Gguf,
            },
            PagedCacheType::F8E4M3,
        );
        let s_base =
            super::recurrent_prefix_scope_from_parts("zen6-35b", &base_meta, Some("tenant-1"));
        let s_same =
            super::recurrent_prefix_scope_from_parts("zen6-35b", &base_meta, Some("tenant-1"));
        assert_eq!(s_base, s_same);

        // Different model name
        let s_model =
            super::recurrent_prefix_scope_from_parts("zen7-27b", &base_meta, Some("tenant-1"));
        assert_ne!(s_base, s_model);

        // Different tenant salt
        let s_salt =
            super::recurrent_prefix_scope_from_parts("zen6-35b", &base_meta, Some("tenant-2"));
        assert_ne!(s_base, s_salt);

        // Different KV cache quantization
        let bf16_meta = make_meta(
            ModelKind::GgufQuantized {
                quant: QuantizationKind::Gguf,
            },
            PagedCacheType::Auto,
        );
        let s_kv =
            super::recurrent_prefix_scope_from_parts("zen6-35b", &bf16_meta, Some("tenant-1"));
        assert_ne!(s_base, s_kv);

        // Different LoRA adapter
        let lora_meta = make_meta(
            ModelKind::GgufAdapter {
                adapter: AdapterKind::Lora,
                quant: QuantizationKind::Gguf,
            },
            PagedCacheType::F8E4M3,
        );
        let s_lora =
            super::recurrent_prefix_scope_from_parts("zen6-35b", &lora_meta, Some("tenant-1"));
        assert_ne!(s_base, s_lora);
    }
}

#[cfg(test)]
mod loop_policy_tests {
    use super::{auto_halt_allowed, record_capture_failure, HaltRow};

    const AUTO: HaltRow = HaltRow {
        auto: true,
        prompt: true,
    };
    const FIXED: HaltRow = HaltRow {
        auto: false,
        prompt: true,
    };

    #[test]
    fn a_lone_auto_prompt_in_one_chunk_may_halt() {
        assert!(auto_halt_allowed(&[AUTO], true));
    }

    #[test]
    fn a_fixed_pass_row_is_never_shortened_by_an_auto_halt() {
        // passes=9 batched with passes="auto": a halt clamps every row to the executed count.
        assert!(!auto_halt_allowed(&[AUTO, FIXED], true));
        assert!(!auto_halt_allowed(&[FIXED, AUTO], true));
        assert!(!auto_halt_allowed(&[AUTO, AUTO], true));
        assert!(!auto_halt_allowed(&[FIXED], true));
    }

    #[test]
    fn a_chunked_prefill_never_halts() {
        assert!(!auto_halt_allowed(&[AUTO], false));
    }

    #[test]
    fn decode_never_halts() {
        let decode = HaltRow {
            prompt: false,
            ..AUTO
        };
        assert!(!auto_halt_allowed(&[decode], true));
        assert!(!super::adaptive_halt_allowed(
            &[decode],
            true,
            crate::recurrence::LoopMode::Fixed
        ));
    }

    #[test]
    fn adaptive_mode_allows_lone_prompt_and_lone_decode_halt_only() {
        let decode = HaltRow {
            prompt: false,
            ..AUTO
        };
        assert!(super::adaptive_halt_allowed(
            &[AUTO],
            true,
            crate::recurrence::LoopMode::Adaptive
        ));
        assert!(super::adaptive_halt_allowed(
            &[decode],
            true,
            crate::recurrence::LoopMode::Adaptive
        ));
        // Mixed batches or chunked prefill still never shorten a peer's pass count.
        assert!(!super::adaptive_halt_allowed(
            &[decode, FIXED],
            true,
            crate::recurrence::LoopMode::Adaptive
        ));
        assert!(!super::adaptive_halt_allowed(
            &[AUTO],
            false,
            crate::recurrence::LoopMode::Adaptive
        ));
    }

    /// (shape, passes), standing in for `CudaDecodeGraphKey`.
    type Key = (usize, usize);

    #[test]
    fn a_failed_multi_pass_capture_denies_only_its_key() {
        let mut denied: Vec<Key> = Vec::new();
        let mut disabled = false;
        let mut entries = vec![(1usize, 1usize)];

        let global = record_capture_failure(&mut denied, &mut disabled, &mut entries, (1, 3), 3);

        assert!(!global);
        assert!(!disabled, "graphs stay enabled for every other key");
        assert_eq!(entries, vec![(1, 1)], "cached 1-pass graph survives");
        assert!(denied.contains(&(1, 3)));
        assert!(!denied.contains(&(1, 1)), "the 1-pass key is not denied");

        record_capture_failure(&mut denied, &mut disabled, &mut entries, (1, 3), 3);
        assert_eq!(denied.len(), 1, "a key is denied once");
    }

    #[test]
    fn a_failed_single_pass_capture_disables_graphs() {
        let mut denied: Vec<Key> = Vec::new();
        let mut disabled = false;
        let mut entries = vec![(1usize, 1usize), (2, 1)];

        let global = record_capture_failure(&mut denied, &mut disabled, &mut entries, (3, 1), 1);

        assert!(global && disabled);
        assert!(entries.is_empty());
        assert!(denied.is_empty());
    }
}

#[cfg(test)]
mod loop_trace_tests {
    use super::apply_loop_trace;
    use crate::recurrence::{LapStat, StepLapTrace};
    use crate::sequence::test_sequence;

    fn halted(executed: usize, budget: usize) -> StepLapTrace {
        StepLapTrace {
            passes_requested: budget,
            passes_executed: executed,
            halted_early: true,
            adaptive_mode: false,
            halt_threshold: Some(0.08),
            trained_passes: Some(3),
            laps: vec![
                LapStat::default(),
                LapStat {
                    pass: 1,
                    delta_rms: Some(0.01),
                    cosine_sim: Some(1.0),
                    duration_ms: 1.0,
                },
            ],
        }
    }

    #[test]
    fn telemetry_keeps_mode_budget_depth_laps_and_halt_observation_apart() {
        let mut seq = test_sequence(vec![1, 2, 3], None);
        seq.set_passes(3);
        seq.set_auto_passes(true);
        apply_loop_trace(&mut seq, &halted(2, 3), 3);

        assert_eq!(seq.passes(), 2, "decode runs at the selected depth");
        let group = seq.get_mut_group();
        let t = group.loop_telemetry.as_ref().unwrap();
        assert!(t.auto);
        assert_eq!(
            t.passes_requested, 3,
            "the budget is not the selected depth"
        );
        assert_eq!(t.passes_selected, 2);
        assert_eq!(t.passes_executed, 2);
        assert!(t.halted_early);
        assert_eq!(t.halt_delta_rms, Some(0.01));
    }

    #[test]
    fn mixed_depth_preserves_row_depth_and_reports_batch_peak() {
        let mut one = test_sequence(vec![1, 2], None);
        let mut nine = test_sequence(vec![2, 3], None);
        one.set_passes(1);
        nine.set_passes(9);
        let mut trace = halted(9, 9);
        trace.halted_early = false;
        trace.laps = (0..9)
            .map(|pass| LapStat {
                pass,
                ..Default::default()
            })
            .collect();
        apply_loop_trace(&mut one, &trace, 9);
        apply_loop_trace(&mut nine, &trace, 9);
        let mut single = halted(1, 1);
        single.halted_early = false;
        single.laps.truncate(1);
        apply_loop_trace(&mut one, &single, 1);
        let group = one.get_mut_group();
        let t = group.loop_telemetry.as_ref().unwrap();
        assert_eq!(
            (t.steps, t.avg_passes, t.max_passes_executed),
            (2, Some(1.0), Some(1))
        );
        assert_eq!(t.max_batch_passes_executed, Some(9));
        assert_eq!(t.laps.len(), 1);
        assert_eq!(group.execution_trace.passes_executed, 1);
        let peer = nine.get_mut_group();
        let stats = peer.loop_telemetry.as_ref().unwrap();
        assert_eq!(stats.passes_executed, 9);
        assert_eq!(stats.laps.len(), 9);
    }

    #[test]
    fn fixed_row_does_not_inherit_a_deeper_peers_adaptive_exit() {
        let mut seq = test_sequence(vec![1], None);
        seq.set_passes(1);
        let mut trace = halted(2, 9);
        trace.adaptive_mode = true;
        apply_loop_trace(&mut seq, &trace, 9);
        let group = seq.get_mut_group();
        let t = group.loop_telemetry.as_ref().unwrap();
        assert_eq!(t.loop_mode.as_deref(), Some("fixed"));
        assert_eq!(t.exit_reason.as_deref(), Some("single_pass_default"));
        assert_eq!(t.halt_threshold, None);
        assert!(!t.halted_early);
    }

    #[test]
    fn empty_trace_cannot_narrow_a_live_sequence_to_zero() {
        let mut row = test_sequence(vec![1], None);
        row.set_passes(3);
        row.set_auto_passes(true);
        assert_eq!(apply_loop_trace(&mut row, &halted(0, 3), 3), None);
        assert_eq!(row.passes(), 3);
    }

    #[test]
    fn unexplained_overrun_remains_visible() {
        let mut row = test_sequence(vec![1], None);
        row.set_passes(1);
        let mut trace = halted(2, 2);
        trace.halted_early = false;
        apply_loop_trace(&mut row, &trace, 1);
        let group = row.get_mut_group();
        let t = group.loop_telemetry.as_ref().unwrap();
        assert_eq!((t.passes_requested, t.passes_executed), (1, 2));
        assert_eq!(t.max_passes_executed, Some(2));
    }

    #[test]
    fn a_peer_halt_cannot_raise_this_rows_depth() {
        let mut row = test_sequence(vec![1], None);
        row.set_passes(1);
        row.set_auto_passes(true);
        assert_eq!(apply_loop_trace(&mut row, &halted(2, 9), 9), None);
        assert_eq!(row.passes(), 1);
        let group = row.get_mut_group();
        let t = group.loop_telemetry.as_ref().unwrap();
        assert!(!t.halted_early);
        assert_eq!(t.passes_executed, 1);
    }

    #[test]
    fn a_fixed_request_is_never_narrowed_by_a_trace() {
        let mut seq = test_sequence(vec![1, 2, 3], None);
        seq.set_passes(9);
        apply_loop_trace(&mut seq, &halted(2, 9), 9);
        assert_eq!(seq.passes(), 9);
    }
}

#[cfg(test)]
mod resumable_chunked_prefill_tests {
    use super::*;
    use crate::device_map::DummyDeviceMapper;
    use crate::kv_cache::{
        EitherCache, HybridCache, HybridCacheConfig, HybridLayerType, NormalCache,
        RecurrentLayerConfig,
    };
    use crate::paged_attention::{AttentionBackendKind, KVCacheManager};
    use crate::pipeline::inputs_processor::text_models_inputs_processor::{
        ModelInputs, PagedAttentionMeta,
    };
    use crate::prefix_cacher::PrefixCacheManagerV2;
    use crate::sampler::{Logprobs, Sampler};
    use crate::sequence::{SeqStepType, SequenceGroup, SequenceRecognizer, SequenceState};
    use hanzo_ml::{DType, Device, Tensor};
    use rand::SeedableRng;
    use std::sync::{Arc, Mutex};

    fn make_seq(id: usize, tokens: Vec<u32>, block_size: usize) -> Sequence {
        let (tx, _rx) = tokio::sync::mpsc::channel(1);
        let sampler =
            Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![]).unwrap();
        let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
            1, false, true, None,
        )));
        Sequence::new_waiting(
            tokens,
            "prompt".to_string(),
            id,
            id as u128,
            1,
            tx,
            sampler,
            vec![],
            vec![],
            None,
            false,
            false,
            group,
            0,
            0,
            SequenceRecognizer::None,
            None,
            None,
            None,
            None,
            None,
            Some(block_size),
            None,
            None,
            SeqStepType::PromptAndDecode,
            None,
            None,
            None,
            false,
            vec![],
        )
    }

    #[derive(Debug, Clone)]
    struct RecordedForward {
        input_len: usize,
        seqlen_offsets: Vec<usize>,
        slot_mapping: Vec<i64>,
        is_first_prompt_chunk: bool,
        num_cached_tokens: Option<Vec<usize>>,
    }

    struct MockChunkedPipeline {
        chunk_size: usize,
        hybrid: bool,
        cache: EitherCache,
        metadata: Arc<GeneralMetadata>,
        mapper: DummyDeviceMapper,
        recorded: Arc<Mutex<Vec<RecordedForward>>>,
        sampled_tokens: Arc<Mutex<Vec<(usize, u32)>>>,
    }

    impl MockChunkedPipeline {
        fn new(chunk_size: usize, hybrid: bool) -> Self {
            let cache = if hybrid {
                let hc = HybridCache::new(
                    HybridCacheConfig::uniform(
                        vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                        512,
                        RecurrentLayerConfig {
                            conv_dim: 4,
                            conv_width: 2,
                            state_dims: vec![1, 2, 2],
                            conv_dtype: DType::F32,
                            state_dtype: DType::F32,
                        },
                    ),
                    &Device::Cpu,
                )
                .expect("build mock hybrid cache");
                EitherCache::Hybrid(Arc::new(std::sync::Mutex::new(hc)))
            } else {
                EitherCache::Normal(NormalCache::new_sliding(1, 32, None))
            };
            Self {
                chunk_size,
                hybrid,
                cache,
                metadata: Arc::new(GeneralMetadata {
                    max_seq_len: 32768,
                    llg_factory: None,
                    no_kv_cache: false,
                    no_prefix_cache: false,
                    num_hidden_layers: 1,
                    eos_tok: vec![2],
                    kind: ModelKind::Normal,
                    is_xlora: false,
                    activation_dtype: DType::F32,
                    sliding_window: None,
                    cache_config: None,
                    cache_engine: None,
                    model_metadata: None,
                    modalities: Modalities {
                        input: vec![SupportedModality::Text],
                        output: vec![SupportedModality::Text],
                    },
                    qsa_sliding_capable: false,
                }),
                mapper: DummyDeviceMapper {
                    nm_device: Device::Cpu,
                },
                recorded: Arc::new(Mutex::new(Vec::new())),
                sampled_tokens: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl PreProcessingMixin for MockChunkedPipeline {
        fn get_chat_template(&self) -> Option<Arc<ChatTemplate>> {
            None
        }
        fn get_input_processor_config(&self) -> Option<Arc<dyn Any>> {
            None
        }
    }

    impl IsqPipelineMixin for MockChunkedPipeline {
        fn re_isq_model(&mut self, _dtype: IsqType) -> Result<()> {
            Ok(())
        }
    }

    impl CacheManagerMixin for MockChunkedPipeline {
        fn clone_in_cache(&self, _seqs: &mut [&mut Sequence]) {}
        fn clone_out_cache(&self, _seqs: &mut [&mut Sequence]) {}
        fn set_none_cache(
            &self,
            _seqs: &mut [&mut Sequence],
            _reset_non_granular: bool,
            _modify_draft_cache: bool,
            _load_preallocated_cache: bool,
        ) {
        }
        fn cache(&self) -> &EitherCache {
            &self.cache
        }
        fn has_hybrid_cache(&self) -> bool {
            self.hybrid
        }
    }

    impl MetadataMixin for MockChunkedPipeline {
        fn device(&self) -> Device {
            Device::Cpu
        }
        fn tokenizer(&self) -> Option<Arc<Tokenizer>> {
            None
        }
        fn name(&self) -> String {
            "mock-chunked".to_string()
        }
        fn reset_non_granular_state(&self) {}
        fn get_metadata(&self) -> Arc<GeneralMetadata> {
            self.metadata.clone()
        }
        fn device_mapper(&self) -> Option<&dyn DeviceMapper> {
            Some(&self.mapper)
        }
    }

    impl AnyMoePipelineMixin for MockChunkedPipeline {}

    #[async_trait::async_trait]
    impl Pipeline for MockChunkedPipeline {
        fn forward_inputs(
            &mut self,
            inputs: Box<dyn Any>,
            _return_raw_logits: bool,
        ) -> Result<ForwardInputsResult, hanzo_ml::Error> {
            let model_inputs = *inputs
                .downcast::<ModelInputs>()
                .expect("expected TextInputsProcessor ModelInputs");
            let (batch, seq_len) = model_inputs.input_ids.dims2()?;
            let pa = model_inputs
                .paged_attn_meta
                .as_ref()
                .expect("expected paged_attn_meta");
            let slot_tensor = pa
                .slot_mappings
                .get(&Device::Cpu.location())
                .expect("missing cpu slot_mapping");
            let slot_mapping = slot_tensor.flatten_all()?.to_vec1::<i64>()?;
            if self.hybrid {
                // Mirror GDN/Mamba advancing each bound slot's recurrent seqlen_offset.
                let mut hc = self.cache.hybrid();
                if let Some(slots) = hc.state_indices_host().map(|s| s.to_vec()) {
                    for (row, &slot) in slots.iter().enumerate() {
                        let start = model_inputs.seqlen_offsets[row];
                        for layer in hc.caches.iter_mut() {
                            if let HybridLayerCache::Recurrent(pool) = layer {
                                pool.set_seqlen_offset(slot as usize, start + seq_len);
                            }
                        }
                    }
                }
            }
            self.recorded.lock().unwrap().push(RecordedForward {
                input_len: seq_len,
                seqlen_offsets: model_inputs.seqlen_offsets.clone(),
                slot_mapping,
                is_first_prompt_chunk: pa.is_first_prompt_chunk,
                num_cached_tokens: pa.num_cached_tokens.clone(),
            });
            let logits = Tensor::zeros((batch, 1, 8), DType::F32, &Device::Cpu)?;
            Ok(ForwardInputsResult::CausalGeneration { logits })
        }

        fn paged_prefill_chunk_size(&self) -> usize {
            self.chunk_size
        }

        async fn sample_causal_gen(
            &self,
            seqs: &mut [&mut Sequence],
            _logits: Vec<Tensor>,
            _prefix_cacher: &mut PrefixCacheManagerV2,
            _disable_eos_stop: bool,
            _rng: Arc<std::sync::Mutex<Isaac64Rng>>,
        ) -> Result<(), hanzo_ml::Error> {
            for seq in seqs.iter_mut() {
                let tok = 42u32;
                seq.add_token(
                    Logprobs {
                        token: tok,
                        logprob: 0.0,
                        bytes: None,
                        top_logprobs: None,
                    },
                    b"ok".to_vec(),
                    &None,
                );
                self.sampled_tokens.lock().unwrap().push((*seq.id(), tok));
            }
            Ok(())
        }

        fn category(&self) -> ModelCategory {
            ModelCategory::Text
        }
    }

    #[tokio::test]
    async fn paged_step_resumable_multi_chunk_prefill_yields_and_emits_on_final_chunk() {
        const PROMPT_LEN: usize = 10_000;
        const CHUNK_SIZE: usize = 4096;
        const BLOCK_SIZE: usize = 32;

        let mut pipeline = MockChunkedPipeline::new(CHUNK_SIZE, false);
        let kv_mgr = Arc::new(tokio::sync::Mutex::new(KVCacheManager::new(
            512,
            BLOCK_SIZE,
            true,
            vec![0],
        )));
        let tokens: Vec<u32> = (100..100 + PROMPT_LEN as u32).collect();
        let mut seq = make_seq(1, tokens, BLOCK_SIZE);
        seq.set_state(SequenceState::RunningPrompt);
        let seq_id = *seq.id();
        {
            let mut mgr = kv_mgr.lock().await;
            mgr.allocate_slots(seq_id, PROMPT_LEN, &[])
                .expect("allocate full prompt blocks");
        }
        let expected_full_slots = kv_mgr
            .lock()
            .await
            .get_slot_mapping(seq_id, 0, PROMPT_LEN)
            .expect("full slot mapping");

        let mut prefix_cacher = PrefixCacheManagerV2::new(16, false, true);
        let rng = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(0)));
        let make_meta = || CacheBackendMetadata::PagedAttention {
            metadata: PagedAttentionMeta {
                sliding_window: None,
                block_size: BLOCK_SIZE,
                attention_backend: AttentionBackendKind::Standard,
                kv_cache_manager: kv_mgr.clone(),
            },
        };

        // Step 1: chunk 0..4096, yields without sampling.
        pipeline
            .step(
                &mut [&mut seq],
                true,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .expect("chunk 1 succeeds");
        assert_eq!(pipeline.recorded.lock().unwrap().len(), 1);
        assert_eq!(seq.prefill_chunk_offset(), 4096);
        assert!(seq.prefill_started());
        assert!(seq.is_prefill_in_progress());
        assert_eq!(seq.prefix_cache_len(), 0);
        assert_eq!(seq.get_toks().len(), PROMPT_LEN);
        assert!(pipeline.sampled_tokens.lock().unwrap().is_empty());

        // Step 2: chunk 4096..8192, yields without sampling.
        pipeline
            .step(
                &mut [&mut seq],
                true,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .expect("chunk 2 succeeds");
        assert_eq!(pipeline.recorded.lock().unwrap().len(), 2);
        assert_eq!(seq.prefill_chunk_offset(), 8192);
        assert!(seq.is_prefill_in_progress());
        assert_eq!(seq.prefix_cache_len(), 0);
        assert_eq!(seq.get_toks().len(), PROMPT_LEN);
        assert!(pipeline.sampled_tokens.lock().unwrap().is_empty());

        // Step 3: final chunk 8192..10000, emits first generated token.
        pipeline
            .step(
                &mut [&mut seq],
                true,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .expect("chunk 3 succeeds");
        let recorded = pipeline.recorded.lock().unwrap().clone();
        assert_eq!(recorded.len(), 3);
        assert_eq!(seq.prefill_chunk_offset(), PROMPT_LEN);
        assert!(!seq.is_prefill_in_progress());
        assert_eq!(seq.prefix_cache_len(), 0);
        assert_eq!(seq.get_toks().len(), PROMPT_LEN + 1);
        assert_eq!(*pipeline.sampled_tokens.lock().unwrap(), vec![(seq_id, 42)]);

        // Verify per-chunk offsets, first-chunk flag, cached-token counts, and exact KV slots.
        assert_eq!(recorded[0].input_len, 4096);
        assert_eq!(recorded[0].seqlen_offsets, vec![0]);
        assert!(recorded[0].is_first_prompt_chunk);
        assert_eq!(recorded[0].num_cached_tokens, None);

        assert_eq!(recorded[1].input_len, 4096);
        assert_eq!(recorded[1].seqlen_offsets, vec![4096]);
        assert!(!recorded[1].is_first_prompt_chunk);
        assert_eq!(recorded[1].num_cached_tokens, Some(vec![4096]));

        assert_eq!(recorded[2].input_len, 1808);
        assert_eq!(recorded[2].seqlen_offsets, vec![8192]);
        assert!(!recorded[2].is_first_prompt_chunk);
        assert_eq!(recorded[2].num_cached_tokens, Some(vec![8192]));

        let all_slots: Vec<i64> = recorded
            .iter()
            .flat_map(|r| r.slot_mapping.iter().copied())
            .collect();
        assert_eq!(
            all_slots, expected_full_slots,
            "yielded chunked prefill must write the exact same physical KV slots as single-pass prefill"
        );
    }

    #[tokio::test]
    async fn paged_step_multi_chunk_preserves_prefix_hit_and_hybrid_snapshot_target() {
        const PROMPT_LEN: usize = 200;
        const PREFIX_HIT: usize = 64;
        const SNAPSHOT_TARGET: usize = 128;
        const BLOCK_SIZE: usize = 32;

        // Hybrid model splits at snapshot_target (128) and aligned boundary (192) across yielded steps.
        let mut pipeline = MockChunkedPipeline::new(4096, true);
        let slot_b = pipeline
            .cache
            .hybrid()
            .allocate_seq()
            .expect("allocate hybrid recurrent slot for B");
        let slot_a = pipeline
            .cache
            .hybrid()
            .allocate_seq()
            .expect("allocate hybrid recurrent slot for A");
        // Seed slot_b at PREFIX_HIT (as restore_recurrent_state does before chunk 1).
        for layer in pipeline.cache.hybrid().caches.iter_mut() {
            if let HybridLayerCache::Recurrent(pool) = layer {
                pool.set_seqlen_offset(slot_b, PREFIX_HIT);
                pool.set_seqlen_offset(slot_a, 10);
            }
        }
        let kv_mgr = Arc::new(tokio::sync::Mutex::new(KVCacheManager::new(
            64,
            BLOCK_SIZE,
            true,
            vec![0],
        )));
        let tokens: Vec<u32> = (1..=PROMPT_LEN as u32).collect();
        let mut seq = make_seq(1, tokens.clone(), BLOCK_SIZE);
        seq.set_state(SequenceState::RunningPrompt);
        seq.set_recurrent_state_idx(Some(slot_b));
        seq.set_prefix_cache_len(PREFIX_HIT);
        seq.set_prefill_chunk_offset(PREFIX_HIT);
        seq.set_recurrent_snapshot_target(Some(SNAPSHOT_TARGET));
        let seq_id = *seq.id();
        {
            let mut mgr = kv_mgr.lock().await;
            mgr.allocate_slots(seq_id, PROMPT_LEN, &[])
                .expect("allocate prompt blocks");
        }

        // Prepare an active decode sequence A on its own recurrent slot_a to interleave between B's chunks.
        let mut seq_a = make_seq(2, (1000..1011u32).collect(), BLOCK_SIZE);
        seq_a.set_state(SequenceState::RunningCompletion);
        seq_a.set_recurrent_state_idx(Some(slot_a));
        let seq_a_id = *seq_a.id();
        {
            let mut mgr = kv_mgr.lock().await;
            mgr.allocate_slots(seq_a_id, 16, &[])
                .expect("allocate decode blocks for A");
        }

        let mut prefix_cacher = PrefixCacheManagerV2::new(16, false, true);
        let rng = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(0)));
        let make_meta = || CacheBackendMetadata::PagedAttention {
            metadata: PagedAttentionMeta {
                sliding_window: None,
                block_size: BLOCK_SIZE,
                attention_backend: AttentionBackendKind::Standard,
                kv_cache_manager: kv_mgr.clone(),
            },
        };

        // Step 1: 64..128 (hits snapshot_target=128 and clears it; preserves prefix_cache_len=64).
        pipeline
            .step(
                &mut [&mut seq],
                true,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .unwrap();
        assert_eq!(seq.prefill_chunk_offset(), 128);
        assert_eq!(seq.recurrent_snapshot_target(), None);
        assert_eq!(seq.prefix_cache_len(), PREFIX_HIT);
        assert!(seq.is_prefill_in_progress());
        assert!(pipeline.sampled_tokens.lock().unwrap().is_empty());
        assert_eq!(pipeline.cache.hybrid().recurrent_offset(slot_b), Some(128));

        // Interleave a decode step for sequence A on slot_a: must NOT disturb slot_b (128)!
        pipeline
            .step(
                &mut [&mut seq_a],
                false,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .unwrap();
        assert_eq!(pipeline.cache.hybrid().recurrent_offset(slot_a), Some(11));
        assert_eq!(
            pipeline.cache.hybrid().recurrent_offset(slot_b),
            Some(128),
            "interleaved decode on slot_a must preserve slot_b recurrent state bit-identically"
        );

        // Step 2: 128..192 (hits aligned block boundary 192).
        pipeline
            .step(
                &mut [&mut seq],
                true,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .unwrap();
        assert_eq!(seq.prefill_chunk_offset(), 192);
        assert_eq!(seq.prefix_cache_len(), PREFIX_HIT);
        assert!(seq.is_prefill_in_progress());
        // Only seq_a's interleaved decode emitted a token; B has still emitted none on chunk 2.
        assert_eq!(
            *pipeline.sampled_tokens.lock().unwrap(),
            vec![(seq_a_id, 42)]
        );

        // Step 3: 192..200 (final chunk -> emits token, prefix_cache_len still 64 for Usage).
        pipeline
            .step(
                &mut [&mut seq],
                true,
                false,
                &mut prefix_cacher,
                false,
                rng.clone(),
                make_meta(),
            )
            .await
            .unwrap();
        assert_eq!(seq.prefill_chunk_offset(), PROMPT_LEN);
        assert!(!seq.is_prefill_in_progress());
        assert_eq!(seq.prefix_cache_len(), PREFIX_HIT);
        assert_eq!(pipeline.sampled_tokens.lock().unwrap().len(), 2); // 1 for seq_a decode + 1 for seq final chunk
        assert_eq!(
            pipeline.cache.hybrid().recurrent_offset(slot_b),
            Some(PROMPT_LEN)
        );
        // Verify recurrent snapshots were captured at both 128 (4 blocks) and 192 (6 blocks).
        let hashes = crate::paged_attention::block_hash::compute_block_hashes(
            &tokens,
            BLOCK_SIZE,
            seq.mm_features(),
            &seq.prefix_hash_keys(),
        );
        let scope = recurrent_prefix_scope(&pipeline, &seq);
        assert_eq!(
            prefix_cacher
                .get_longest_paged_recurrent_prefix(&scope, &hashes[..6])
                .map(|(n, _)| n),
            Some(6),
            "recurrent snapshot at aligned boundary 192 (6 blocks) must be captured"
        );
        assert_eq!(
            prefix_cacher
                .get_longest_paged_recurrent_prefix(&scope, &hashes[..4])
                .map(|(n, _)| n),
            Some(4),
            "recurrent snapshot at demand target 128 (4 blocks) must be captured"
        );

        let recorded = pipeline.recorded.lock().unwrap();
        assert_eq!(
            recorded
                .iter()
                .map(|r| (r.seqlen_offsets[0], r.input_len, r.is_first_prompt_chunk))
                .collect::<Vec<_>>(),
            vec![
                (64, 64, false),  // B chunk 1 (64..128)
                (10, 1, false),   // A interleaved decode
                (128, 64, false), // B chunk 2 (128..192)
                (192, 8, false),  // B chunk 3 (192..200)
            ]
        );
    }

    #[test]
    fn prefill_chunk_size_env_and_override_precedence() {
        static LOCK: Mutex<()> = Mutex::new(());
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());

        set_paged_prefill_chunk_size(None);
        std::env::remove_var("ENGINE_PREFILL_CHUNK_SIZE");
        std::env::remove_var("HANZO_PREFILL_CHUNK_SIZE");
        assert_eq!(
            resolve_paged_prefill_chunk_size(),
            DEFAULT_PAGED_PREFILL_CHUNK_SIZE
        );

        std::env::set_var("HANZO_PREFILL_CHUNK_SIZE", "2048");
        assert_eq!(resolve_paged_prefill_chunk_size(), 2048);

        std::env::set_var("ENGINE_PREFILL_CHUNK_SIZE", "1024");
        assert_eq!(resolve_paged_prefill_chunk_size(), 1024);

        set_paged_prefill_chunk_size(Some(512));
        assert_eq!(resolve_paged_prefill_chunk_size(), 512);

        set_paged_prefill_chunk_size(None);
        std::env::remove_var("ENGINE_PREFILL_CHUNK_SIZE");
        std::env::remove_var("HANZO_PREFILL_CHUNK_SIZE");
        assert_eq!(
            resolve_paged_prefill_chunk_size(),
            DEFAULT_PAGED_PREFILL_CHUNK_SIZE
        );
    }
}
