use crate::{
    diffusion_models::animation::AnimationGenerationParams,
    pipeline::{DiffusionGenerationParams, KvCache},
    response::CompletionChoice,
    tools::ToolCallingMatcher,
    CompletionChunkChoice, CompletionChunkResponse, CompletionResponse, ImageChoice,
    ImageGenerationResponse, ImageGenerationResponseFormat,
};
use crate::{
    get_mut_arcmutex, get_mut_group,
    paged_attention::block_hash::{salt_keys, ExtraHashKey, MultiModalFeature},
    pipeline::{text_models_inputs_processor::PagedAttentionMeta, LayerCaches},
    reasoning_parsers::{ReasoningMode, ReasoningParser},
    response::{ChatCompletionChunkResponse, Choice, ChunkChoice, Response, SYSTEM_FINGERPRINT},
    sampler::{Logprobs, Sampler},
    AudioInput, ChatCompletionResponse, Usage, VideoInput,
};
use hanzo_ml::Tensor;
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;
use std::{
    collections::VecDeque,
    fmt::Display,
    hash::{DefaultHasher, Hash, Hasher},
    path::PathBuf,
    sync::{Arc, RwLock},
    time::{Instant, SystemTime, UNIX_EPOCH},
};
use tokio::sync::{
    mpsc::{error::SendError, Sender},
    Mutex, MutexGuard,
};

pub type SeqPreallocatedCache = Vec<Option<(Tensor, Tensor)>>;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum StopReason {
    Eos,
    StopTok(u32),
    Length(usize),
    ModelLength(usize),
    StopString {
        stop_string_idx: usize,
        completion_bytes_pos: usize,
    },
    Canceled,
    GeneratedImage,
    GeneratedSpeech,
    GeneratedFrames,
    GeneratedTranscription,
    ToolCalls,
}

impl Display for StopReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StopReason::Eos => write!(f, "stop"),
            StopReason::Length(_) | StopReason::ModelLength(_) => write!(f, "length"),
            StopReason::StopTok(_) | StopReason::StopString { .. } => write!(f, "stop"),
            StopReason::Canceled => write!(f, "canceled"),
            StopReason::GeneratedImage => write!(f, "generated_image"),
            StopReason::GeneratedSpeech => write!(f, "generated_speech"),
            StopReason::GeneratedFrames => write!(f, "generated_frames"),
            StopReason::GeneratedTranscription => write!(f, "generated_transcription"),
            StopReason::ToolCalls => write!(f, "tool_calls"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum SequenceState {
    Done(StopReason),
    RunningPrompt,
    RunningCompletion,
    Waiting,
    Error,
    RunningPrefillPrompt,
    // For PagedAttention:
    FinishedAborted,
    FinishedIgnored,
    Swapped,
}

pub enum SequenceRecognizer {
    Llguidance(Box<llguidance::Matcher>),
    None,
}

#[derive(Clone, Copy)]
pub enum SeqStepType {
    PromptAndDecode,
    OneShot,
}

pub struct SequenceImages {
    images: Vec<image::DynamicImage>,
    hashes: Vec<u64>,
}

#[derive(Clone)]
pub struct SequenceAudios {
    audios: Vec<AudioInput>,
    hashes: Vec<u64>,
}

impl SequenceAudios {
    fn new(input_audios: Vec<AudioInput>) -> Self {
        let hashes = input_audios.iter().map(|a| {
            let mut hasher = DefaultHasher::new();
            for s in &a.samples {
                s.to_bits().hash(&mut hasher);
            }
            a.sample_rate.hash(&mut hasher);
            hasher.finish()
        });
        Self {
            hashes: hashes.collect(),
            audios: input_audios,
        }
    }

    fn clone_audios(&self) -> Vec<AudioInput> {
        self.audios.clone()
    }

    fn audios(&self) -> &[AudioInput] {
        &self.audios
    }

    fn audios_mut(&mut self) -> &mut Vec<AudioInput> {
        &mut self.audios
    }

    fn hashes(&self) -> &[u64] {
        &self.hashes
    }

    fn keep_num_audios(&mut self, audios_to_keep: usize) {
        if self.audios.len() > audios_to_keep {
            let start = self.audios.len() - audios_to_keep;
            self.audios = self.audios[start..].to_vec();
            // Do not do this because we need all the hashes later in the prefix cacher.
            // self.hashes = self.hashes[start..].to_vec();
        }
    }
}

impl SequenceImages {
    fn new(input_images: Vec<image::DynamicImage>) -> Self {
        let hashes = input_images.iter().map(|x| {
            let mut hasher = DefaultHasher::new();
            x.as_bytes().hash(&mut hasher);
            hasher.finish()
        });
        Self {
            hashes: hashes.collect(),
            images: input_images,
        }
    }

    fn clone_images(&self) -> Vec<image::DynamicImage> {
        self.images.clone()
    }

    fn images(&self) -> &[image::DynamicImage] {
        &self.images
    }

    fn images_mut(&mut self) -> &mut Vec<image::DynamicImage> {
        &mut self.images
    }

    fn hashes(&self) -> &[u64] {
        &self.hashes
    }

    fn keep_num_images(&mut self, images_to_keep: usize) {
        if self.images.len() > images_to_keep {
            let start = self.images.len() - images_to_keep;
            self.images = self.images[start..].to_vec();
            // Do not do this because we need all the hashes later in the prefix cacher.
            // self.hashes = self.hashes[start..].to_vec();
        }
    }
}

pub struct SequenceVideos {
    videos: Vec<VideoInput>,
    hashes: Vec<u64>,
}

impl SequenceVideos {
    fn new(input_videos: Vec<VideoInput>) -> Self {
        // Store per-frame hashes (not per-video) so they align 1:1 with
        // per-frame token ranges from `find_image_placeholder_ranges`.
        let hashes = input_videos.iter().flat_map(|v| v.frame_hashes()).collect();
        Self {
            videos: input_videos,
            hashes,
        }
    }

    fn clone_videos(&self) -> Vec<VideoInput> {
        self.videos.clone()
    }

    fn videos(&self) -> &[VideoInput] {
        &self.videos
    }

    fn videos_mut(&mut self) -> &mut Vec<VideoInput> {
        &mut self.videos
    }

    fn hashes(&self) -> &[u64] {
        &self.hashes
    }

    fn keep_num_videos(&mut self, videos_to_keep: usize) {
        if self.videos.len() > videos_to_keep {
            let start = self.videos.len() - videos_to_keep;
            self.videos = self.videos[start..].to_vec();
        }
    }
}

// Holds all multimodal (vision/diffusion) data for a Sequence.
pub struct MultimodalData {
    pub input_images: Option<SequenceImages>,
    pub input_audios: Option<SequenceAudios>,
    pub input_videos: Option<SequenceVideos>,
    pub cached_pixel_values: Option<Tensor>,
    pub cached_img_thw: Option<Tensor>,
    pub cached_vid_thw: Option<Tensor>,
    /// Complete image grid THW covering ALL images in the sequence (including prefix-cached ones).
    /// Used by Qwen VL models for MRoPE position computation in `get_rope_index`.
    /// Unlike `cached_img_thw`, this is never cleared by `keep_num_images`.
    pub rope_img_grid_thw: Option<Tensor>,
    /// Complete video grid THW covering ALL videos in the sequence (including prefix-cached ones).
    pub rope_vid_grid_thw: Option<Tensor>,
    pub has_changed_prompt: bool,
    pub image_gen_response_format: Option<ImageGenerationResponseFormat>,
    pub diffusion_params: Option<DiffusionGenerationParams>,
    pub animation_params: Option<AnimationGenerationParams>,
    /// Teacher-forced output language for ASR transcription; `None` auto-detects.
    pub asr_language: Option<String>,
    pub image_gen_save_file: Option<PathBuf>,
    /// Per-item multimodal feature positions for prefix caching block hashing.
    /// Each entry records which token range a multimodal item (image/audio) occupies,
    /// so that only blocks overlapping with that item include its content hash.
    /// Set once during the first `process_inputs()` call and never modified thereafter.
    mm_features: Vec<MultiModalFeature>,
}

impl MultimodalData {
    pub fn new(
        input_images: Option<Vec<image::DynamicImage>>,
        input_audios: Option<Vec<AudioInput>>,
        input_videos: Option<Vec<VideoInput>>,
        image_gen_response_format: Option<ImageGenerationResponseFormat>,
        diffusion_params: Option<DiffusionGenerationParams>,
        image_gen_save_file: Option<PathBuf>,
    ) -> Self {
        MultimodalData {
            input_images: input_images.map(SequenceImages::new),
            input_audios: input_audios.map(SequenceAudios::new),
            input_videos: input_videos.map(SequenceVideos::new),
            cached_pixel_values: None,
            cached_img_thw: None,
            cached_vid_thw: None,
            rope_img_grid_thw: None,
            rope_vid_grid_thw: None,
            has_changed_prompt: false,
            image_gen_response_format,
            diffusion_params,
            animation_params: None,
            asr_language: None,
            image_gen_save_file,
            mm_features: Vec::new(),
        }
    }

    pub fn take_images(&mut self) -> Option<Vec<image::DynamicImage>> {
        if self.has_changed_prompt {
            if let Some(input_images) = self.input_images.as_mut() {
                let mut images = Vec::new();
                std::mem::swap(&mut images, input_images.images_mut());
                Some(images)
            } else {
                None
            }
        } else {
            self.input_images.as_ref().map(|imgs| imgs.clone_images())
        }
    }

    pub fn clone_images(&self) -> Option<Vec<image::DynamicImage>> {
        self.input_images.as_ref().map(|imgs| imgs.clone_images())
    }

    pub fn images(&self) -> Option<&[image::DynamicImage]> {
        self.input_images.as_ref().map(|imgs| imgs.images())
    }

    pub fn image_hashes(&self) -> Option<&[u64]> {
        self.input_images.as_ref().map(|imgs| imgs.hashes())
    }

    pub fn has_images(&self) -> bool {
        self.input_images
            .as_ref()
            .is_some_and(|imgs| !imgs.images().is_empty())
    }

    pub fn take_audios(&mut self) -> Option<Vec<AudioInput>> {
        if self.has_changed_prompt {
            if let Some(input_audios) = self.input_audios.as_mut() {
                let mut audios = Vec::new();
                std::mem::swap(&mut audios, input_audios.audios_mut());
                Some(audios)
            } else {
                None
            }
        } else {
            self.input_audios.as_ref().map(|imgs| imgs.clone_audios())
        }
    }

    pub fn clone_audios(&self) -> Option<Vec<AudioInput>> {
        self.input_audios.as_ref().map(|a| a.clone_audios())
    }

    pub fn audios(&self) -> Option<&[AudioInput]> {
        self.input_audios.as_ref().map(|a| a.audios())
    }

    pub fn audio_hashes(&self) -> Option<&[u64]> {
        self.input_audios.as_ref().map(|a| a.hashes())
    }

    pub fn has_audios(&self) -> bool {
        self.input_audios
            .as_ref()
            .is_some_and(|a| !a.audios().is_empty())
    }

    pub fn keep_num_audios(&mut self, audios_to_keep: usize) {
        if let Some(auds) = self.input_audios.as_mut() {
            auds.keep_num_audios(audios_to_keep)
        }
    }

    pub fn take_videos(&mut self) -> Option<Vec<VideoInput>> {
        if self.has_changed_prompt {
            if let Some(input_videos) = self.input_videos.as_mut() {
                let mut videos = Vec::new();
                std::mem::swap(&mut videos, input_videos.videos_mut());
                Some(videos)
            } else {
                None
            }
        } else {
            self.input_videos.as_ref().map(|v| v.clone_videos())
        }
    }

    pub fn clone_videos(&self) -> Option<Vec<VideoInput>> {
        self.input_videos.as_ref().map(|v| v.clone_videos())
    }

    pub fn videos(&self) -> Option<&[VideoInput]> {
        self.input_videos.as_ref().map(|v| v.videos())
    }

    pub fn video_hashes(&self) -> Option<&[u64]> {
        self.input_videos.as_ref().map(|v| v.hashes())
    }

    pub fn has_videos(&self) -> bool {
        self.input_videos
            .as_ref()
            .is_some_and(|v| !v.videos().is_empty())
    }

    pub fn keep_num_videos(&mut self, videos_to_keep: usize) {
        if let Some(vids) = self.input_videos.as_mut() {
            vids.keep_num_videos(videos_to_keep)
        }
    }

    pub fn keep_num_images(&mut self, images_to_keep: usize) {
        if let Some(imgs) = self.input_images.as_mut() {
            imgs.keep_num_images(images_to_keep);
        }
        // Invalidate preprocessed pixel value cache, the trimmed image set
        // no longer matches the cached tensor dimensions (used by Qwen VL models).
        self.cached_pixel_values = None;
        self.cached_img_thw = None;
        self.cached_vid_thw = None;
    }

    pub fn image_gen_response_format(&self) -> Option<ImageGenerationResponseFormat> {
        self.image_gen_response_format
    }

    pub fn image_gen_save_file(&self) -> Option<&PathBuf> {
        self.image_gen_save_file.as_ref()
    }

    pub fn diffusion_params(&self) -> Option<DiffusionGenerationParams> {
        self.diffusion_params.clone()
    }

    pub fn animation_params(&self) -> Option<AnimationGenerationParams> {
        self.animation_params
    }

    pub fn asr_language(&self) -> Option<&str> {
        self.asr_language.as_deref()
    }

    /// Per-item multimodal feature positions for prefix caching block hashing.
    pub fn mm_features(&self) -> &[MultiModalFeature] {
        &self.mm_features
    }

    /// Set per-item multimodal feature positions. Should be called once during the
    /// first `process_inputs()` call when all images/audios are available.
    pub fn set_mm_features(&mut self, features: Vec<MultiModalFeature>) {
        self.mm_features = features;
    }
}

/// Scan a token sequence for contiguous runs of a placeholder token ID.
/// Returns `(offset, length)` pairs for each run, in order of appearance.
///
/// Used by multimodal model input processors to find where each image's placeholder
/// tokens are in the expanded token sequence, so that `MultiModalFeature` entries
/// can be built for position-aware prefix cache block hashing.
pub fn find_image_placeholder_ranges(tokens: &[u32], placeholder_id: u32) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == placeholder_id {
            let start = i;
            while i < tokens.len() && tokens[i] == placeholder_id {
                i += 1;
            }
            ranges.push((start, i - start));
        } else {
            i += 1;
        }
    }
    ranges
}

/// Scan a token sequence for ranges delimited by start and end token IDs (inclusive).
/// Returns `(offset, length)` pairs for each range found.
///
/// Useful for models like Llama4 that wrap each image in `<|image_start|>...<|image_end|>`.
pub fn find_image_delimited_ranges(
    tokens: &[u32],
    start_id: u32,
    end_id: u32,
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        if tokens[i] == start_id {
            let start = i;
            // Find matching end token
            while i < tokens.len() && tokens[i] != end_id {
                i += 1;
            }
            if i < tokens.len() {
                // Include the end token
                ranges.push((start, i - start + 1));
            }
        }
        i += 1;
    }
    ranges
}

/// Build `MultiModalFeature` entries from placeholder token ranges and image hashes.
///
/// Pairs each contiguous run of placeholder tokens (found by `find_image_placeholder_ranges`)
/// with the corresponding image content hash. If there are more images than placeholder ranges
/// (or vice versa), only the overlapping pairs are included.
pub fn build_mm_features_from_ranges(
    ranges: &[(usize, usize)],
    hashes: &[u64],
    kind: &str,
) -> Vec<MultiModalFeature> {
    ranges
        .iter()
        .zip(hashes.iter())
        .map(|(&(offset, length), hash)| MultiModalFeature {
            identifier: format!("{kind}:{hash}"),
            offset,
            length,
        })
        .collect()
}

/// Think-block accounting for one sequence: the thinking budget and the reasoning-token count.
#[derive(Default)]
struct Thinking {
    /// Most tokens the think block may take before the engine closes it.
    budget: Option<usize>,
    /// The tokens written into the stream to close the block when the budget runs out.
    close: Vec<u32>,
    /// Tokens generated inside the think block so far.
    spent: usize,
    /// Close tokens still to be written, in order.
    forced: VecDeque<u32>,
    /// Whether the sequence has been inside a think block.
    opened: bool,
    /// Generated tokens up to and including the one that first closed the block.
    closed_at: Option<usize>,
    forced_close: bool,
}

/// Length of the longest tail of `text` that is a proper start of `stop`.
fn partial_stop_len(text: &[u8], stop: &[u8]) -> usize {
    (1..stop.len().min(text.len() + 1))
        .rev()
        .find(|&k| text.ends_with(&stop[..k]))
        .unwrap_or(0)
}

pub struct Sequence {
    // Metadata, const
    id: usize,
    prompt_len: usize,
    max_len: Option<usize>,
    timestamp: u128,
    pub(crate) admitted: Instant,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    sampler: Arc<Sampler>,
    stop_tokens: Vec<u32>,
    stop_strings: Vec<String>,
    return_logprobs: bool,
    responder: Sender<Response>,
    response_index: usize,
    creation_time: u64,
    prompt: String,
    sequence_stepping_type: SeqStepType,
    pub(crate) return_raw_logits: bool,
    token_offset: usize,
    eos_tokens: Vec<u32>,

    // Multimodal data (images, diffusion settings, pixel caches)
    pub multimodal: MultimodalData,

    // Completion requests
    suffix: Option<String>,
    prefix: Option<String>,

    // Speculative
    staged_speculative_tokens: Vec<u32>,
    staged_speculative_logits: Option<Tensor>,

    // Prefix caching
    prefill_prompt_toks: Option<Vec<u32>>,
    /// Number of tokens at the start of the prompt that are cached (KV already computed).
    /// These tokens should be skipped during prefill.
    prefix_cache_len: usize,
    /// Number of prompt tokens whose KV/recurrent state has already been computed across
    /// prefix cache hits and prior yielded prefill chunks (`prefix_cache_len..=prompt_len`).
    prefill_chunk_offset: usize,
    /// Whether at least one prefill chunk step has executed for the current admission.
    /// Keeps one-time admission setup (hybrid recurrent-prefix restore, prompt timer start,
    /// single-chunk auto-halt eligibility) on chunk 1 only.
    prefill_started: bool,
    /// Prefix-cache partition of the request; `None` shares with every other unsalted request.
    cache_salt: Option<String>,
    /// Immutable request-pinned Zen7 memory overlay snapshot (captured at admission so concurrent
    /// mounts/unmounts/rollbacks cannot drift a request mid-prefill or mid-decode).
    memory_snapshot: Option<Arc<crate::memory::OverlaySnapshot>>,
    /// Tenant namespace authorization boundary for this request's programmable memory banks.
    memory_scope: crate::memory::RequestMemoryScope,
    /// Passes of a looped model's span this request runs.
    passes: usize,
    /// Whether `passes="auto"` / adaptive convergence halting was requested.
    auto_passes: bool,
    /// Active loop mode (`Fixed` or `Adaptive`) for this sequence.
    loop_mode: crate::recurrence::LoopMode,
    /// Optional validated inference policy pinned to this sequence.
    inference_policy: Option<crate::policy::InferencePolicy>,
    /// Active SwitchLinear MoE LoRA adapter SKU for this request (e.g. `"zen7-coder"`), if any.
    adapter_sku: Option<String>,
    /// Request-scoped latent edit plan pinned to this sequence (`hanzoai/engine#311`).
    latent_edit: Option<Arc<crate::latent_edit::LatentEditPlan>>,
    /// Per-sequence applied-effect recorder for `latent_edit`.
    latent_edit_recorder: Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>,
    /// Optional block-aligned prefix length where a hybrid model's paged prefill should
    /// split and capture a recurrent prefix snapshot (set when a KV prefix cache hit
    /// misses or partially hits the recurrent snapshot cache so subsequent requests reuse it).
    recurrent_snapshot_target: Option<usize>,

    // Cache
    normal_cache: Vec<Option<KvCache>>,
    normal_draft_cache: Vec<Option<KvCache>>,
    scaling_cache: Option<Tensor>,
    cache: LayerCaches,
    draft_cache: LayerCaches,
    xlora_cache: Option<LayerCaches>,
    /// For hybrid models: index into the recurrent state pool
    recurrent_state_idx: Option<usize>,
    /// Per-attention-layer Unlimited QSA Sliding Window state (empty when disabled).
    qsa_sliding: Vec<Option<crate::kv_cache::QsaSlidingLayerState>>,
    zen8_ttt: Vec<Option<crate::kv_cache::Zen8TttLayerState>>,

    // Preallocated KV cache templates, keyed by layer.
    seq_preallocated_cache: Option<SeqPreallocatedCache>,

    // Mutables
    tokens: Vec<u32>,
    logprobs: Vec<Logprobs>,
    cumulative_logprob: f32,
    last_logprob: f32,
    last_completion_bytes_len: usize,
    last_is_done: Option<StopReason>,
    completion_bytes: Vec<u8>,
    stream_idx: usize,
    pub recognizer: SequenceRecognizer,
    scheduling_urgency: usize, // The number of passes since scheduling

    // GPU things
    pub prompt_tok_per_sec: f32,
    pub prompt_timestamp: Option<u128>,
    pub total_prompt_time: Option<u128>,
    pub step_start_instant: Option<Instant>,
    group: Arc<Mutex<SequenceGroup>>,
    state: RwLock<SequenceState>,

    // Tool calls
    pub tools: Option<Arc<ToolCallingMatcher>>,
    /// True when `recognizer` was set by mid-stream tool grammar activation
    /// (as opposed to a user-specified grammar). Used to safely deactivate
    /// the grammar when the tool call body is complete.
    tool_grammar_active: bool,
    /// Tool calls already sent on the stream: the next call's index.
    pub(crate) streamed_calls: usize,
    /// Per-sequence streaming tool/content separation state machine.
    tool_stream: crate::tools::ToolStreamState,

    // Unified reasoning parser (think tags, channel tags, or Harmony)
    reasoning_parser: Option<Box<dyn ReasoningParser>>,
    reasoning_mode: Option<ReasoningMode>,

    /// The request's own RNG when it carried a seed; `None` draws from the engine's shared RNG.
    rng: Option<Arc<std::sync::Mutex<Isaac64Rng>>>,
    /// The seed that RNG started from.
    seed: Option<u64>,
    /// SHA-256 of the request's grammar constraint, when it had one.
    constraint_sha256: Option<String>,
    /// What the request was admitted under, named in its run record.
    run_binding: crate::run_record::RunBinding,
    /// The model's measurements, taken again when the run is recorded: a requantization or an
    /// adapter mounted since admission is in the record beside what the run was admitted under.
    measured: Option<Arc<crate::pipeline::Measured>>,
    /// Decode one token per forward, without the speculative proposer.
    serial: bool,
    thinking: Thinking,
    /// Answer bytes held back from the completion because they could begin a stop string.
    held: Vec<u8>,
}

impl Sequence {
    #[allow(clippy::too_many_arguments)]
    pub fn new_waiting(
        tokens: Vec<u32>,
        prompt: String,
        id: usize,
        timestamp: u128,
        layers: usize,
        responder: Sender<Response>,
        sampler: Sampler,
        stop_tokens: Vec<u32>,
        stop_strings: Vec<String>,
        max_len: Option<usize>,
        return_logprobs: bool,
        is_xlora: bool,
        group: Arc<Mutex<SequenceGroup>>,
        response_index: usize,
        creation_time: u64,
        recognizer: SequenceRecognizer,
        suffix: Option<String>,
        prefix: Option<String>,
        input_images: Option<Vec<image::DynamicImage>>,
        input_audios: Option<Vec<AudioInput>>,
        input_videos: Option<Vec<VideoInput>>,
        // Paged attention
        block_size: Option<usize>,
        //
        tools: Option<Arc<ToolCallingMatcher>>,
        image_gen_response_format: Option<ImageGenerationResponseFormat>,
        sequence_stepping_type: SeqStepType,
        diffusion_params: Option<DiffusionGenerationParams>,
        image_gen_save_file: Option<PathBuf>,
        // Preallocated KV cache templates, keyed by layer.
        seq_preallocated_cache: Option<SeqPreallocatedCache>,
        //
        return_raw_logits: bool,
        eos_tokens: Vec<u32>,
    ) -> Self {
        let prompt_len = tokens.len();
        let _ = block_size; // Block management handled by KVCacheManager
        Self {
            tokens,
            prompt,
            logprobs: Vec::new(),
            prompt_len,
            id,
            timestamp,
            admitted: Instant::now(),
            first_token: None,
            last_token: None,
            state: RwLock::new(SequenceState::Waiting),
            normal_cache: vec![None; layers],
            normal_draft_cache: vec![None; layers],
            cache: vec![None; layers],
            draft_cache: vec![None; layers],
            xlora_cache: if is_xlora {
                Some(vec![None; layers])
            } else {
                None
            },
            recurrent_state_idx: None,
            qsa_sliding: Vec::new(),
            zen8_ttt: Vec::new(),
            seq_preallocated_cache,
            responder,
            sampler: sampler.into(),
            stop_tokens,
            stop_strings,
            max_len,
            return_logprobs,
            prompt_tok_per_sec: 0.,
            prompt_timestamp: None,
            group,
            scaling_cache: None,
            response_index,
            creation_time,
            recognizer,
            prefill_prompt_toks: None,
            prefix_cache_len: 0,
            prefill_chunk_offset: 0,
            prefill_started: false,
            cache_salt: None,
            memory_snapshot: None,
            memory_scope: crate::memory::RequestMemoryScope::none(),
            passes: 1,
            auto_passes: false,
            loop_mode: crate::recurrence::LoopMode::Fixed,
            inference_policy: None,
            adapter_sku: None,
            latent_edit: None,
            latent_edit_recorder: None,
            recurrent_snapshot_target: None,
            suffix,
            prefix,
            cumulative_logprob: 0.,
            completion_bytes: Vec::new(),
            stream_idx: 0,
            last_completion_bytes_len: 0,
            last_logprob: 0.0,
            last_is_done: None,
            staged_speculative_tokens: Vec::new(),
            staged_speculative_logits: None,
            scheduling_urgency: 0,
            // Multimodal data
            multimodal: MultimodalData::new(
                input_images,
                input_audios,
                input_videos,
                image_gen_response_format,
                diffusion_params,
                image_gen_save_file,
            ),
            tools,
            tool_grammar_active: false,
            streamed_calls: 0,
            tool_stream: crate::tools::ToolStreamState::new(),
            sequence_stepping_type,
            return_raw_logits,
            token_offset: 0,
            eos_tokens,
            total_prompt_time: None,
            step_start_instant: None,
            reasoning_parser: None,
            reasoning_mode: None,
            rng: None,
            seed: None,
            constraint_sha256: None,
            run_binding: crate::run_record::RunBinding::default(),
            measured: None,
            serial: false,
            thinking: Thinking::default(),
            held: Vec::new(),
        }
    }

    pub fn add_urgency(mut self) -> Self {
        self.scheduling_urgency += 1;
        self
    }

    pub fn reset_urgency(mut self) -> Self {
        self.scheduling_urgency = 0;
        self
    }

    /// Simple metric: (scheduling urgency) + log2(length)
    /// Takes into account: urgency (scales linear) and length (scales logarithmic)
    /// Scaling urgency is the number of scheduling passes where we have not been scheduled.
    pub fn compute_priority(&self) -> f64 {
        #![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        (self.scheduling_urgency as f64) + (self.len() as f64).log2()
    }

    pub fn prefill_v2_normal(
        mut self,
        cache: Vec<Option<KvCache>>,
        toks: Vec<u32>,
        offset: usize,
    ) -> Self {
        self.normal_cache = cache;
        self.prefill_prompt_toks = Some(toks);
        self.set_state(SequenceState::RunningPrefillPrompt);
        self.token_offset = offset;
        self.prefix_cache_len = offset;
        self.prefill_chunk_offset = offset;
        self
    }

    /// This is the number of tokens. If the KV cache is Some, then it will use that.
    pub fn len(&self) -> usize {
        if let Some(toks) = &self.prefill_prompt_toks {
            return toks.len();
        }
        // Use xlora cache first because of non granular
        if self.xlora_cache.as_ref().is_some_and(|c| c[0].is_some()) {
            self.xlora_cache.as_ref().unwrap()[0]
                .as_ref()
                .unwrap()
                .0
                .dims()[2]
                + 1
        } else if let Some((_, x)) = &self.cache[0] {
            x.dims()[2] + 1
        } else {
            self.tokens.len()
        }
    }

    pub fn id(&self) -> &usize {
        &self.id
    }

    pub fn is_running(&self) -> bool {
        matches!(
            *self.state.read().unwrap(),
            SequenceState::RunningCompletion | SequenceState::RunningPrompt // | SequenceState::RunningPrefillPrompt
        )
    }

    pub fn is_completion(&self) -> bool {
        matches!(
            *self.state.read().unwrap(),
            SequenceState::RunningCompletion
        )
    }

    pub fn is_prompt(&self) -> bool {
        matches!(
            *self.state.read().unwrap(),
            SequenceState::RunningPrompt | SequenceState::RunningPrefillPrompt
        )
    }

    pub fn is_waiting(&self) -> bool {
        matches!(*self.state.read().unwrap(), SequenceState::Waiting)
    }

    /// Whether the schedulers should drop the sequence and free its blocks. An errored sequence has
    /// had its error sent; kept, it would be stepped again forever.
    pub fn is_finished_paged_attn(&self) -> bool {
        matches!(
            *self.state.read().unwrap(),
            SequenceState::FinishedAborted
                | SequenceState::FinishedIgnored
                | SequenceState::Done(_)
                | SequenceState::Error
        )
    }

    pub fn get_toks(&self) -> &[u32] {
        if let Some(toks) = &self.prefill_prompt_toks {
            return toks;
        }
        &self.tokens
    }

    /// Up to `n` tokens before position `pos` of the whole sequence, fewer near its start. These
    /// come from the sequence itself rather than [`get_toks`](Self::get_toks): a prefix-cache hit
    /// prefills only the suffix past the hit, and the tokens before it are still context.
    pub(crate) fn prior(&self, pos: usize, n: usize) -> &[u32] {
        let end = pos.min(self.tokens.len());
        &self.tokens[end.saturating_sub(n)..end]
    }

    pub(crate) fn active_staged_speculative_tokens(&self) -> &[u32] {
        &self.staged_speculative_tokens
    }

    pub(crate) fn active_staged_speculative_len(&self) -> usize {
        self.active_staged_speculative_tokens().len()
    }

    pub(crate) fn set_staged_speculative(&mut self, tokens: Vec<u32>, logits: Option<Tensor>) {
        self.staged_speculative_tokens = tokens;
        self.staged_speculative_logits = logits;
    }

    pub(crate) fn take_staged_speculative_tokens(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.staged_speculative_tokens)
    }

    pub(crate) fn take_staged_speculative_logits(&mut self) -> Option<Tensor> {
        self.staged_speculative_logits.take()
    }

    pub(crate) fn clear_staged_speculative_tokens(&mut self) {
        self.staged_speculative_tokens.clear();
        self.staged_speculative_logits = None;
    }

    pub fn get_initial_prompt(&self) -> &str {
        &self.prompt
    }

    pub fn set_initial_prompt(&mut self, new: String) {
        self.prompt = new;
    }

    pub fn token_offset(&self) -> usize {
        self.token_offset
    }

    /// Get the number of prefix tokens that are cached (KV already computed).
    /// These tokens should be skipped during prefill.
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache_len
    }

    /// Set the number of prefix tokens that are cached.
    pub fn set_prefix_cache_len(&mut self, len: usize) {
        self.prefix_cache_len = len;
    }

    /// Number of prompt tokens whose KV/recurrent state has already been computed
    /// (prefix cache hits plus any prior yielded prefill chunks).
    pub fn prefill_chunk_offset(&self) -> usize {
        self.prefill_chunk_offset
    }

    /// Advance or initialize the prompt prefill cursor (`<= prompt_len`).
    pub fn set_prefill_chunk_offset(&mut self, offset: usize) {
        self.prefill_chunk_offset = offset.min(self.prompt_len);
    }

    /// Whether at least one prefill step has run for the current admission.
    pub fn prefill_started(&self) -> bool {
        self.prefill_started
    }

    /// Mark whether at least one prefill step has run for the current admission.
    pub fn set_prefill_started(&mut self, started: bool) {
        self.prefill_started = started;
    }

    /// True while a paged-attention prompt has yielded mid-prefill and still has
    /// remaining prompt tokens to compute before sampling its first token.
    pub fn is_prefill_in_progress(&self) -> bool {
        self.is_prompt() && self.prefill_started && self.prefill_chunk_offset < self.prompt_len
    }

    /// Number of prompt tokens still remaining to be prefilled.
    pub fn prefill_remaining(&self) -> usize {
        self.prompt_len.saturating_sub(self.prefill_chunk_offset)
    }

    /// Clear resumable chunked-prefill progress (e.g. on preemption back to waiting).
    pub fn reset_prefill_progress(&mut self) {
        self.prefill_chunk_offset = 0;
        self.prefill_started = false;
        self.recurrent_snapshot_target = None;
        self.prefill_prompt_toks = None;
        self.step_start_instant = None;
    }

    /// Block-aligned prefix length requested for hybrid recurrent snapshot capture during prefill.
    pub fn recurrent_snapshot_target(&self) -> Option<usize> {
        self.recurrent_snapshot_target
    }

    /// Record a block-aligned prefix length where hybrid prefill should capture a recurrent snapshot.
    pub fn set_recurrent_snapshot_target(&mut self, len: Option<usize>) {
        self.recurrent_snapshot_target = len;
    }

    pub fn set_cache_salt(&mut self, salt: Option<String>) {
        self.cache_salt = salt;
    }

    pub fn cache_salt(&self) -> Option<&str> {
        self.cache_salt.as_deref()
    }

    pub fn set_memory_snapshot(&mut self, snapshot: Option<Arc<crate::memory::OverlaySnapshot>>) {
        if let Some(ref snap) = snapshot {
            let active_banks: Vec<String> = snap
                .banks
                .iter()
                .filter(|b| self.memory_scope.allows_bank(&b.namespace, &b.bank_id))
                .map(|b| b.bank_id.clone())
                .collect();
            if !active_banks.is_empty() || self.memory_scope.authorized_bank_ids().is_some() {
                let mut group = self.get_mut_group();
                group.memory_overlay_rev = Some(snap.rev);
                group.memory_active_banks = active_banks;
            }
        }
        self.memory_snapshot = snapshot;
    }

    pub fn memory_snapshot(&self) -> Option<&Arc<crate::memory::OverlaySnapshot>> {
        self.memory_snapshot.as_ref()
    }

    pub fn set_memory_scope(&mut self, scope: crate::memory::RequestMemoryScope) {
        self.memory_scope = scope;
    }

    pub fn set_passes(&mut self, passes: usize) {
        self.passes = passes;
    }

    pub fn passes(&self) -> usize {
        self.passes
    }

    pub fn set_auto_passes(&mut self, auto: bool) {
        self.auto_passes = auto;
    }

    pub fn auto_passes(&self) -> bool {
        self.auto_passes
    }

    pub fn set_loop_mode(&mut self, mode: crate::recurrence::LoopMode) {
        self.loop_mode = mode;
    }

    pub fn loop_mode(&self) -> crate::recurrence::LoopMode {
        self.loop_mode
    }

    pub fn set_inference_policy(&mut self, policy: Option<crate::policy::InferencePolicy>) {
        self.inference_policy = policy;
    }

    pub fn inference_policy(&self) -> Option<crate::policy::InferencePolicy> {
        self.inference_policy
    }

    /// Whether this auto/adaptive sequence halted early and narrowed its active pass depth below
    /// its originally salted pass budget (meaning higher-pass KV/recurrent banks are empty and
    /// must not be published into prefix cache under the higher-budget salt).
    pub fn narrowed_from_budget(&self) -> bool {
        if !self.auto_passes {
            return false;
        }
        let group = self.get_mut_group();
        group.execution_trace.passes_requested > self.passes
            || group
                .loop_telemetry
                .as_ref()
                .is_some_and(|t| t.passes_requested > self.passes)
    }

    pub fn set_latent_edit(
        &mut self,
        plan: Option<Arc<crate::latent_edit::LatentEditPlan>>,
        recorder: Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>,
    ) {
        self.latent_edit = plan;
        self.latent_edit_recorder = recorder.clone();
        self.get_mut_group().latent_edit_recorder = recorder;
    }

    pub fn latent_edit(&self) -> Option<&Arc<crate::latent_edit::LatentEditPlan>> {
        self.latent_edit.as_ref()
    }

    pub fn latent_edit_recorder(
        &self,
    ) -> Option<&Arc<crate::latent_edit::LatentEditReceiptBuilder>> {
        self.latent_edit_recorder.as_ref()
    }

    pub fn clear_latent_edit(&mut self) {
        self.latent_edit = None;
    }

    pub fn record_loop_step(&self, step: &crate::recurrence::StepLapTrace, selected: usize) {
        self.record_batched_loop_step(step, selected, self.passes);
    }

    pub(crate) fn record_batched_loop_step(
        &self,
        step: &crate::recurrence::StepLapTrace,
        selected: usize,
        batch_depth: usize,
    ) {
        let mut group = self.get_mut_group();
        let backend = group.execution_trace.backend.clone();
        let (passes_selected, passes_executed, exit_reason) = {
            let entry = group
                .loop_telemetry
                .get_or_insert_with(crate::recurrence::LoopTelemetry::default);
            if entry.backend.is_none() {
                entry.backend = backend;
            }
            entry.merge_batch_step(step, self.passes, selected, self.auto_passes, batch_depth);
            (
                entry.passes_selected,
                entry.passes_executed,
                entry.exit_reason.clone(),
            )
        };
        group.execution_trace.passes_selected = passes_selected;
        group.execution_trace.passes_executed = passes_executed;
        group.execution_trace.exit_reason = exit_reason;
    }

    /// Record request-admission backend and pass-policy telemetry so every served request
    /// (including default `L=1` single-pass models) reports chosen backend, passes, and exit reason.
    pub fn set_execution_admission(
        &self,
        backend: &str,
        passes_requested: usize,
        auto_passes: bool,
    ) {
        let mut group = get_mut_group!(self);
        let trace = &mut group.execution_trace;
        trace.backend = Some(backend.to_string());
        trace.passes_requested = passes_requested;
        trace.passes_selected = passes_requested;
        // A request is a budget, not a forward observation. Multi-pass
        // evidence arrives only via record_batched_loop_step.
        trace.passes_executed = usize::from(passes_requested == 1);
        if trace.exit_reason.is_none() {
            trace.exit_reason = Some(
                if passes_requested > 1 {
                    "unobserved_loop"
                } else if auto_passes {
                    "auto_pending"
                } else {
                    "single_pass_default"
                }
                .to_string(),
            );
        }
    }

    pub fn set_adapter_sku(&mut self, sku: Option<String>) {
        self.adapter_sku = sku;
    }

    pub fn adapter_sku(&self) -> Option<&str> {
        self.adapter_sku.as_deref()
    }

    pub fn memory_scope(&self) -> &crate::memory::RequestMemoryScope {
        &self.memory_scope
    }

    /// The extra hash keys of every prefix-cache block this sequence writes or reads.
    pub fn prefix_hash_keys(&self) -> Vec<ExtraHashKey> {
        salt_keys(self.cache_salt())
    }

    /// Override the maximum generation length.
    /// If a max_len was already set, keeps the minimum of old and new values.
    pub fn set_max_len(&mut self, max_len: usize) {
        self.max_len = Some(
            self.max_len
                .map_or(max_len, |existing| existing.min(max_len)),
        );
    }

    /// This will also set prompt_len
    pub(crate) fn set_toks_and_reallocate(
        &mut self,
        toks: Vec<u32>,
        paged_attn_metadata: Option<&mut PagedAttentionMeta>,
    ) {
        self.tokens.clone_from(&toks);
        self.prompt_len = self.tokens.len();
        self.prefill_chunk_offset = 0;
        self.prefill_started = false;
        self.clear_staged_speculative_tokens();

        if let Some(metadata) = paged_attn_metadata {
            // Free and then reallocate with the new token count
            let seq_id = *self.id();
            let num_tokens = self.tokens.len();
            let mut kv_mgr = get_mut_arcmutex!(metadata.kv_cache_manager);
            kv_mgr.free(seq_id);
            if kv_mgr.allocate_slots(seq_id, num_tokens, &[]).is_none() {
                tracing::warn!(
                    "Failed to reallocate KV cache slots for sequence {seq_id} ({num_tokens} tokens)"
                );
            }
        }
    }

    pub fn completion_bytes(&self) -> &[u8] {
        &self.completion_bytes
    }

    pub fn preallocated_cache(&self) -> Option<&SeqPreallocatedCache> {
        self.seq_preallocated_cache.as_ref()
    }

    pub fn normal_cache(&mut self) -> &mut Vec<Option<KvCache>> {
        &mut self.normal_cache
    }

    pub fn normal_cache_ref(&self) -> &[Option<KvCache>] {
        &self.normal_cache
    }

    pub fn normal_draft_cache(&mut self) -> &mut Vec<Option<KvCache>> {
        &mut self.normal_draft_cache
    }

    pub fn cache(&mut self) -> &mut Vec<Option<(Tensor, Tensor)>> {
        &mut self.cache
    }

    pub fn draft_cache(&mut self) -> &mut Vec<Option<(Tensor, Tensor)>> {
        &mut self.draft_cache
    }

    pub fn xlora_cache(&mut self) -> &mut Vec<Option<(Tensor, Tensor)>> {
        self.xlora_cache.as_mut().expect("No X-LoRA cache.")
    }

    pub fn scaling_cache(&mut self) -> &mut Option<Tensor> {
        &mut self.scaling_cache
    }

    pub fn recurrent_state_idx(&self) -> Option<usize> {
        self.recurrent_state_idx
    }

    pub fn set_recurrent_state_idx(&mut self, idx: Option<usize>) {
        self.recurrent_state_idx = idx;
    }

    pub fn qsa_sliding(&self) -> &[Option<crate::kv_cache::QsaSlidingLayerState>] {
        &self.qsa_sliding
    }

    pub fn qsa_sliding_mut(&mut self) -> &mut Vec<Option<crate::kv_cache::QsaSlidingLayerState>> {
        &mut self.qsa_sliding
    }

    pub fn zen8_ttt(&self) -> &[Option<crate::kv_cache::Zen8TttLayerState>] {
        &self.zen8_ttt
    }

    pub fn zen8_ttt_mut(&mut self) -> &mut Vec<Option<crate::kv_cache::Zen8TttLayerState>> {
        &mut self.zen8_ttt
    }

    pub fn is_xlora(&self) -> bool {
        self.xlora_cache.is_some()
    }

    pub fn sampler(&self) -> Arc<Sampler> {
        self.sampler.clone()
    }

    /// Add a some prefill tokens. Only meant for internal speculative decoding usage.
    pub fn set_prefill_toks(&mut self, toks: Vec<u32>) {
        self.prefill_prompt_toks = Some(toks)
    }

    /// Remove the prefill tokens.
    pub fn reset_prefill_toks(&mut self) {
        self.prefill_prompt_toks = None
    }

    /// Take any temporary prefill token slice so callers can restore it losslessly.
    pub(crate) fn take_prefill_toks(&mut self) -> Option<Vec<u32>> {
        self.prefill_prompt_toks.take()
    }

    /// Appends a generated token and its text. Returns the stop reason when the text completes a
    /// stop string; the text from the stop string on is then dropped.
    pub fn add_token(
        &mut self,
        tok: Logprobs,
        completion_bytes: Vec<u8>,
        is_done: &Option<StopReason>,
    ) -> Option<StopReason> {
        let stopped_by_token = matches!(
            is_done,
            Some(StopReason::Eos) | Some(StopReason::StopTok(_))
        );
        let generated = self.tokens.len().saturating_sub(self.prompt_len);
        let was_reasoning = self.in_reasoning();
        self.last_logprob = tok.logprob;
        self.last_is_done = *is_done;

        if self.reasoning_mode == Some(ReasoningMode::Harmony) {
            if let Some(parser) = self.reasoning_parser.as_mut() {
                parser.process_token(tok.token);
            }
        }
        let mut stop = None;
        if !stopped_by_token {
            // A stop token's text is not part of the completion, so it never needs deleting.
            // Stop strings match only the answer, never the think block.
            let bytes = if was_reasoning {
                completion_bytes
            } else {
                let (bytes, hit) = self.split_at_stop(completion_bytes);
                stop = hit;
                bytes
            };
            self.last_completion_bytes_len = bytes.len();
            self.commit(&bytes);
        }
        if is_done.is_some() && stop.is_none() {
            self.release_held();
        }

        let now_reasoning = self.in_reasoning();
        let thinking = &mut self.thinking;
        thinking.opened |= was_reasoning || now_reasoning;
        if was_reasoning {
            thinking.spent += 1;
            if !now_reasoning && thinking.closed_at.is_none() {
                thinking.closed_at = Some(generated + 1);
                thinking.forced_close = thinking.forced.front() == Some(&tok.token);
            }
        }
        if thinking.forced.front() == Some(&tok.token) {
            thinking.forced.pop_front();
        }

        self.cumulative_logprob += tok.logprob;
        let sampled = Instant::now();
        self.first_token.get_or_insert(sampled);
        self.last_token = Some(sampled);
        self.tokens.push(tok.token);
        self.logprobs.push(tok);
        self.prefill_chunk_offset = self.prompt_len;
        self.prefill_started = true;
        self.reset_prefill_toks();
        self.force_close_when_spent();
        stop
    }

    /// Appends text to the completion and feeds it to the reasoning parser.
    fn commit(&mut self, bytes: &[u8]) {
        self.completion_bytes.extend_from_slice(bytes);
        if let Some(parser) = self.reasoning_parser.as_mut() {
            parser.process_bytes(bytes);
        }
    }

    /// Splits the next answer bytes at the first stop string. With a hit, the
    /// text before the stop string comes back with the stop reason. Without one, everything comes
    /// back but a tail that could still begin a stop string, held until the next token decides it,
    /// so no part of a stop string reaches the stream.
    fn split_at_stop(&mut self, bytes: Vec<u8>) -> (Vec<u8>, Option<StopReason>) {
        if self.stop_strings.is_empty() {
            return (bytes, None);
        }
        let mut text = std::mem::take(&mut self.held);
        text.extend_from_slice(&bytes);
        let hit = self
            .stop_strings
            .iter()
            .enumerate()
            .filter(|(_, stop)| !stop.is_empty())
            .filter_map(|(idx, stop)| {
                galil_seiferas::gs_find(&text, stop.as_bytes()).map(|pos| (pos, idx))
            })
            .min();
        if let Some((pos, stop_string_idx)) = hit {
            text.truncate(pos);
            let reason = StopReason::StopString {
                stop_string_idx,
                completion_bytes_pos: self.completion_bytes.len() + pos,
            };
            return (text, Some(reason));
        }
        let keep = self
            .stop_strings
            .iter()
            .map(|stop| partial_stop_len(&text, stop.as_bytes()))
            .max()
            .unwrap_or(0);
        self.held = text.split_off(text.len() - keep);
        (text, None)
    }

    /// Commits the answer bytes held back as a possible stop-string start: the sequence ends for
    /// another reason, so they are plain text.
    pub(crate) fn release_held(&mut self) {
        let held = std::mem::take(&mut self.held);
        self.commit(&held);
    }

    /// Starts the completion with text the prompt already wrote for the model, such as a forced
    /// call's opening, so the parsers read the output as the model continues it.
    pub fn seed_completion(&mut self, text: &str) {
        self.commit(text.as_bytes());
    }

    /// Whether the sequence is inside its think block, per its reasoning parser.
    pub fn in_reasoning(&self) -> bool {
        self.reasoning_parser
            .as_ref()
            .is_some_and(|parser| parser.in_reasoning())
    }

    /// Whether the sequence's grammar binds the next token. A request grammar describes the
    /// answer, so it is idle while the sequence is inside its think block; a tool call's grammar
    /// opens only in an answer, so it always binds.
    pub(crate) fn grammar_binds(&self) -> bool {
        self.is_tool_grammar_active() || !self.in_reasoning()
    }

    /// Caps the think block at `budget` generated tokens. When they are spent
    /// and the block is still open, `close` is written into the stream as ordinary generated
    /// tokens, on the same state, and the answer follows. A request grammar is idle inside the
    /// block, so the close never meets it.
    pub fn set_thinking_budget(&mut self, budget: usize, close: Vec<u32>) {
        self.thinking.budget = Some(budget);
        self.thinking.close = close;
        self.force_close_when_spent();
    }

    fn force_close_when_spent(&mut self) {
        let spent = self
            .thinking
            .budget
            .is_some_and(|budget| self.thinking.spent >= budget);
        if spent && self.thinking.forced.is_empty() && self.in_reasoning() {
            let close = self.thinking.close.clone();
            self.thinking.forced.extend(close);
        }
    }

    /// The token the engine writes next in place of sampling, while it closes the think block.
    pub(crate) fn forced_token(&self) -> Option<u32> {
        self.thinking.forced.front().copied()
    }

    /// Generated tokens spent reasoning: through the token that closed the
    /// think block, or every generated token when the block never closed, or 0 without one.
    pub fn reasoning_tokens(&self) -> usize {
        let generated = self.tokens.len().saturating_sub(self.prompt_len);
        match self.thinking.closed_at {
            Some(closed) => closed.min(generated),
            None if self.thinking.opened => generated,
            None => 0,
        }
    }

    /// Seeds this sequence's own RNG: every sampling decision of the sequence, plain or
    /// speculative, then draws from it, so a seeded sampled request replays token for token.
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = Some(seed);
        self.rng = Some(Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(
            seed,
        ))));
    }

    /// Names the grammar that binds this sequence's tokens, by the digest of its description.
    pub fn set_constraint(&mut self, constraint: &crate::Constraint) {
        self.constraint_sha256 = match constraint {
            crate::Constraint::None => None,
            other => serde_json::to_vec(other)
                .ok()
                .map(|bytes| hex::encode(<sha2::Sha256 as sha2::Digest>::digest(bytes))),
        };
    }

    /// Names what the request was admitted under in its run record.
    pub fn set_run_binding(
        &mut self,
        binding: crate::run_record::RunBinding,
        measured: Option<Arc<crate::pipeline::Measured>>,
    ) {
        self.run_binding = binding;
        self.measured = measured;
    }

    /// The binding the run is recorded under: the one it was admitted under, with the model's
    /// identity taken again.
    fn recorded_binding(&self) -> crate::run_record::RunBinding {
        let mut binding = match &self.measured {
            Some(m) => self.run_binding.clone().retaken(
                m.identity_sha256(),
                m.mounted_sha256(),
                m.unmeasured(),
            ),
            None => self.run_binding.clone(),
        };
        if let Some(session) = &self.memory_scope.session {
            binding.session_memory = session.evidence();
            if binding.session_memory.is_none() {
                binding.unmeasured.push("session_memory".to_string());
            }
        }
        binding
    }

    /// Everything outside the model that decides which token this sequence picks: the sampler's
    /// settings, the seed and the grammar.
    fn sampling_description(&self) -> String {
        format!(
            "{};seed={:?};grammar={:?}",
            self.sampler.describe(),
            self.seed,
            self.constraint_sha256
        )
    }

    /// The RNG this sequence samples with: its own when seeded, else `shared`.
    pub(crate) fn rng(
        &self,
        shared: &Arc<std::sync::Mutex<Isaac64Rng>>,
    ) -> Arc<std::sync::Mutex<Isaac64Rng>> {
        self.rng.as_ref().unwrap_or(shared).clone()
    }

    /// Decode this sequence one token per forward, without the speculative proposer.
    pub fn set_serial(&mut self, serial: bool) {
        self.serial = serial;
    }

    /// Whether the speculative driver may draft for this sequence now: not for a serial request,
    /// nor while the engine writes a think close into it.
    pub(crate) fn speculates(&self) -> bool {
        !self.serial && self.thinking.forced.is_empty()
    }

    /// Counts `drafted` speculative tokens verified for this sequence, `accepted` of them kept.
    pub(crate) fn record_drafts(&self, drafted: usize, accepted: usize) {
        let mut group = get_mut_group!(self);
        group.total_draft_toks += drafted;
        group.total_draft_accepted += accepted;
    }

    /// Cumulative `(total_draft_toks, total_draft_accepted)` counters for this sequence group.
    pub(crate) fn draft_counts(&self) -> (usize, usize) {
        let group = get_mut_group!(self);
        (group.total_draft_toks, group.total_draft_accepted)
    }

    /// Counts the start of a speculative verification round before tokens emit.
    pub(crate) fn begin_speculative_round(&self) {
        let mut group = get_mut_group!(self);
        group.execution_trace.speculative_rounds += 1;
    }

    /// Counts one token emitted during speculative verification before completion logging can fire.
    pub(crate) fn record_speculative_committed_token(&self) {
        let mut group = get_mut_group!(self);
        group.execution_trace.speculative_committed_tokens += 1;
    }

    /// Counts one plain single-token decode step (either unspeculated or post-stand-down).
    pub(crate) fn record_plain_decode_step(&self) {
        let mut group = get_mut_group!(self);
        group.execution_trace.plain_decode_steps += 1;
    }

    /// Records the active speculative draft block size when it changes.
    pub(crate) fn record_draft_block_size(&self, block_size: usize) {
        if block_size == 0 {
            return;
        }
        let mut group = get_mut_group!(self);
        if group.execution_trace.draft_block_sizes.last() != Some(&block_size) {
            group.execution_trace.draft_block_sizes.push(block_size);
        }
    }

    /// Records the adaptive gate's stand-down reason for this request (first transition wins).
    pub(crate) fn record_speculative_stand_down(&self, reason: &str) {
        let mut group = get_mut_group!(self);
        if group.execution_trace.stand_down_reason.is_none() {
            group.execution_trace.stand_down_reason = Some(reason.to_string());
        }
    }

    /// Attributes CUDA graph and LSA activity from the just-completed target forward to this group.
    pub(crate) fn record_forward_step_telemetry(
        &self,
        telemetry: ForwardStepTelemetry,
        lsa_active: bool,
    ) {
        let mut group = get_mut_group!(self);
        let trace = &mut group.execution_trace;
        trace.lsa_active |= lsa_active;
        trace.cuda_decode_graph_captures += usize::from(telemetry.cuda_decode_graph_capture);
        trace.cuda_decode_graph_replays += usize::from(telemetry.cuda_decode_graph_replay);
        trace.cuda_prefill_graph_captures += usize::from(telemetry.cuda_prefill_graph_capture);
        trace.cuda_prefill_graph_replays += usize::from(telemetry.cuda_prefill_graph_replay);
    }

    /// Snapshot of per-request execution telemetry accumulated on this sequence's group.
    pub(crate) fn execution_trace(&self) -> RequestExecutionTrace {
        get_mut_group!(self).execution_trace.clone()
    }

    pub fn responder(&self) -> Sender<Response> {
        self.responder.clone()
    }

    pub fn creation_time(&self) -> u64 {
        self.creation_time
    }

    pub fn set_state(&self, state: SequenceState) {
        if matches!(state, SequenceState::Error) {
            let mut group = get_mut_group!(self);
            group.n_choices = group.n_choices.saturating_sub(1);
        }
        *self.state.write().unwrap() = state;
    }

    pub fn getstate(&self) -> SequenceState {
        *self.state.read().unwrap()
    }

    pub fn is_done(
        &self,
        tok: u32,
        eos_tok: Option<&[u32]>,
        max_model_len: usize,
    ) -> Option<StopReason> {
        let is_eos = match eos_tok {
            Some(eos_tok) => eos_tok.contains(&tok),
            None => false,
        };
        if is_eos {
            Some(StopReason::Eos)
        } else if matches!(
            &*self.state.read().unwrap(),
            SequenceState::Done(StopReason::Canceled)
        ) {
            Some(StopReason::Canceled)
        } else if self.stop_tokens.contains(&tok) && !self.in_reasoning() {
            // A stop matches only the answer, never the think block.
            Some(StopReason::StopTok(tok))
        } else if self.max_len.is_some()
            && self.tokens.len().saturating_sub(self.prompt_len) + 1 >= self.max_len.unwrap()
        {
            // add_token will be called after this check
            Some(StopReason::Length(self.max_len.unwrap()))
        } else if self.tokens.len().saturating_sub(self.prompt_len) >= max_model_len {
            Some(StopReason::ModelLength(max_model_len))
        } else {
            // Stop strings are matched as the token's text is added, by `add_token`.
            None
        }
    }

    pub fn logprobs(&self) -> &[Logprobs] {
        &self.logprobs
    }

    pub fn return_logprobs(&self) -> bool {
        self.return_logprobs
    }

    pub fn prompt_tokens(&self) -> usize {
        self.prompt_len
    }

    pub fn max_len(&self) -> Option<usize> {
        self.max_len
    }

    pub fn stop_strings(&self) -> &[String] {
        &self.stop_strings
    }

    /// Returns the delta between the last two decoded sequences
    pub fn get_delta(
        &mut self,
    ) -> Result<Option<String>, Box<dyn std::error::Error + Send + Sync>> {
        let new_decoded = self.peek_delta();
        if matches!(new_decoded, Ok(Some(_))) {
            self.stream_idx = self.completion_bytes.len();
        }
        new_decoded
    }

    /// Peeks at the delta between the last two decoded sequences, but does not advance the stream index.
    pub fn peek_delta(&self) -> Result<Option<String>, Box<dyn std::error::Error + Send + Sync>> {
        let is_first = self.stream_idx == 0;
        let new_decoded = String::from_utf8_lossy(&self.completion_bytes[self.stream_idx..]);
        // Check if the sequence ends with valid utf8, if not skip it as it probably is a multi token sequence
        if new_decoded.ends_with('�') {
            return Ok(None);
        }

        // A chat message drops the whitespace its first token carries; a completion keeps it, as
        // the exact continuation of the prompt.
        if is_first && self.get_mut_group().is_chat {
            return Ok(Some(new_decoded.trim_start().to_string()));
        }
        Ok(Some(new_decoded.to_string()))
    }

    pub fn timestamp(&self) -> u128 {
        self.timestamp
    }

    pub fn prompt_timestamp(&self) -> Option<u128> {
        self.prompt_timestamp
    }

    /// Set the step start instant for accurate prompt timing measurement.
    /// Call this right before step() is called.
    pub fn set_step_start_instant(&mut self) {
        self.step_start_instant = Some(Instant::now());
    }

    pub(crate) fn update_time_info(&self) {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("Time travel has occurred!")
            .as_millis();

        // Prefer the recorded prompt time so it doesn't grow during decode steps.
        // Fall back to the in-flight Instant timing only while the prompt step is running.
        let prompt_time_ms = if let Some(pt) = self.total_prompt_time {
            pt
        } else if let Some(start) = self.step_start_instant {
            start.elapsed().as_millis()
        } else {
            0
        };

        if let Some(ts) = self.prompt_timestamp {
            get_mut_group!(self).total_completion_time = now - ts;
            get_mut_group!(self).total_prompt_time = prompt_time_ms;
        }

        get_mut_group!(self).total_time = now - self.timestamp;

        get_mut_group!(self).record_run(
            self.response_index,
            &self.tokens,
            self.prompt_len,
            self.multimodal.has_images()
                || self.multimodal.has_audios()
                || self.multimodal.has_videos(),
            |run| {
                run.sampled(&self.sampling_description(), self.sampler.temperature())
                    .with_seed(self.seed)
                    .with_opaque_processors(self.sampler.has_opaque_processor())
                    .bound(self.recorded_binding())
            },
        );
        get_mut_group!(self).total_prompt_toks = self.prompt_len;
        get_mut_group!(self).total_cached_toks = self.prefix_cache_len;
        get_mut_group!(self).total_toks = self.len();
        let mut group = get_mut_group!(self);
        if group.n_choices == 1 {
            group.first_token_us = self.first_token.and_then(|t| {
                u64::try_from(t.saturating_duration_since(self.admitted).as_micros()).ok()
            });
            group.token_span_us = self.first_token.zip(self.last_token).and_then(|(a, b)| {
                (b > a)
                    .then(|| u64::try_from((b - a).as_micros()).ok())
                    .flatten()
            });
        }
        group.total_reasoning_toks = self.reasoning_tokens();
        group.reasoning_budget = self.thinking.budget;
        group.reasoning_forced_close = self.thinking.closed_at.map(|_| self.thinking.forced_close);
    }

    pub fn add_image_choice_to_group(&self, choice: ImageChoice) {
        get_mut_group!(self).image_choices.push(choice);
    }

    pub fn add_speech_pcm_to_group(&self, pcm: Arc<Vec<f32>>, rate: usize, channels: usize) {
        get_mut_group!(self).speech_pcms.push((pcm, rate, channels));
    }

    pub fn add_frames_to_group(&self, frames: Arc<Vec<image::DynamicImage>>, fps: f64) {
        get_mut_group!(self).frames.push((frames, fps));
    }

    pub fn add_transcription_to_group(&self, text: String) {
        get_mut_group!(self).transcriptions.push(text);
    }

    pub fn add_choice_to_group(&self, choice: Choice) {
        get_mut_group!(self).choices.push(choice);
        self.update_time_info();
    }

    pub fn add_raw_choice_to_group(&self, logit_chunks: Vec<Tensor>) {
        get_mut_group!(self)
            .raw_choices
            .push((logit_chunks, self.tokens.clone()));
        self.update_time_info();
    }

    pub fn add_embedding_choice_to_group(&self, embedding: Vec<f32>) {
        get_mut_group!(self).embedding_choices.push(embedding);
        self.update_time_info();
    }

    pub fn add_completion_choice_to_group(&self, mut choice: CompletionChoice) {
        choice.text = format!(
            "{}{}{}",
            self.prefix.as_deref().unwrap_or(""),
            choice.text,
            self.suffix.as_deref().unwrap_or("")
        );
        get_mut_group!(self)
            .completion_choices
            .push((self.cumulative_logprob, choice));
        self.update_time_info();
    }

    pub fn get_response_index(&self) -> usize {
        self.response_index
    }

    pub fn get_mut_group(&self) -> MutexGuard<'_, SequenceGroup> {
        get_mut_group!(self)
    }

    pub fn add_streaming_chunk_choice_to_group(&self, chunk: ChunkChoice) {
        get_mut_group!(self).chat_streaming_chunks.push(chunk);
        self.update_time_info();
    }

    pub fn add_streaming_completion_chunk_choice_to_group(&self, chunk: CompletionChunkChoice) {
        get_mut_group!(self).completion_streaming_chunks.push(chunk);
        self.update_time_info();
    }

    pub fn take_images(&mut self) -> Option<Vec<image::DynamicImage>> {
        self.multimodal.take_images()
    }

    pub fn clone_images(&self) -> Option<Vec<image::DynamicImage>> {
        self.multimodal.clone_images()
    }

    pub fn images(&self) -> Option<&[image::DynamicImage]> {
        self.multimodal.images()
    }

    pub fn image_hashes(&self) -> Option<&[u64]> {
        self.multimodal.image_hashes()
    }

    pub fn has_images(&self) -> bool {
        self.multimodal.has_images()
    }

    pub fn take_audios(&mut self) -> Option<Vec<AudioInput>> {
        self.multimodal.take_audios()
    }

    pub fn clone_audios(&self) -> Option<Vec<AudioInput>> {
        self.multimodal.clone_audios()
    }

    pub fn audios(&self) -> Option<&[AudioInput]> {
        self.multimodal.audios()
    }

    pub fn audio_hashes(&self) -> Option<&[u64]> {
        self.multimodal.audio_hashes()
    }

    pub fn has_audios(&self) -> bool {
        self.multimodal.has_audios()
    }

    /// Keep these last n audios
    pub fn keep_num_audios(&mut self, audios_to_keep: usize) {
        self.multimodal.keep_num_audios(audios_to_keep)
    }

    pub fn take_videos(&mut self) -> Option<Vec<VideoInput>> {
        self.multimodal.take_videos()
    }

    pub fn clone_videos(&self) -> Option<Vec<VideoInput>> {
        self.multimodal.clone_videos()
    }

    pub fn videos(&self) -> Option<&[VideoInput]> {
        self.multimodal.videos()
    }

    pub fn video_hashes(&self) -> Option<&[u64]> {
        self.multimodal.video_hashes()
    }

    pub fn has_videos(&self) -> bool {
        self.multimodal.has_videos()
    }

    pub fn keep_num_videos(&mut self, videos_to_keep: usize) {
        self.multimodal.keep_num_videos(videos_to_keep)
    }

    /// Keep these last n images
    pub fn keep_num_images(&mut self, images_to_keep: usize) {
        self.multimodal.keep_num_images(images_to_keep)
    }

    pub fn image_gen_response_format(&self) -> Option<ImageGenerationResponseFormat> {
        self.multimodal.image_gen_response_format()
    }

    pub fn image_gen_save_file(&self) -> Option<&PathBuf> {
        self.multimodal.image_gen_save_file()
    }

    /// Per-item multimodal feature positions for prefix caching block hashing.
    pub fn mm_features(&self) -> &[MultiModalFeature] {
        self.multimodal.mm_features()
    }

    /// Set per-item multimodal feature positions. Should be called once during the
    /// first `process_inputs()` call when all images/audios are available.
    pub fn set_mm_features(&mut self, features: Vec<MultiModalFeature>) {
        self.multimodal.set_mm_features(features);
    }

    /// Count the number of multimodal items whose placeholder tokens fall entirely
    /// within the prefix cache. Used by multimodal model inputs_processors to trim
    /// pixel_values so they match only the non-cached image placeholder positions.
    pub fn count_prefix_cached_mm_items(&self) -> usize {
        let prefix_len = self.prefix_cache_len();
        if prefix_len == 0 {
            return 0;
        }
        self.mm_features()
            .iter()
            .filter(|f| f.offset + f.length <= prefix_len)
            .count()
    }

    /// Count the number of multimodal items of a specific kind whose placeholder
    /// tokens fall entirely within the prefix cache. `kind` should match the
    /// prefix used in `build_mm_features_from_ranges`, e.g. `"img"` or `"audio"`.
    pub fn count_prefix_cached_mm_items_by_kind(&self, kind: &str) -> usize {
        let prefix_len = self.prefix_cache_len();
        if prefix_len == 0 {
            return 0;
        }
        let identifier_prefix = format!("{kind}:");
        self.mm_features()
            .iter()
            .filter(|f| {
                f.offset + f.length <= prefix_len
                    && f.identifier.starts_with(identifier_prefix.as_str())
            })
            .count()
    }

    pub fn sequence_stepping_type(&self) -> &SeqStepType {
        &self.sequence_stepping_type
    }

    pub fn get_diffusion_diffusion_params(&self) -> Option<DiffusionGenerationParams> {
        self.multimodal.diffusion_params()
    }

    pub fn animation_params(&self) -> Option<AnimationGenerationParams> {
        self.multimodal.animation_params()
    }

    pub fn set_animation_params(&mut self, params: AnimationGenerationParams) {
        self.multimodal.animation_params = Some(params);
    }

    pub fn asr_language(&self) -> Option<&str> {
        self.multimodal.asr_language()
    }

    pub fn set_asr_language(&mut self, language: Option<String>) {
        self.multimodal.asr_language = language;
    }

    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos_tokens
    }

    // === Unified Reasoning Support ===

    /// Get the active reasoning mode, if any.
    pub fn reasoning_mode(&self) -> Option<ReasoningMode> {
        self.reasoning_mode
    }

    /// Whether any reasoning parser needs special tokens in decoded text.
    pub fn needs_special_tokens(&self) -> bool {
        self.reasoning_parser.is_some()
    }

    /// Enable reasoning with the given parser and mode.
    pub fn enable_reasoning(&mut self, mode: ReasoningMode, parser: Box<dyn ReasoningParser>) {
        self.reasoning_parser = Some(parser);
        self.reasoning_mode = Some(mode);
    }

    /// Check if this sequence is in Harmony mode
    pub fn is_harmony_mode(&self) -> bool {
        self.reasoning_mode == Some(ReasoningMode::Harmony)
    }

    /// Mutable handle to the per-sequence streaming tool/content state machine.
    pub fn tool_stream_mut(&mut self) -> &mut crate::tools::ToolStreamState {
        &mut self.tool_stream
    }

    /// Read-only handle to the per-sequence streaming tool/content state machine.
    pub fn tool_stream(&self) -> &crate::tools::ToolStreamState {
        &self.tool_stream
    }

    /// Get the reasoning content delta since last call (for streaming).
    pub fn get_reasoning_content_delta(&mut self) -> Option<String> {
        self.reasoning_parser.as_mut()?.get_reasoning_delta()
    }

    /// Get the response content delta since last call (for streaming).
    pub fn get_response_content_delta(&mut self) -> Option<String> {
        self.reasoning_parser.as_mut()?.get_content_delta()
    }

    /// Get accumulated reasoning content (for non-streaming).
    pub fn get_reasoning_content(&self) -> Option<String> {
        self.reasoning_parser.as_ref()?.reasoning_content()
    }

    /// Get accumulated response content (for non-streaming).
    pub fn get_response_content(&self) -> Option<String> {
        self.reasoning_parser.as_ref()?.content()
    }

    /// Finalize all reasoning parsers at end of stream.
    pub fn finalize_reasoning(&mut self) {
        if let Some(ref mut p) = self.reasoning_parser {
            p.finalize();
        }
    }

    /// Check if the reasoning parser has detected any tool calls
    pub fn has_harmony_tool_calls(&self) -> bool {
        self.reasoning_parser
            .as_ref()
            .is_some_and(|p| p.has_tool_calls())
    }

    /// Get all tool calls from the reasoning parser (finalizes any pending tool call)
    pub fn get_harmony_tool_calls(&mut self) -> Vec<crate::reasoning_parsers::HarmonyToolCall> {
        self.reasoning_parser
            .as_mut()
            .map(|p| p.finalize_tool_calls())
            .unwrap_or_default()
    }

    /// Check if the Harmony reasoning parser has detected a new tool call
    /// that needs grammar activation. Returns true once per tool call,
    /// then auto-clears.
    pub fn needs_harmony_tool_grammar(&mut self) -> bool {
        if !self.is_harmony_mode() {
            return false;
        }
        self.reasoning_parser
            .as_mut()
            .is_some_and(|p| p.take_needs_tool_grammar_activation())
    }

    /// Return the recipient of the current in-progress Harmony tool call
    /// (e.g. `"functions.get_weather"`).  Returns `None` when not in
    /// Harmony mode or no tool call is active.
    pub fn harmony_current_tool_recipient(&self) -> Option<String> {
        self.reasoning_parser
            .as_ref()
            .and_then(|p| p.current_tool_recipient())
    }

    /// Whether the current recognizer was activated mid-stream for tool call
    /// grammar constraining (as opposed to a user-specified grammar).
    pub fn is_tool_grammar_active(&self) -> bool {
        self.tool_grammar_active
    }

    pub fn set_tool_grammar_active(&mut self, active: bool) {
        self.tool_grammar_active = active;
    }

    #[doc(hidden)]
    pub fn record_error_terminal_trace(&self) {
        self.update_time_info();
        let (should_log, usage, trace) = {
            let mut group = get_mut_group!(self);
            let should_log = !std::mem::replace(&mut group.trace_logged, true);
            (should_log, group.get_usage(), group.execution_trace.clone())
        };
        if should_log {
            let structured = matches!(self.recognizer, SequenceRecognizer::Llguidance(_))
                && !self.is_tool_grammar_active();
            crate::engine::ledger::record_with_trace(
                &usage,
                None,
                structured,
                &trace,
                *self.id(),
                crate::engine::ledger::TerminalStatus::Error,
            );
        }
    }
}

/// Per-forward telemetry captured by a pipeline for the just-completed `forward_inputs` call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForwardStepTelemetry {
    pub cuda_decode_graph_capture: bool,
    pub cuda_decode_graph_replay: bool,
    pub cuda_prefill_graph_capture: bool,
    pub cuda_prefill_graph_replay: bool,
}

/// Per-request execution telemetry recording adaptive speculation transitions,
/// sparse attention engagement, and CUDA graph capture/replay counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RequestExecutionTrace {
    pub backend: Option<String>,
    pub passes_requested: usize,
    pub passes_selected: usize,
    pub passes_executed: usize,
    pub exit_reason: Option<String>,
    pub lsa_active: bool,
    pub speculative_rounds: usize,
    pub speculative_committed_tokens: usize,
    pub plain_decode_steps: usize,
    pub draft_block_sizes: Vec<usize>,
    pub stand_down_reason: Option<String>,
    pub cuda_decode_graph_captures: usize,
    pub cuda_decode_graph_replays: usize,
    pub cuda_prefill_graph_captures: usize,
    pub cuda_prefill_graph_replays: usize,
}

pub struct SequenceGroup {
    n_choices: usize, // The target number of choices to return. Can be decreased if an error is thrown.
    best_of: Option<usize>, // Top n seqs based on cumulative logprobs.
    pub total_prompt_toks: usize,
    pub total_cached_toks: usize,
    pub total_toks: usize,
    pub total_reasoning_toks: usize,
    reasoning_budget: Option<usize>,
    reasoning_forced_close: Option<bool>,
    pub total_draft_toks: usize,
    pub total_draft_accepted: usize,
    pub total_prompt_time: u128,
    pub total_time: u128,
    pub total_completion_time: u128,
    first_token_us: Option<u64>,
    token_span_us: Option<u64>,
    pub loop_telemetry: Option<crate::recurrence::LoopTelemetry>,
    pub execution_trace: RequestExecutionTrace,
    pub latent_edit_recorder: Option<Arc<crate::latent_edit::LatentEditReceiptBuilder>>,
    /// One entry per choice, replaced each time its sequence reports, so the last report wins.
    runs: Vec<crate::run_record::ChoiceRun>,
    pub memory_overlay_rev: Option<u32>,
    pub memory_active_banks: Vec<String>,
    choices: Vec<Choice>,
    image_choices: Vec<ImageChoice>,
    speech_pcms: Vec<(Arc<Vec<f32>>, usize, usize)>, // (pcm, rate, channels)
    frames: Vec<(Arc<Vec<image::DynamicImage>>, f64)>, // (frames, fps)
    transcriptions: Vec<String>,
    raw_choices: Vec<(Vec<Tensor>, Vec<u32>)>,
    embedding_choices: Vec<Vec<f32>>,
    completion_choices: Vec<(f32, CompletionChoice)>,
    pub chat_streaming_chunks: Vec<ChunkChoice>,
    pub completion_streaming_chunks: Vec<CompletionChunkChoice>,
    pub is_streaming: bool,
    pub is_chat: bool,
    // Guards the group's terminal response to a single delivery: an errored
    // sequence decrements `n_choices`, so an exact `len == n_choices` gate could
    // latch permanently open and re-fire on every subsequent finish, and a chat
    // group refused with a model error sends nothing after it.
    done_sent: bool,
    pub(crate) trace_logged: bool,
}

impl SequenceGroup {
    pub fn new(
        n_choices: usize,
        is_streaming: bool,
        is_chat: bool,
        best_of: Option<usize>,
    ) -> Self {
        Self {
            runs: Vec::new(),
            choices: Vec::new(),
            image_choices: Vec::new(),
            speech_pcms: Vec::new(),
            frames: Vec::new(),
            transcriptions: Vec::new(),
            raw_choices: Vec::new(),
            embedding_choices: Vec::new(),
            completion_choices: Vec::new(),
            n_choices,
            total_prompt_toks: 0,
            total_cached_toks: 0,
            total_toks: 0,
            total_reasoning_toks: 0,
            reasoning_budget: None,
            reasoning_forced_close: None,
            total_draft_toks: 0,
            total_draft_accepted: 0,
            total_prompt_time: 0,
            total_time: 0,
            total_completion_time: 0,
            first_token_us: None,
            token_span_us: None,
            loop_telemetry: None,
            execution_trace: RequestExecutionTrace::default(),
            latent_edit_recorder: None,
            memory_overlay_rev: None,
            memory_active_banks: Vec::new(),
            chat_streaming_chunks: Vec::new(),
            completion_streaming_chunks: Vec::new(),
            is_streaming,
            is_chat,
            best_of,
            done_sent: false,
            trace_logged: false,
        }
    }

    pub fn get_choices(&self) -> &[Choice] {
        &self.choices
    }

    /// This may apply the best_of.
    pub fn get_completion_choices(&self) -> Vec<CompletionChoice> {
        if let Some(best_of) = self.best_of {
            let mut choices = self.completion_choices.clone();
            // Sort by descending logprobs
            choices.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("No ordering."));
            choices
                .into_iter()
                .take(best_of)
                .map(|(_, x)| x)
                .collect::<Vec<_>>()
        } else {
            self.completion_choices
                .clone()
                .into_iter()
                .map(|(_, x)| x)
                .collect::<Vec<_>>()
        }
    }

    pub fn get_image_choices(&self) -> &[ImageChoice] {
        &self.image_choices
    }

    pub fn get_usage(&self) -> Usage {
        #[allow(clippy::cast_precision_loss)]
        Usage {
            completion_tokens: self.total_toks.saturating_sub(self.total_prompt_toks),
            prompt_tokens: self.total_prompt_toks,
            cached_prompt_tokens: self.total_cached_toks,
            total_tokens: self.total_toks,
            avg_tok_per_sec: if self.total_time > 0 {
                (self.total_toks as f32 / self.total_time as f32) * 1000.
            } else {
                0.0
            },
            avg_prompt_tok_per_sec: if self.total_prompt_time > 0 {
                (self.total_prompt_toks as f32 / self.total_prompt_time as f32) * 1000.
            } else {
                0.0
            },
            avg_compl_tok_per_sec: if self.total_completion_time > 0 {
                (self.total_toks.saturating_sub(self.total_prompt_toks) as f32
                    / self.total_completion_time as f32)
                    * 1000.
            } else {
                0.0
            },
            total_time_sec: self.total_time as f32 / 1000.,
            total_completion_time_sec: self.total_completion_time as f32 / 1000.,
            total_prompt_time_sec: self.total_prompt_time as f32 / 1000.,
            reasoning_tokens: self.total_reasoning_toks,
            reasoning_budget: self.reasoning_budget,
            reasoning_forced_close: self.reasoning_forced_close,
            draft_tokens: self.total_draft_toks,
            draft_accepted: self.total_draft_accepted,
            loop_telemetry: self.loop_telemetry.clone(),
            execution: self.execution_trace.backend.as_ref().map(|backend| {
                let lt = self.loop_telemetry.as_ref();
                let passes_requested = lt
                    .map(|l| l.passes_requested)
                    .unwrap_or(self.execution_trace.passes_requested.max(1));
                let passes_selected = lt
                    .map(|l| l.passes_selected)
                    .unwrap_or(self.execution_trace.passes_selected.max(1));
                let passes_executed = lt
                    .map(|l| l.passes_executed)
                    .unwrap_or(self.execution_trace.passes_executed);
                let exit_reason = lt
                    .and_then(|l| l.exit_reason.clone())
                    .or_else(|| self.execution_trace.exit_reason.clone())
                    .unwrap_or_else(|| "single_pass_default".to_string());
                let is_spec =
                    self.execution_trace.speculative_rounds > 0 || self.total_draft_toks > 0;
                crate::response::ExecutionUsageSummary {
                    first_token_us: self.first_token_us,
                    token_span_us: self.token_span_us,
                    backend: backend.clone(),
                    attention_mode: if self.execution_trace.lsa_active {
                        "lsa_sparse".to_string()
                    } else {
                        "dense".to_string()
                    },
                    generation_mode: if is_spec {
                        "speculative".to_string()
                    } else {
                        "autoregressive".to_string()
                    },
                    passes_requested,
                    passes_selected,
                    passes_executed,
                    exit_reason,
                    lsa_active: self.execution_trace.lsa_active,
                    speculative_rounds: self.execution_trace.speculative_rounds,
                    speculative_committed_tokens: self.execution_trace.speculative_committed_tokens,
                    accepted_draft_tokens: self.total_draft_accepted,
                    speculative_stand_down_reason: self.execution_trace.stand_down_reason.clone(),
                    escalation_reason: lt
                        .and_then(|l| l.selective_escalation.as_ref())
                        .map(|s| s.decision_reason.clone()),
                    extra_layer_tokens_used: lt
                        .and_then(|l| l.selective_escalation.as_ref())
                        .map(|s| s.extra_layer_tokens_used)
                        .unwrap_or(0),
                    extra_wall_ms: lt
                        .and_then(|l| l.selective_escalation.as_ref())
                        .map(|s| s.extra_wall_ms)
                        .unwrap_or(0.0),
                    fell_back_to_baseline: lt
                        .and_then(|l| l.selective_escalation.as_ref())
                        .is_some_and(|s| s.fell_back_to_baseline),
                }
            }),
            latent_edit: self.latent_edit_recorder.as_ref().map(|r| r.snapshot(true)),
            run: crate::run_record::RunRecord::of_choices(&self.runs)
                .map(|r| r.flagged(self.runtime_state())),
            memory_overlay_rev: self.memory_overlay_rev,
            memory_active_banks: self.memory_active_banks.clone(),
        }
    }

    /// Brings choice `index`'s run up to `tokens`. `fresh` names the sampler of a choice's first
    /// report; later reports only hash the ids added since.
    fn record_run(
        &mut self,
        index: usize,
        tokens: &[u32],
        prompt_len: usize,
        unhashed_input: bool,
        fresh: impl FnOnce(crate::run_record::ChoiceRun) -> crate::run_record::ChoiceRun,
    ) {
        let at = match self.runs.iter().position(|r| r.index() == index) {
            Some(at) => at,
            None => {
                self.runs
                    .push(fresh(crate::run_record::ChoiceRun::new(index)));
                self.runs.len() - 1
            }
        };
        self.runs[at].absorb(tokens, prompt_len);
        self.runs[at].note_unhashed_input(unhashed_input);
    }

    /// State this group ran with that its run digests do not state.
    fn runtime_state(&self) -> Vec<&'static str> {
        let trace = &self.execution_trace;
        let more_than_one = |n: usize| n > 1;
        let passes = match &self.loop_telemetry {
            Some(lt) => {
                lt.auto || more_than_one(lt.passes_requested) || more_than_one(lt.passes_executed)
            }
            None => {
                more_than_one(trace.passes_requested)
                    || more_than_one(trace.passes_selected)
                    || more_than_one(trace.passes_executed)
            }
        };
        let mut state = Vec::new();
        if self.latent_edit_recorder.is_some() {
            state.push("latent_edit");
        }
        if trace.lsa_active {
            state.push("lsa");
        }
        if passes {
            state.push("passes");
        }
        state
    }

    pub async fn maybe_send_chat_done_response(
        &mut self,
        response: ChatCompletionResponse,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        if !self.done_sent && self.choices.len() == self.n_choices {
            self.done_sent = true;
            sender.send(Response::Done(response)).await?;
        }

        Ok(())
    }

    /// Ends the group with a model error in place of its answer. A choice that finishes later
    /// sends nothing: the client has its response.
    pub async fn send_chat_model_error(
        &mut self,
        message: String,
        response: ChatCompletionResponse,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        if !self.done_sent {
            self.done_sent = true;
            sender.send(Response::ModelError(message, response)).await?;
        }
        Ok(())
    }

    pub async fn maybe_send_raw_done_response(
        &self,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        if self.raw_choices.len() == self.n_choices {
            assert_eq!(self.raw_choices.len(), 1);
            let (logits_chunks, tokens) = self.raw_choices[0].clone();
            sender
                .send(Response::Raw {
                    logits_chunks,
                    tokens,
                })
                .await?;
        }

        Ok(())
    }

    pub async fn maybe_send_embedding_done_response(
        &self,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        if self.embedding_choices.len() == self.n_choices {
            assert_eq!(self.embedding_choices.len(), 1);
            let embeddings = self.embedding_choices[0].clone();
            let prompt_tokens = self.total_prompt_toks;
            let total_tokens = self.total_toks;
            sender
                .send(Response::Embeddings {
                    embeddings,
                    prompt_tokens,
                    total_tokens,
                    numerics: crate::response::SYSTEM_FINGERPRINT.to_string(),
                })
                .await?;
        }

        Ok(())
    }

    pub async fn maybe_send_image_gen_response(
        &self,
        response: ImageGenerationResponse,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        if self.image_choices.len() == self.n_choices {
            sender.send(Response::ImageGeneration(response)).await?;
        }

        Ok(())
    }

    pub async fn maybe_send_speech_response(
        &self,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        assert_eq!(self.speech_pcms.len(), 1);

        let (pcm, rate, channels) = self.speech_pcms[0].clone();
        sender
            .send(Response::Speech {
                pcm,
                rate,
                channels,
            })
            .await?;

        Ok(())
    }

    pub async fn maybe_send_frames_response(
        &self,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        assert_eq!(self.frames.len(), 1);

        let (frames, fps) = self.frames[0].clone();
        sender.send(Response::Frames { frames, fps }).await?;

        Ok(())
    }

    pub async fn maybe_send_transcription_response(
        &self,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        assert_eq!(self.transcriptions.len(), 1);

        let text = self.transcriptions[0].clone();
        sender.send(Response::Transcription { text }).await?;

        Ok(())
    }

    pub async fn maybe_send_streaming_response(
        &mut self,
        seq: &Sequence,
        model: String,
        usage_opt: Option<Usage>,
    ) -> Result<(), Box<SendError<Response>>> {
        if self.chat_streaming_chunks.len() == self.n_choices && self.is_streaming {
            let mut swap_streaming_chunks = vec![];

            std::mem::swap(&mut swap_streaming_chunks, &mut self.chat_streaming_chunks);

            seq.responder()
                .send(Response::Chunk(ChatCompletionChunkResponse {
                    id: seq.id.to_string(),
                    choices: swap_streaming_chunks,
                    created: seq.creation_time() as u128,
                    model: model.clone(),
                    system_fingerprint: SYSTEM_FINGERPRINT.to_string(),
                    object: "chat.completion.chunk".to_string(),
                    usage: usage_opt,
                    session_id: None,
                }))
                .await?;
        } else if self.completion_streaming_chunks.len() == self.n_choices && self.is_streaming {
            let mut swap_streaming_chunks = vec![];

            std::mem::swap(
                &mut swap_streaming_chunks,
                &mut self.completion_streaming_chunks,
            );

            seq.responder()
                .send(Response::CompletionChunk(CompletionChunkResponse {
                    id: seq.id.to_string(),
                    choices: swap_streaming_chunks,
                    created: seq.creation_time() as u128,
                    model: model.clone(),
                    system_fingerprint: SYSTEM_FINGERPRINT.to_string(),
                    object: "text_completion".to_string(),
                    usage: usage_opt,
                }))
                .await?;
        }
        Ok(())
    }

    pub async fn maybe_send_completion_done_response(
        &mut self,
        response: CompletionResponse,
        sender: Sender<Response>,
    ) -> Result<(), Box<SendError<Response>>> {
        // `>=` (not `==`) so a group whose `n_choices` was decremented by an
        // errored sequence still delivers; `done_sent` keeps it to a
        // single terminal response even if more finishes arrive afterward.
        if !self.done_sent && self.completion_choices.len() >= self.n_choices {
            self.done_sent = true;
            sender.send(Response::CompletionDone(response)).await?;
        }
        Ok(())
    }
}

/// A waiting sequence over `tokens` that samples at `temperature` (greedy when `None`), for tests.
#[cfg(test)]
pub(crate) fn test_sequence(tokens: Vec<u32>, temperature: Option<f64>) -> Sequence {
    let (tx, _rx) = tokio::sync::mpsc::channel(1);
    let sampler = crate::sampler::Sampler::new(
        temperature,
        0,
        None,
        None,
        None,
        None,
        None,
        32,
        1.0,
        0.0,
        vec![],
    )
    .unwrap();
    let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
        1, false, true, None,
    )));
    Sequence::new_waiting(
        tokens,
        "prompt".to_string(),
        0,
        0,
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
        None,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning_parsers::TagReasoningContext;

    fn push(seq: &mut Sequence, token: u32, text: &str) -> Option<StopReason> {
        push_done(seq, token, text, None)
    }

    fn push_done(
        seq: &mut Sequence,
        token: u32,
        text: &str,
        done: Option<StopReason>,
    ) -> Option<StopReason> {
        let logprobs = Logprobs {
            token,
            logprob: 0.0,
            bytes: None,
            top_logprobs: None,
        };
        seq.add_token(logprobs, text.as_bytes().to_vec(), &done)
    }

    fn completion(seq: &Sequence) -> &str {
        std::str::from_utf8(seq.completion_bytes()).unwrap()
    }

    /// A sequence whose prompt ended with `<think>`, so it generates inside the think block.
    fn thinking_sequence() -> Sequence {
        let mut seq = test_sequence(vec![1, 2, 3], None);
        seq.enable_reasoning(
            ReasoningMode::TagBased,
            Box::new(TagReasoningContext::new_in_think_block()),
        );
        seq
    }

    #[test]
    fn depth_admission_alone_does_not_prove_execution() {
        for (requested, auto) in [(3, false), (9, true)] {
            let mut seq = test_sequence(vec![1, 2, 3], None);
            seq.set_passes(requested);
            seq.set_auto_passes(auto);
            seq.set_execution_admission("cpu", requested, auto);
            let usage = seq.get_mut_group().get_usage();
            let trace = usage.execution.unwrap();
            assert_eq!(trace.passes_requested, requested);
            assert_eq!(trace.passes_executed, 0);
            assert_eq!(trace.exit_reason, "unobserved_loop");
            assert!(usage.loop_telemetry.is_none());

            let actual = if auto { 2 } else { requested };
            seq.record_loop_step(
                &crate::recurrence::StepLapTrace {
                    passes_requested: requested,
                    passes_executed: actual,
                    halted_early: auto,
                    ..Default::default()
                },
                actual,
            );
            let observed = seq.get_mut_group().get_usage();
            let trace = observed.execution.unwrap();
            assert_eq!(trace.passes_executed, actual);
            assert_ne!(trace.exit_reason, "unobserved_loop");
            assert_eq!(
                observed.loop_telemetry.unwrap().total_passes_executed,
                actual
            );
        }
        let single = test_sequence(vec![1, 2, 3], None);
        single.set_execution_admission("cpu", 1, false);
        let usage = single.get_mut_group().get_usage();
        let trace = usage.execution.unwrap();
        assert_eq!(trace.passes_executed, 1);
        assert_eq!(trace.exit_reason, "single_pass_default");
    }

    const CLOSE: [u32; 3] = [100, 101, 102];
    const CLOSE_TEXT: [&str; 3] = ["\n\nTime is up, answering.\n", "</think>", "\n\n"];

    #[test]
    fn a_spent_thinking_budget_writes_the_close_and_the_answer_follows() {
        let mut seq = thinking_sequence();
        seq.set_thinking_budget(2, CLOSE.to_vec());
        push(&mut seq, 10, "Let me");
        assert_eq!(seq.forced_token(), None);
        assert!(seq.speculates());
        push(&mut seq, 11, " think");
        // Two tokens spent and the block is open: the engine writes the close, in order.
        for (token, text) in CLOSE.iter().zip(CLOSE_TEXT) {
            assert_eq!(seq.forced_token(), Some(*token));
            assert!(!seq.speculates());
            push(&mut seq, *token, text);
        }
        assert_eq!(seq.forced_token(), None);
        assert!(seq.speculates());
        push(&mut seq, 12, "42");
        assert!(!seq.in_reasoning());
        // Reasoning runs through the `</think>` token.
        assert_eq!(seq.reasoning_tokens(), 4);
        seq.update_time_info();
        let usage = serde_json::to_value(seq.get_mut_group().get_usage()).unwrap();
        assert_eq!(usage["reasoning_budget"], 2);
        assert_eq!(usage["reasoning_forced_close"], true);
        seq.finalize_reasoning();
        assert_eq!(
            seq.get_reasoning_content().as_deref(),
            Some("Let me think\n\nTime is up, answering.\n")
        );
        assert_eq!(seq.get_response_content().as_deref(), Some("\n\n42"));
    }

    #[test]
    fn eighty_five_percent_think_budget_guard_closes_before_max_tokens_and_emits_answer() {
        use crate::reasoning_parsers::tag_based::default_thinking_budget;

        let max_tokens = 20usize;
        let budget = default_thinking_budget(max_tokens, CLOSE.len());
        assert_eq!(budget, 16);
        assert!(budget + CLOSE.len() < max_tokens);

        let mut seq = thinking_sequence();
        seq.set_thinking_budget(budget, CLOSE.to_vec());

        // Simulate a long PhD STEM derivation burning the entire 85% thinking budget.
        for i in 0..budget {
            assert_eq!(seq.forced_token(), None);
            push(&mut seq, 20 + i as u32, "step ");
        }

        // At budget exhaustion, </think> close tokens are forced gracefully before max_tokens.
        for (token, text) in CLOSE.iter().zip(CLOSE_TEXT) {
            assert_eq!(seq.forced_token(), Some(*token));
            push(&mut seq, *token, text);
        }
        assert_eq!(seq.forced_token(), None);
        assert!(!seq.in_reasoning());

        // Remaining token budget emits the final answer rather than empty content (finish=length).
        push(&mut seq, 99, "Answer: B");
        seq.finalize_reasoning();
        assert_eq!(seq.get_response_content().as_deref(), Some("\n\nAnswer: B"));
        assert!(seq.get_reasoning_content().unwrap().contains("step "));
    }

    #[test]
    fn a_request_grammar_binds_the_answer_and_not_the_think_block() {
        let mut seq = thinking_sequence();
        assert!(!seq.grammar_binds());
        push(&mut seq, 10, "weighing the schema");
        assert!(!seq.grammar_binds());
        // The `</think>` token itself is still sampled free; the next token is the answer's.
        push(&mut seq, 11, "</think>");
        assert!(seq.grammar_binds());
        push(&mut seq, 12, "{");
        assert!(seq.grammar_binds());
        // A prompt that wrote no think block is all answer.
        assert!(test_sequence(vec![1], None).grammar_binds());
        // A tool call's grammar opens in an answer and binds wherever it is.
        let mut seq = thinking_sequence();
        seq.set_tool_grammar_active(true);
        assert!(seq.grammar_binds());
    }

    #[test]
    fn session_memory_timing_observes_token_events() {
        let mut seq = test_sequence(vec![1, 2], None);
        seq.set_execution_admission("cpu", 1, false);
        seq.admitted = Instant::now() - std::time::Duration::from_secs(1);
        push(&mut seq, 10, "a");
        seq.update_time_info();
        let one = seq.get_mut_group().get_usage().execution.unwrap();
        assert!(one.first_token_us.unwrap() >= 1_000_000);
        assert_eq!(one.token_span_us, None);
        push(&mut seq, 11, "b");
        seq.update_time_info();
        let two = seq.get_mut_group().get_usage().execution.unwrap();
        assert_eq!(one.first_token_us, two.first_token_us);
        assert!(two.token_span_us.is_some());
    }

    #[test]
    fn a_block_closed_within_the_budget_is_not_forced() {
        let mut seq = thinking_sequence();
        seq.set_thinking_budget(3, CLOSE.to_vec());
        push(&mut seq, 10, "short");
        push(&mut seq, 11, "</think>");
        push(&mut seq, 12, "answer");
        push(&mut seq, 13, " more");
        assert_eq!(seq.forced_token(), None);
        assert_eq!(seq.reasoning_tokens(), 2);
        seq.update_time_info();
        let usage = seq.get_mut_group().get_usage();
        assert_eq!(usage.reasoning_budget, Some(3));
        assert_eq!(usage.reasoning_forced_close, Some(false));
    }

    #[test]
    fn a_zero_budget_closes_the_block_before_any_thinking() {
        let mut seq = thinking_sequence();
        seq.set_thinking_budget(0, CLOSE.to_vec());
        assert_eq!(seq.forced_token(), Some(100));
        // No budget, or no block to close, forces nothing.
        let mut seq = test_sequence(vec![1], None);
        seq.set_thinking_budget(0, CLOSE.to_vec());
        assert_eq!(seq.forced_token(), None);
    }

    #[test]
    fn reasoning_tokens_when_unclosed_or_absent() {
        // Never closed: every generated token is reasoning.
        let mut seq = thinking_sequence();
        push(&mut seq, 10, "still");
        push(&mut seq, 11, " going");
        assert_eq!(seq.reasoning_tokens(), 2);
        seq.update_time_info();
        let usage = seq.get_mut_group().get_usage();
        assert_eq!(usage.reasoning_tokens, 2);
        assert!(usage.reasoning_forced_close.is_none());
        // No think block at all.
        let mut seq = test_sequence(vec![1], None);
        push(&mut seq, 10, "plain");
        assert_eq!(seq.reasoning_tokens(), 0);
    }

    #[test]
    fn a_seeded_sequence_owns_its_rng() {
        use rand::Rng;
        let shared = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(0)));
        let plain = test_sequence(vec![1], Some(1.0));
        assert!(Arc::ptr_eq(&plain.rng(&shared), &shared));
        let draws = |seed| {
            let mut seq = test_sequence(vec![1], Some(1.0));
            seq.set_seed(seed);
            let rng = seq.rng(&shared);
            assert!(!Arc::ptr_eq(&rng, &shared));
            let mut rng = rng.lock().unwrap();
            (0..8).map(|_| rng.random::<u64>()).collect::<Vec<_>>()
        };
        assert_eq!(draws(7), draws(7));
        assert_ne!(draws(7), draws(8));
    }

    #[test]
    fn what_decides_the_pick_outside_the_model_is_part_of_the_sampling_description() {
        use crate::Constraint;
        let plain = test_sequence(vec![1], Some(1.0)).sampling_description();
        let mut seeded = test_sequence(vec![1], Some(1.0));
        seeded.set_seed(7);
        assert_ne!(seeded.sampling_description(), plain);
        let mut other = test_sequence(vec![1], Some(1.0));
        other.set_seed(8);
        assert_ne!(other.sampling_description(), seeded.sampling_description());

        let grammar = |c: Constraint| {
            let mut seq = test_sequence(vec![1], Some(1.0));
            seq.set_constraint(&c);
            seq.sampling_description()
        };
        assert_eq!(grammar(Constraint::None), plain, "no grammar adds nothing");
        let digits = grammar(Constraint::Regex("[0-9]+".into()));
        assert_ne!(digits, plain);
        assert_ne!(digits, grammar(Constraint::Regex("[a-z]+".into())));
        assert_ne!(digits, grammar(Constraint::Lark("[0-9]+".into())));
        assert_eq!(digits, grammar(Constraint::Regex("[0-9]+".into())));
    }

    #[test]
    fn a_sequences_run_names_what_it_was_admitted_under_and_whether_its_pick_can_be_replayed() {
        let run_of = |seed: Option<u64>| {
            let mut seq = test_sequence(vec![1, 2, 3], Some(1.0));
            seq.set_run_binding(
                crate::run_record::RunBinding {
                    identity_sha256: Some("i".repeat(64)),
                    adapter: Some("zen7-coder".into()),
                    ..Default::default()
                },
                None,
            );
            if let Some(seed) = seed {
                seq.set_seed(seed);
            }
            seq.update_time_info();
            let run = seq.get_mut_group().get_usage().run.unwrap();
            run
        };
        let unseeded = run_of(None);
        assert_eq!(unseeded.binding.adapter.as_deref(), Some("zen7-coder"));
        assert_eq!(unseeded.binding.identity_sha256, Some("i".repeat(64)));
        assert_eq!(unseeded.runtime_state, ["unseeded_sampling"]);
        assert!(run_of(Some(7)).runtime_state.is_empty());
    }

    #[test]
    fn a_requantization_between_admission_and_the_record_is_in_the_record() {
        let dir = tempfile::tempdir().unwrap();
        let file = |name: &str, bytes: &[u8]| {
            let path = dir.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let paths = crate::pipeline::LocalModelPaths::new(
            file("tokenizer.json", b"t"),
            file("config.json", b"c"),
            file("tokenizer_config.json", b"tc"),
            vec![file("model.safetensors", b"w")],
            crate::pipeline::AdapterPaths::None,
            None,
            None,
            None,
            None,
        );
        let measured =
            crate::pipeline::Measured::of(&paths, &[], None, None, Default::default()).unwrap();
        let admitted = measured.identity_sha256();
        let run_of = |measured: &std::sync::Arc<crate::pipeline::Measured>| {
            let mut seq = test_sequence(vec![1, 2, 3], None);
            seq.set_run_binding(
                crate::run_record::RunBinding {
                    identity_sha256: Some(admitted.clone()),
                    ..Default::default()
                },
                Some(measured.clone()),
            );
            seq.update_time_info();
            let run = seq.get_mut_group().get_usage().run.unwrap();
            run
        };
        assert_eq!(
            run_of(&measured).binding.identity_sha256,
            Some(admitted.clone())
        );
        measured.requantized(hanzo_quant::IsqType::Q4K);
        assert_eq!(
            run_of(&measured).binding.identity_sha256,
            Some(format!("{admitted}+{}", measured.identity_sha256())),
            "the run was admitted under one model and recorded under another"
        );
    }

    #[test]
    fn a_serial_sequence_does_not_speculate() {
        let mut seq = test_sequence(vec![1], None);
        assert!(seq.speculates());
        seq.set_serial(true);
        assert!(!seq.speculates());
    }

    #[test]
    fn drafts_accumulate_on_the_group() {
        let seq = test_sequence(vec![1], None);
        seq.record_drafts(4, 0);
        seq.record_drafts(0, 3);
        seq.record_drafts(4, 1);
        let usage = seq.get_mut_group().get_usage();
        assert_eq!((usage.draft_tokens, usage.draft_accepted), (8, 4));
    }

    #[test]
    fn a_stop_string_ends_the_text_before_it() {
        let mut seq = test_sequence(vec![1], None);
        seq.stop_strings = vec!["END".to_string()];
        assert_eq!(push(&mut seq, 10, "Hello "), None);
        assert_eq!(push(&mut seq, 11, "wor"), None);
        let stop = push(&mut seq, 12, "ld END more");
        assert_eq!(
            stop,
            Some(StopReason::StopString {
                stop_string_idx: 0,
                completion_bytes_pos: 12
            })
        );
        assert_eq!(completion(&seq), "Hello world ");
    }

    #[test]
    fn the_start_of_a_stop_string_is_held_until_the_next_token_decides_it() {
        let mut seq = test_sequence(vec![1], None);
        seq.stop_strings = vec!["END".to_string()];
        push(&mut seq, 10, "abc E");
        assert_eq!(completion(&seq), "abc ");
        assert!(push(&mut seq, 11, "ND").is_some());
        assert_eq!(completion(&seq), "abc ");

        // Not a stop string after all: the held text is released.
        let mut seq = test_sequence(vec![1], None);
        seq.stop_strings = vec!["END".to_string()];
        push(&mut seq, 10, "abc E");
        push(&mut seq, 11, "N");
        assert_eq!(completion(&seq), "abc ");
        push(&mut seq, 12, "x");
        assert_eq!(completion(&seq), "abc ENx");

        // The sequence ends for another reason: the held text is plain text.
        let mut seq = test_sequence(vec![1], None);
        seq.stop_strings = vec!["END".to_string()];
        push(&mut seq, 10, "abc E");
        assert_eq!(
            push_done(&mut seq, 11, "N", Some(StopReason::Length(2))),
            None
        );
        assert_eq!(completion(&seq), "abc EN");
        let mut seq = test_sequence(vec![1], None);
        seq.stop_strings = vec!["END".to_string()];
        push(&mut seq, 10, "abc E");
        push_done(&mut seq, 11, "</s>", Some(StopReason::Eos));
        assert_eq!(completion(&seq), "abc E");
    }

    #[test]
    fn stops_match_only_after_the_think_block() {
        let mut seq = thinking_sequence();
        seq.stop_strings = vec!["plan".to_string()];
        seq.stop_tokens = vec![7];
        assert_eq!(push(&mut seq, 10, "my plan"), None);
        assert_eq!(seq.is_done(7, None, 1024), None);
        assert_eq!(push(&mut seq, 11, "</think>"), None);
        assert_eq!(seq.is_done(7, None, 1024), Some(StopReason::StopTok(7)));
        assert!(push(&mut seq, 12, "the plan").is_some());
        assert_eq!(completion(&seq), "my plan</think>the ");
        seq.finalize_reasoning();
        assert_eq!(seq.get_response_content().as_deref(), Some("the "));
    }

    #[test]
    fn a_seeded_completion_reaches_the_parsers() {
        let mut seq = test_sequence(vec![1], None);
        seq.enable_reasoning(
            ReasoningMode::TagBased,
            Box::new(TagReasoningContext::new_think_tags()),
        );
        seq.seed_completion("<tool_call>\n<function=f>\n");
        push(&mut seq, 10, "</function>");
        assert_eq!(completion(&seq), "<tool_call>\n<function=f>\n</function>");
        seq.finalize_reasoning();
        assert_eq!(
            seq.get_response_content().as_deref(),
            Some("<tool_call>\n<function=f>\n</function>")
        );
    }

    #[test]
    fn an_errored_sequence_is_finished() {
        let seq = test_sequence(vec![1, 2, 3], None);
        assert!(!seq.is_finished_paged_attn());
        seq.set_state(SequenceState::Error);
        assert!(seq.is_finished_paged_attn());
    }
    use tokio::sync::mpsc::channel;

    fn make_test_sequence() -> Sequence {
        let (tx, _rx) = channel(1);
        let sampler =
            Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![]).unwrap();
        let group = Arc::new(Mutex::new(SequenceGroup::new(1, false, true, None)));

        Sequence::new_waiting(
            vec![1, 2, 3, 4, 5, 6, 7, 8],
            "prompt".to_string(),
            0,
            0,
            0,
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
            None, // input_videos
            None,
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

    #[test]
    fn prefill_v2_normal_sets_prefix_cache_len_for_multimodal_trimming() {
        let mut seq = make_test_sequence();
        seq.set_mm_features(vec![
            MultiModalFeature {
                identifier: "img:123".to_string(),
                offset: 0,
                length: 3,
            },
            MultiModalFeature {
                identifier: "img:456".to_string(),
                offset: 4,
                length: 3,
            },
            MultiModalFeature {
                identifier: "audio:789".to_string(),
                offset: 7,
                length: 1,
            },
        ]);

        let seq = seq.prefill_v2_normal(vec![], vec![7, 8], 4);

        assert_eq!(seq.prefix_cache_len(), 4);
        assert_eq!(seq.count_prefix_cached_mm_items_by_kind("img"), 1);
        assert_eq!(seq.count_prefix_cached_mm_items_by_kind("audio"), 0);
    }

    // Build a Sequence with `layers=1` (so `len()` reads `tokens.len()` instead
    // of panicking on an empty cache vec) and a `prompt_len`-token prompt.
    fn make_timed_sequence(prompt_len: usize) -> Sequence {
        let (tx, _rx) = channel(1);
        let sampler =
            Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![]).unwrap();
        let group = Arc::new(Mutex::new(SequenceGroup::new(1, false, false, None)));
        Sequence::new_waiting(
            (0..u32::try_from(prompt_len).unwrap()).collect(),
            "prompt".to_string(),
            0,
            0,
            1, // layers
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
            None,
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

    // avg_prompt_tok_per_sec must be derived from the REAL recorded prefill
    // wall-time, never the degenerate prompt_toks / prompt_toks * 1000 = 1000
    // placeholder. Regression guard for the pure-prefill (max_len=1) timing bug.
    #[test]
    fn prefill_rate_uses_recorded_elapsed_not_degenerate_placeholder() {
        use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
        let now_ms = || {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_millis()
        };

        // A recorded prefill duration yields the true rate: 512 tok / 0.366 s.
        {
            let mut seq = make_timed_sequence(512);
            seq.prompt_timestamp = Some(now_ms());
            seq.total_prompt_time = Some(366);
            seq.step_start_instant = None;
            seq.update_time_info();
            let usage = seq.get_mut_group().get_usage();
            let expected = 512.0 / 0.366; // ~1398.9 t/s
            assert!(
                (usage.avg_prompt_tok_per_sec - expected).abs() < 1.0,
                "prefill rate must derive from recorded elapsed (~{expected}), got {}",
                usage.avg_prompt_tok_per_sec
            );
            // ... and must NOT be the phantom ~1000 constant.
            assert!(
                (usage.avg_prompt_tok_per_sec - 1000.0).abs() > 100.0,
                "prefill rate collapsed to the ~1000 placeholder: {}",
                usage.avg_prompt_tok_per_sec
            );
        }

        // The fix's core guarantee: once prefill time is recorded at the first
        // token (before response construction), the reported rate is IMMUNE to
        // post-forward overhead (detokenization, response build). A fast prefill
        // recorded up front, followed by a large response-build delay, must still
        // report the real prefill rate -- not prefill+overhead (which is exactly
        // how the number decays toward ~1000 on fast backends).
        {
            let mut seq = make_timed_sequence(512);
            seq.prompt_timestamp = Some(now_ms());
            seq.total_prompt_time = Some(366); // recorded at first token
            seq.step_start_instant = Some(Instant::now()); // in-flight, must be ignored
            std::thread::sleep(Duration::from_millis(150)); // response-build overhead
            seq.update_time_info();
            let usage = seq.get_mut_group().get_usage();
            assert!(
                (usage.avg_prompt_tok_per_sec - 512.0 / 0.366).abs() < 5.0,
                "recorded prefill must win over the in-flight fallback, got {}",
                usage.avg_prompt_tok_per_sec
            );
        }

        // Documents the exact failure mode the fix prevents. When the measured
        // "prefill time" (ms) equals the prompt length -- which is what the old
        // fallback yields on fast backends where the forward is dwarfed by the
        // fixed post-forward overhead, ~1 ms per prompt token -- the rate
        // collapses to exactly prompt_toks / prompt_toks * 1000 = 1000.000, the
        // phantom placeholder, independent of the real prefill throughput.
        {
            let mut group = SequenceGroup::new(1, false, false, None);
            group.total_prompt_toks = 512;
            group.total_prompt_time = 512; // ms == tokens -> degenerate
            group.total_toks = 513;
            group.total_completion_time = 1;
            group.total_time = 513;
            let usage = group.get_usage();
            assert_eq!(
                usage.avg_prompt_tok_per_sec, 1000.0,
                "time_ms == prompt_toks must expose the degenerate 1000 placeholder"
            );
        }
    }

    fn push_completion_choice(group: &mut SequenceGroup) {
        group.completion_choices.push((
            0.0,
            CompletionChoice {
                finish_reason: "stop".to_string(),
                index: group.completion_choices.len(),
                text: "hi".to_string(),
                logprobs: None,
            },
        ));
    }

    fn dummy_completion_response(group: &SequenceGroup) -> CompletionResponse {
        CompletionResponse {
            id: "0".to_string(),
            choices: group.get_completion_choices(),
            created: 0,
            model: "test".to_string(),
            system_fingerprint: SYSTEM_FINGERPRINT.to_string(),
            object: "text_completion".to_string(),
            usage: group.get_usage(),
        }
    }

    #[test]
    fn a_group_reports_the_run_of_every_choice_and_the_last_report_of_each_wins() {
        use crate::run_record::{ChoiceRun, RunRecord};
        let mut group = SequenceGroup::new(2, false, true, None);
        assert!(group.get_usage().run.is_none(), "no choice, no record");

        let report = |group: &mut SequenceGroup, index: usize, tokens: &[u32]| {
            group.record_run(index, tokens, 2, false, |run| run);
        };
        report(&mut group, 1, &[1, 2, 9, 9]);
        let one = group.get_usage().run.expect("one choice reported");
        assert_eq!(
            (one.prompt_tokens, one.output_tokens, one.rounds),
            (2, 2, 1)
        );

        // The same choice reports again with a longer output: it extends, it does not add.
        report(&mut group, 1, &[1, 2, 9, 9, 9]);
        let longer = group.get_usage().run.unwrap();
        assert_eq!(longer.output_tokens, 3);
        assert_eq!(
            longer,
            RunRecord::of_choices(&[ChoiceRun::of(1, &[1, 2, 9, 9, 9], 2)]).unwrap()
        );

        report(&mut group, 0, &[1, 2, 8]);
        let both = group.get_usage().run.unwrap();
        assert_eq!((both.prompt_tokens, both.output_tokens), (4, 4));
        assert_ne!(both.output_ids_sha256, longer.output_ids_sha256);
    }

    #[test]
    fn a_group_names_the_state_that_shaped_its_run() {
        let mut group = SequenceGroup::new(1, false, true, None);
        group.record_run(0, &[1, 2, 3], 2, false, |run| run);
        assert!(group.get_usage().run.unwrap().runtime_state.is_empty());
        group.execution_trace.lsa_active = true;
        group.execution_trace.passes_requested = 4;
        let run = group.get_usage().run.unwrap();
        assert_eq!(run.runtime_state, ["lsa", "passes"]);
    }

    #[test]
    fn the_media_flag_of_a_run_only_rises() {
        let mut group = SequenceGroup::new(1, false, true, None);
        group.record_run(0, &[1, 2, 3], 2, true, |run| run);
        group.record_run(0, &[1, 2, 3, 4], 2, false, |run| run);
        assert!(group.get_usage().run.unwrap().unhashed_input);
    }

    #[tokio::test]
    async fn completion_done_sent_once_and_gated_below_target() {
        let mut group = SequenceGroup::new(2, false, false, None);
        let (tx, mut rx) = channel::<Response>(8);

        // One of two choices: below target, nothing delivered.
        push_completion_choice(&mut group);
        let resp = dummy_completion_response(&group);
        group
            .maybe_send_completion_done_response(resp, tx.clone())
            .await
            .unwrap();
        assert!(rx.try_recv().is_err(), "must not deliver below n_choices");

        // Second choice reaches target: exactly one CompletionDone.
        push_completion_choice(&mut group);
        let resp = dummy_completion_response(&group);
        group
            .maybe_send_completion_done_response(resp, tx.clone())
            .await
            .unwrap();
        assert!(matches!(rx.try_recv(), Ok(Response::CompletionDone(_))));

        // A stray re-run must not deliver a second terminal response.
        push_completion_choice(&mut group);
        let resp = dummy_completion_response(&group);
        group
            .maybe_send_completion_done_response(resp, tx.clone())
            .await
            .unwrap();
        assert!(rx.try_recv().is_err(), "must deliver CompletionDone once");
    }

    #[tokio::test]
    async fn completion_done_delivers_after_n_choices_decrement() {
        // An errored sequence decrements n_choices; the survivors must still
        // deliver rather than latch open forever (the `>=` gate).
        let mut group = SequenceGroup::new(2, false, false, None);
        let (tx, mut rx) = channel::<Response>(8);

        push_completion_choice(&mut group);
        group.n_choices -= 1; // simulate set_state(Error) on the sibling seq

        let resp = dummy_completion_response(&group);
        group
            .maybe_send_completion_done_response(resp, tx.clone())
            .await
            .unwrap();
        assert!(matches!(rx.try_recv(), Ok(Response::CompletionDone(_))));
    }
}
