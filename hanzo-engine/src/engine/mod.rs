use crate::{
    distributed,
    paged_attention::block_hash::compute_block_hashes,
    pipeline::{
        llg::{constraint_from_llg_grammar, llg_grammar_from_constraint},
        text_models_inputs_processor::PagedAttentionMeta,
        CacheBackendMetadata, CacheInstruction,
    },
    prefix_cacher::PrefixCacheManagerV2,
    response::CompletionChoice,
    scheduler::{Scheduler, SchedulerOutput},
    search::{self, rag::SearchPipeline},
    sequence::{SeqStepType, StopReason},
    tools, CompletionResponse, SchedulerConfig, DEBUG,
};
use hanzo_quant::RingConfig;
use interprocess::local_socket::{traits::Listener, ListenerOptions};
use llguidance::ParserFactory;
pub use logger::{Beat, IntervalLogger, Load, Phase, PrefixMode, PrefixStats};
use rand::SeedableRng;
use rand_isaac::Isaac64Rng;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fmt,
    io::{BufWriter, Write},
    net::TcpListener,
    ops::Deref,
    str::FromStr,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, LazyLock,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use tokio::{
    select,
    sync::{
        mpsc::{error::TryRecvError, Receiver, Sender},
        Mutex, Notify,
    },
    task::JoinHandle,
};

use crate::{
    get_mut_arcmutex, handle_pipeline_forward_error,
    pipeline::{ModelCategory, Pipeline},
    request::Request,
    response::{ChatCompletionResponse, Choice, ResponseMessage},
    sequence::{SequenceRecognizer, SequenceState},
    Constraint,
};

mod add_request;
pub(crate) mod agentic_loop;
pub mod ledger;
pub use agentic_loop::DEFAULT_MAX_TOOL_ROUNDS;
pub(crate) mod agentic_session;
mod file_tools;
mod logger;
mod tool_dispatch;

pub enum EngineInstruction {
    Terminate,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Embedding model used for ranking web search results internally.
pub enum SearchEmbeddingModel {
    #[default]
    #[serde(rename = "embedding_gemma")]
    EmbeddingGemma300M,
}

impl SearchEmbeddingModel {
    pub fn hf_model_id(&self) -> &'static str {
        match self {
            Self::EmbeddingGemma300M => "google/embeddinggemma-300m",
        }
    }

    pub fn variants() -> &'static [&'static str] {
        &["embedding_gemma"]
    }
}

impl fmt::Display for SearchEmbeddingModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmbeddingGemma300M => f.write_str("embedding_gemma"),
        }
    }
}

impl FromStr for SearchEmbeddingModel {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "embedding_gemma" => Ok(Self::EmbeddingGemma300M),
            other => Err(format!(
                "Unknown search embedding model `{other}`. Supported values: {}",
                Self::variants().join(", ")
            )),
        }
    }
}

const SEED: u64 = 0;
/// Minimum interval between repeated hot-loop backpressure warnings.
const BACKPRESSURE_WARN_INTERVAL_SECS: u64 = 5;
/// Brief yield duration when the engine loop makes zero forward progress (e.g. saturated
/// recurrent pool with no active decode/prefill), preventing 100% CPU busy-spinning while
/// keeping active decode/prefill completely untouched.
const EMPTY_STEP_BACKOFF: Duration = Duration::from_millis(5);

/// Monotonic process-local epoch for lock-free warning rate limiters.
static WARN_RATE_LIMIT_EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Lock-free rate limiter for hot-loop warning logs.
///
/// Emits the first event immediately and suppresses subsequent events until at least
/// `interval_ms` milliseconds have elapsed, returning the exact count of suppressed
/// events on the next permitted emission.
pub(crate) struct WarnRateLimiter {
    /// Monotonic timestamp (ms since `WARN_RATE_LIMIT_EPOCH`, biased by +1 so `0` means never emitted).
    last_emit_ms: AtomicU64,
    /// Events suppressed since the previous permitted emission.
    suppressed: AtomicU64,
    interval_ms: u64,
}

impl WarnRateLimiter {
    /// Create a rate limiter with an interval in seconds (const-constructible for `static`s).
    pub(crate) const fn from_secs(secs: u64) -> Self {
        Self {
            last_emit_ms: AtomicU64::new(0),
            suppressed: AtomicU64::new(0),
            interval_ms: secs.saturating_mul(1000),
        }
    }

    #[cfg(test)]
    pub(crate) fn new(interval: Duration) -> Self {
        Self {
            last_emit_ms: AtomicU64::new(0),
            suppressed: AtomicU64::new(0),
            interval_ms: u64::try_from(interval.as_millis()).unwrap_or(u64::MAX),
        }
    }

    /// Check whether a warning may be emitted now using the process-local monotonic clock.
    /// Returns `Some(suppressed)` when allowed, or `None` when suppressed.
    #[inline]
    pub(crate) fn check(&self) -> Option<u64> {
        let now_ms = u64::try_from(WARN_RATE_LIMIT_EPOCH.elapsed().as_millis()).unwrap_or(u64::MAX);
        self.check_at(now_ms)
    }

    /// Deterministic timestamp-injected variant for lock-free checking and unit tests.
    #[inline]
    pub(crate) fn check_at(&self, now_ms: u64) -> Option<u64> {
        let stamped = now_ms.saturating_add(1);
        loop {
            let last = self.last_emit_ms.load(Ordering::Relaxed);
            if last != 0 && stamped.saturating_sub(last) < self.interval_ms {
                self.suppressed.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            if self
                .last_emit_ms
                .compare_exchange(last, stamped, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                return Some(self.suppressed.swap(0, Ordering::AcqRel));
            }
        }
    }

    #[cfg(test)]
    fn pending_suppressed(&self) -> u64 {
        self.suppressed.load(Ordering::Relaxed)
    }
}

static RECURRENT_POOL_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static RECURRENT_PREFIX_SNAPSHOT_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
static KV_FALLBACK_REQUEUE_WARN_LIMITER: WarnRateLimiter =
    WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);

/// Decide whether the engine loop should yield briefly after a zero-progress scheduling tick.
///
/// - Normal active forward steps reset `consecutive_empty_steps` to `0` and never call this.
/// - When active sequences exist (`has_active == true`), the first requeue retries immediately
///   (0 ms) so decode or in-progress prefill runs on the very next tick; backoff only kicks in
///   if 2+ consecutive ticks produce zero forward work.
/// - When no active sequences exist (`has_active == false`), backs off immediately so a
///   saturated pool with requeued waiting prompts never busy-spins at 100% CPU.
#[inline]
fn should_backoff_empty_step(has_active: bool, consecutive_empty_steps: u32) -> bool {
    !has_active || consecutive_empty_steps >= 2
}
/// Terminate all sequences on the next scheduling step. Be sure to reset this.
/// This is a global flag for terminating all engines at once (e.g., Ctrl+C).
pub static TERMINATE_ALL_NEXT_STEP: AtomicBool = AtomicBool::new(false);

/// Engine-specific termination flags, per Engine thread ID.
static ENGINE_TERMINATE_FLAGS: LazyLock<
    std::sync::Mutex<HashMap<std::thread::ThreadId, Arc<AtomicBool>>>,
> = LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// Get or create a termination flag for the current engine thread.
pub fn get_engine_terminate_flag() -> Arc<AtomicBool> {
    let thread_id = std::thread::current().id();
    let mut flags = ENGINE_TERMINATE_FLAGS.lock().unwrap();
    flags
        .entry(thread_id)
        .or_insert_with(|| Arc::new(AtomicBool::new(false)))
        .clone()
}

/// Check if the current engine should terminate sequences.
pub fn should_terminate_engine_sequences() -> bool {
    // Check global flag first
    if TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
        return true;
    }
    // Then check engine-specific flag
    let thread_id = std::thread::current().id();
    if let Ok(flags) = ENGINE_TERMINATE_FLAGS.lock() {
        if let Some(flag) = flags.get(&thread_id) {
            return flag.load(Ordering::SeqCst);
        }
    }
    false
}

/// Reset termination flags for the current engine.
pub fn reset_engine_terminate_flag() {
    let thread_id = std::thread::current().id();
    if let Ok(flags) = ENGINE_TERMINATE_FLAGS.lock() {
        if let Some(flag) = flags.get(&thread_id) {
            flag.store(false, Ordering::SeqCst);
        }
    }
}

/// Engine instructions, per Engine (Hanzo) ID.
pub static ENGINE_INSTRUCTIONS: LazyLock<
    std::sync::Mutex<HashMap<usize, Option<EngineInstruction>>>,
> = LazyLock::new(|| std::sync::Mutex::new(HashMap::new()));

/// FNV-1a fingerprint over the model's stable shape identity, folded into every
/// spilled `.kv` payload so a cold start reading a foreign model's spill dir
/// rejects the entry instead of restoring mismatched KV. Distinguishes models by
/// layer count, max context, activation dtype, sliding window, and (when
/// available) hidden size and attention head dims.
fn model_fingerprint(meta: &crate::pipeline::GeneralMetadata) -> u64 {
    fn mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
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
    h
}

/// Move a sequence on after its prompt step. A one-shot sequence (an image) is done. A sequence
/// the prompt step itself finished (a one-token budget, or EOS first) stays finished; only a
/// running one goes on to decode.
fn after_prompt_step(seq: &crate::sequence::Sequence) {
    match seq.sequence_stepping_type() {
        SeqStepType::OneShot => seq.set_state(SequenceState::Done(StopReason::GeneratedImage)),
        SeqStepType::PromptAndDecode => {
            if seq.is_running() || matches!(seq.getstate(), SequenceState::RunningPrefillPrompt) {
                seq.set_state(SequenceState::RunningCompletion)
            }
        }
    }
}

pub struct Engine {
    tx: Sender<Request>,
    rx: Arc<Mutex<Receiver<Request>>>,
    pipeline: Arc<Mutex<dyn Pipeline>>,
    search_pipeline: Arc<Mutex<Option<SearchPipeline>>>,
    search_callback: Option<Arc<search::SearchCallback>>,
    tool_callbacks: tools::ToolCallbacksWithTools,
    scheduler: Arc<Mutex<dyn Scheduler>>,
    id: Arc<Mutex<usize>>,
    no_kv_cache: bool,
    prefix_cacher: Arc<Mutex<PrefixCacheManagerV2>>,
    is_debug: bool,
    disable_eos_stop: bool,
    throughput_logging_enabled: bool,
    logger: Arc<IntervalLogger>,
    handles: Arc<Mutex<Vec<JoinHandle<()>>>>,
    pending_notify: Arc<Notify>,
    pub(crate) session_store: Arc<std::sync::Mutex<agentic_session::AgenticSessionStore>>,
    pub(crate) file_store: crate::files::FileStore,
}

impl Drop for Engine {
    fn drop(&mut self) {
        for handle in &*get_mut_arcmutex!(self.handles) {
            handle.abort();
        }
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        tx: Sender<Request>,
        rx: Receiver<Request>,
        pipeline: Arc<Mutex<dyn Pipeline>>,
        config: SchedulerConfig,
        mut no_kv_cache: bool,
        mut no_prefix_cache: bool,
        prefix_cache_n: usize,
        disable_eos_stop: bool,
        throughput_logging_enabled: bool,
        search_embedding_model: Option<SearchEmbeddingModel>,
        search_callback: Option<Arc<search::SearchCallback>>,
        tool_callbacks: tools::ToolCallbacksWithTools,
        logger: Arc<IntervalLogger>,
        session_store: Arc<std::sync::Mutex<agentic_session::AgenticSessionStore>>,
        file_store: crate::files::FileStore,
    ) -> anyhow::Result<Self> {
        let pipeline_meta = get_mut_arcmutex!(pipeline).get_metadata();
        no_kv_cache |= pipeline_meta.no_kv_cache;

        no_prefix_cache = no_prefix_cache
            || no_kv_cache
            || pipeline_meta.no_prefix_cache
            || pipeline_meta.qsa_unlimited_window_active()
            || prefix_cache_n == 0
            // PP workers are stateless across requests; a reused prefix on the head would leave
            // the workers without the corresponding KV, desyncing offsets from cache lengths.
            || crate::pipeline_parallel::use_pipeline_parallel();

        let search_pipeline = match search_embedding_model {
            Some(search_embedding_model) => Some(SearchPipeline::new(
                search_embedding_model,
                &get_mut_arcmutex!(pipeline).device(),
            )?),
            None => None,
        };

        let max_num_seqs = config.max_seqs();
        let scheduler = config.into_scheduler();
        let pad_token = get_mut_arcmutex!(pipeline)
            .get_processor()
            .embedding_pad_token();
        if let Some(pad_token) = pad_token {
            get_mut_arcmutex!(scheduler).enable_embedding_padding(pad_token);
        }

        // Configure prefix caching on the scheduler based on the global no_prefix_cache flag
        // This ensures PagedAttention prefix caching respects the same setting
        get_mut_arcmutex!(scheduler).set_prefix_caching_enabled(!no_prefix_cache);
        logger.set_prefix_mode(match get_mut_arcmutex!(scheduler).block_size() {
            _ if no_prefix_cache => PrefixMode::Off,
            Some(block_size) => PrefixMode::Blocks(block_size),
            None => PrefixMode::Sequence,
        });

        let has_paged_attention = get_mut_arcmutex!(scheduler).kv_cache_manager().is_some();

        // Bound hybrid recurrent-state pool capacity to available VRAM headroom + `max_num_seqs`
        // so concurrent bursts queue cleanly in `scheduler.waiting` instead of OOM-failing during
        // unbounded pool doubling.
        if !no_kv_cache && has_paged_attention {
            let env_override = crate::engine_env_var(
                "ENGINE_RECURRENT_POOL_MAX_SLOTS",
                "HANZO_RECURRENT_POOL_MAX_SLOTS",
            )
            .ok()
            .and_then(|raw| raw.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1);

            let bounded_cap = {
                let pipeline_guard = get_mut_arcmutex!(pipeline);
                if pipeline_guard.has_hybrid_cache() {
                    let device = pipeline_guard.device();
                    let mut hybrid_cache = pipeline_guard.cache().hybrid();
                    let per_slot = hybrid_cache.per_slot_recurrent_bytes();
                    let current_slots = hybrid_cache.min_recurrent_capacity();
                    let available_vram = if device.is_cpu() {
                        usize::MAX
                    } else {
                        crate::MemoryUsage
                            .query(&device)
                            .map(|m| m.available())
                            .unwrap_or(usize::MAX)
                    };
                    let cap = crate::kv_cache::compute_safe_recurrent_pool_cap(
                        available_vram,
                        per_slot,
                        current_slots,
                        max_num_seqs,
                        env_override,
                    );
                    hybrid_cache.set_max_recurrent_slots(Some(cap));
                    tracing::info!(
                        max_recurrent_slots = cap,
                        max_num_seqs,
                        per_slot_mib = per_slot / (1024 * 1024),
                        current_slots,
                        "Configured bounded hybrid recurrent-state pool capacity"
                    );
                    Some(cap)
                } else {
                    None
                }
            };
            if let Some(cap) = bounded_cap {
                get_mut_arcmutex!(scheduler).set_max_recurrent_slots(Some(cap));
            }
        }

        // Build the prefix cacher, optionally attaching a disk-backed KV spill
        // store. Opt in via ENGINE_KV_SPILL_DIR (budget via ENGINE_KV_SPILL_BUDGET_MB,
        // default 4096). When unset the cacher is in-memory only and behaves exactly
        // as before. On attach we repopulate the hottest prefixes from a prior run,
        // so sessions and agent prefixes survive a process restart.
        let mut prefix_cacher =
            PrefixCacheManagerV2::new(prefix_cache_n, no_prefix_cache, has_paged_attention);
        if !no_prefix_cache {
            let spill_dir = crate::engine_env_var("ENGINE_KV_SPILL_DIR", "KV_SPILL_DIR")
                .or_else(|_| std::env::var("HANZO_KV_SPILL_DIR"));
            if let Ok(dir) = spill_dir {
                let dir = dir.trim();
                if !dir.is_empty() {
                    let budget_mb =
                        crate::engine_env_var("ENGINE_KV_SPILL_BUDGET_MB", "KV_SPILL_BUDGET_MB")
                            .or_else(|_| std::env::var("HANZO_KV_SPILL_BUDGET_MB"))
                            .ok()
                            .and_then(|s| s.trim().parse::<u64>().ok())
                            .unwrap_or(4096);
                    match crate::disk_kv_cache::DiskKvCache::new(dir, budget_mb) {
                        Ok(disk) => {
                            // Validation context for untrusted `.kv` payloads: model
                            // fingerprint + bounds (max layers/context, disk budget).
                            let (device, limits) = {
                                let pipeline = get_mut_arcmutex!(pipeline);
                                let meta = pipeline.get_metadata();
                                let limits = crate::kv_cache::RestoreLimits {
                                    fingerprint: model_fingerprint(&meta),
                                    max_layers: meta.num_hidden_layers,
                                    max_seq_len: meta.max_seq_len,
                                    max_payload_bytes: disk.budget_bytes(),
                                };
                                (pipeline.device(), limits)
                            };
                            prefix_cacher = prefix_cacher.with_disk_cache(disk, limits);
                            match prefix_cacher.restore_from_disk(&device) {
                                Ok(n) if n > 0 => tracing::info!(
                                    "Restored {n} KV prefix(es) from disk spill dir {dir}"
                                ),
                                Ok(_) => {}
                                Err(e) => tracing::warn!("KV spill restore failed: {e}"),
                            }
                        }
                        Err(e) => tracing::warn!("Could not open KV spill dir {dir}: {e}"),
                    }
                }
            }
        }

        Ok(Self {
            tx,
            rx: Arc::new(Mutex::new(rx)),
            pipeline,
            search_pipeline: Arc::new(Mutex::new(search_pipeline)),
            search_callback,
            tool_callbacks,
            scheduler: scheduler.clone(),
            id: Arc::new(Mutex::new(0)),
            no_kv_cache,
            prefix_cacher: Arc::new(Mutex::new(prefix_cacher)),
            is_debug: DEBUG.load(Ordering::Relaxed),
            disable_eos_stop,
            throughput_logging_enabled,
            logger,
            handles: Arc::new(Mutex::new(Vec::new())),
            pending_notify: Arc::new(Notify::new()),
            session_store,
            file_store,
        })
    }

    /// Returns the maximum supported sequence length for the underlying model, if applicable.
    #[allow(dead_code)]
    pub fn max_sequence_length(&self) -> Option<usize> {
        let pipeline = get_mut_arcmutex!(self.pipeline);
        let category = pipeline.category();

        if matches!(
            category,
            ModelCategory::Diffusion | ModelCategory::Speech | ModelCategory::Audio
        ) {
            None
        } else {
            Some(pipeline.get_metadata().max_seq_len)
        }
    }

    pub async fn run(self: Arc<Self>) {
        if self.throughput_logging_enabled {
            self.logger.enable_logging();
        }

        let rng = Arc::new(std::sync::Mutex::new(Isaac64Rng::seed_from_u64(SEED)));
        let mut last_completion_ids: Vec<usize> = vec![];
        let mut consecutive_empty_steps: u32 = 0;
        'lp: loop {
            self.logger.beat(Phase::Loop);
            let should_terminate = || {
                matches!(
                    ENGINE_INSTRUCTIONS
                        .lock()
                        .expect("`ENGINE_INSTRUCTIONS` was poisoned")
                        .get(get_mut_arcmutex!(self.id).deref()),
                    Some(Some(EngineInstruction::Terminate))
                )
            };

            if should_terminate() {
                self.replicate_request_to_daemons(&Request::Terminate);
                break 'lp;
            }

            let mut channel_disconnected = false;
            loop {
                let next_request = {
                    let mut rx = self.rx.lock().await;
                    rx.try_recv()
                };

                match next_request {
                    Ok(request) => {
                        self.replicate_request_to_daemons(&request);
                        if matches!(request, Request::Terminate) {
                            break 'lp;
                        }
                        self.clone().handle_request(request).await;
                    }
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        channel_disconnected = true;
                        break;
                    }
                }
            }

            if channel_disconnected {
                break 'lp;
            }

            let scheduler_idle = {
                let mut scheduler = get_mut_arcmutex!(self.scheduler);
                // Reap any errored/finished sequences before checking idle or scheduling
                // (covers early `continue 'lp` jumps from `handle_pipeline_forward_error!`).
                self.reap_finished_sequences(&mut *scheduler);
                self.publish(&*scheduler);
                scheduler.waiting_len() == 0 && scheduler.running_len() == 0
            };

            if scheduler_idle {
                consecutive_empty_steps = 0;
                if should_terminate() {
                    self.replicate_request_to_daemons(&Request::Terminate);
                    break 'lp;
                }
                self.logger.beat(Phase::Idle);
                enum WaitEvent {
                    Request(Option<Request>),
                    Wake,
                }
                let wait_for_request = async {
                    let mut rx = self.rx.lock().await;
                    rx.recv().await
                };
                tokio::pin!(wait_for_request);
                let wait_for_wake = self.pending_notify.notified();
                tokio::pin!(wait_for_wake);

                let event = select! {
                    res = &mut wait_for_request => WaitEvent::Request(res),
                    _ = &mut wait_for_wake => WaitEvent::Wake,
                };

                match event {
                    WaitEvent::Request(Some(request)) => {
                        self.replicate_request_to_daemons(&request);
                        if matches!(request, Request::Terminate) {
                            break 'lp;
                        }
                        self.clone().handle_request(request).await;
                        continue;
                    }
                    WaitEvent::Request(None) => break 'lp,
                    WaitEvent::Wake => {
                        continue;
                    }
                }
            }

            if TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
                self.replicate_request_to_daemons(&Request::TerminateAllSeqsNextStep);
            }

            let run_start = Instant::now();
            let mut scheduler = get_mut_arcmutex!(self.scheduler);
            let scheduled = scheduler.schedule(&self.logger);

            match scheduled {
                SchedulerOutput::DefaultScheduler {
                    output: mut scheduled,
                } => {
                    if !scheduled.completion.is_empty() {
                        consecutive_empty_steps = 0;
                        let current_completion_ids: Vec<usize> =
                            scheduled.completion.iter().map(|seq| *seq.id()).collect();
                        self.logger.beat(Phase::Decode);
                        let res = {
                            let mut pipeline = get_mut_arcmutex!(self.pipeline);
                            let pre_op = if !self.no_kv_cache
                                && last_completion_ids != current_completion_ids
                            {
                                CacheInstruction::In
                            } else {
                                CacheInstruction::Nothing
                            };
                            let post_op = if !self.no_kv_cache {
                                CacheInstruction::Out
                            } else {
                                CacheInstruction::Reset {
                                    load_preallocated_cache: false,
                                    reset_non_granular: false,
                                }
                            };

                            let return_raw_logits = scheduled.completion[0].return_raw_logits;
                            assert!(
                                scheduled
                                    .completion
                                    .iter()
                                    .all(|seq| seq.return_raw_logits == return_raw_logits),
                                "All sequences must either return raw logits, or not."
                            );

                            pipeline
                                .step(
                                    &mut scheduled.completion,
                                    false,
                                    return_raw_logits,
                                    &mut *get_mut_arcmutex!(self.prefix_cacher),
                                    self.disable_eos_stop,
                                    rng.clone(),
                                    CacheBackendMetadata::DefaultInstructions { pre_op, post_op },
                                )
                                .await
                        };

                        handle_pipeline_forward_error!(
                            "completion step",
                            res,
                            &mut scheduled.completion,
                            self.pipeline,
                            'lp,
                            self.prefix_cacher
                        );
                        self.logger.beat(Phase::Loop);

                        self.logger.add_tokens_processed(scheduled.completion.len());

                        last_completion_ids = current_completion_ids;
                    }

                    if !scheduled.prompt.is_empty() {
                        consecutive_empty_steps = 0;
                        // Mirror the paged-attn arm: prime timing fields before step()
                        // so update_time_info called from inside sampling sees them.
                        let pre_step_now = SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .expect("Time travel has occurred!")
                            .as_millis();
                        for seq in scheduled.prompt.iter_mut() {
                            seq.prompt_timestamp = Some(pre_step_now);
                            seq.set_step_start_instant();
                        }

                        self.logger.beat(Phase::Prefill);
                        let prompt_exec_time = {
                            let mut pipeline = get_mut_arcmutex!(self.pipeline);

                            // Run the prompt seqs
                            let post_op = if !self.no_kv_cache {
                                CacheInstruction::Out
                            } else {
                                CacheInstruction::Reset {
                                    load_preallocated_cache: false,
                                    reset_non_granular: false,
                                }
                            };

                            let return_raw_logits = scheduled.prompt[0].return_raw_logits;
                            assert!(
                                scheduled
                                    .prompt
                                    .iter()
                                    .all(|seq| seq.return_raw_logits == return_raw_logits),
                                "All sequences must either return raw logits, or not."
                            );

                            // This comes from prefix caching
                            // The invariant where all token offsets are the same is handled by the scheduler
                            let pre_op = if scheduled.prompt[0].token_offset() != 0 {
                                CacheInstruction::In
                            } else {
                                CacheInstruction::Reset {
                                    load_preallocated_cache: true,
                                    reset_non_granular: false,
                                }
                            };

                            pipeline
                                .step(
                                    &mut scheduled.prompt,
                                    true,
                                    return_raw_logits,
                                    &mut *get_mut_arcmutex!(self.prefix_cacher),
                                    self.disable_eos_stop,
                                    rng.clone(),
                                    CacheBackendMetadata::DefaultInstructions { pre_op, post_op },
                                )
                                .await
                        };

                        let prompt_exec_time = handle_pipeline_forward_error!(
                            "prompt step",
                            prompt_exec_time,
                            &mut scheduled.prompt,
                            self.pipeline,
                            'lp,
                            self.prefix_cacher
                        );
                        self.logger.beat(Phase::Loop);

                        let total_processed_tokens: usize = scheduled
                            .prompt
                            .iter()
                            .map(|seq| seq.get_toks().len())
                            .sum();
                        self.logger.add_tokens_processed(total_processed_tokens);

                        for seq in scheduled.prompt.iter_mut() {
                            after_prompt_step(seq);
                            let now = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .expect("Time travel has occurred!")
                                .as_millis();
                            #[allow(clippy::cast_precision_loss)]
                            let prompt_tok_per_sec =
                                seq.len() as f32 / prompt_exec_time.as_secs_f32();
                            seq.prompt_tok_per_sec = prompt_tok_per_sec;
                            seq.prompt_timestamp = Some(now);
                            // Fallback only: sampling records prefill time at the first
                            // token (before response build). Set here only if a pipeline
                            // never reached that path, so we don't clobber the real value.
                            if seq.total_prompt_time.is_none() {
                                seq.total_prompt_time = Some(prompt_exec_time.as_millis());
                            }
                            seq.step_start_instant = None;
                        }
                        last_completion_ids = vec![];
                    }

                    if self.is_debug {
                        let ms_from_last_run = run_start.elapsed().as_secs_f64();
                        let total_len = scheduled.prompt.len() + scheduled.completion.len();
                        if total_len > 0 {
                            let prompt_lengths = scheduled
                                .prompt
                                .iter()
                                .map(|seq| seq.len().to_string())
                                .collect::<Vec<_>>()
                                .join(", ");

                            let completion_lengths = scheduled
                                .completion
                                .iter()
                                .map(|seq| seq.len().to_string())
                                .collect::<Vec<_>>()
                                .join(", ");

                            tracing::info!(
                                "Prompt[{}] Completion[{}] - {}ms",
                                prompt_lengths,
                                completion_lengths,
                                ms_from_last_run * 1000.,
                            );
                        }
                    }
                }
                SchedulerOutput::PagedAttention { mut output } => {
                    // Release any recurrent slots freed by preemptions during `schedule()`
                    // immediately so newly admitted prompts can reuse them without growing.
                    {
                        let preempted_slots = scheduler.take_preempted_recurrent_indices();
                        if !preempted_slots.is_empty() {
                            let pipeline = get_mut_arcmutex!(self.pipeline);
                            if !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache() {
                                let mut hybrid_cache = pipeline.cache().hybrid();
                                for idx in preempted_slots {
                                    hybrid_cache.free_seq(idx);
                                }
                            }
                        }
                    }

                    if !output.scheduled.is_empty() {
                        let is_prompt = get_mut_arcmutex!(output.scheduled[0]).is_prompt();

                        // Allocate hybrid recurrent-state slots on admission (never eagerly on
                        // arrival). If the pool has hit its VRAM/capacity ceiling, cleanly requeue
                        // overflow prompts back into `scheduler.waiting` instead of OOM-failing.
                        if is_prompt {
                            let has_hybrid = {
                                let pipeline = get_mut_arcmutex!(self.pipeline);
                                !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache()
                            };
                            if has_hybrid {
                                let mut admitted = Vec::with_capacity(output.scheduled.len());
                                let mut deferred_ids = Vec::new();
                                let mut new_slot_cap = None;
                                {
                                    let pipeline = get_mut_arcmutex!(self.pipeline);
                                    let mut hybrid_cache = pipeline.cache().hybrid();
                                    for seq in output.scheduled.drain(..) {
                                        let mut seq_guard = get_mut_arcmutex!(seq);
                                        if seq_guard.recurrent_state_idx().is_none() {
                                            if let Some(slot_idx) = hybrid_cache.allocate_seq() {
                                                seq_guard.set_recurrent_state_idx(Some(slot_idx));
                                                drop(seq_guard);
                                                admitted.push(seq);
                                            } else {
                                                deferred_ids.push(*seq_guard.id());
                                                new_slot_cap = Some(
                                                    hybrid_cache
                                                        .effective_recurrent_capacity()
                                                        .max(1),
                                                );
                                                drop(seq_guard);
                                            }
                                        } else {
                                            drop(seq_guard);
                                            admitted.push(seq);
                                        }
                                    }
                                }
                                output.scheduled = admitted;
                                if let Some(cap) = new_slot_cap {
                                    scheduler.set_max_recurrent_slots(Some(cap));
                                }
                                if !deferred_ids.is_empty() {
                                    let cap = new_slot_cap.unwrap_or(0);
                                    if let Some(suppressed) = RECURRENT_POOL_WARN_LIMITER.check() {
                                        tracing::warn!(
                                            deferred = deferred_ids.len(),
                                            cap,
                                            suppressed,
                                            "Recurrent state pool at capacity; requeueing excess prompt(s) cleanly to waiting queue"
                                        );
                                    } else {
                                        tracing::debug!(
                                            deferred = deferred_ids.len(),
                                            cap,
                                            "Recurrent state pool at capacity; requeueing excess prompt(s) cleanly to waiting queue"
                                        );
                                    }
                                    scheduler.requeue_prefill_ids(&deferred_ids);
                                }
                                if output.scheduled.is_empty() {
                                    let has_active = scheduler.running_len() > 0;
                                    consecutive_empty_steps =
                                        consecutive_empty_steps.saturating_add(1);
                                    drop(scheduler);
                                    if should_backoff_empty_step(
                                        has_active,
                                        consecutive_empty_steps,
                                    ) {
                                        select! {
                                            _ = tokio::time::sleep(EMPTY_STEP_BACKOFF) => {}
                                            _ = self.pending_notify.notified() => {}
                                        }
                                    }
                                    continue 'lp;
                                }
                            }
                        }

                        self.logger.beat(if is_prompt {
                            Phase::Prefill
                        } else {
                            Phase::Decode
                        });

                        // Record prompt timing BEFORE step() on the first chunk so it's available
                        // if a response is sent inside step(), and keep the original start instant
                        // intact across subsequent yielded prefill chunks.
                        if is_prompt {
                            let now = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .expect("Time travel has occurred!")
                                .as_millis();
                            for seq in output.scheduled.iter() {
                                let mut seq_guard = get_mut_arcmutex!(seq);
                                if !seq_guard.prefill_started() {
                                    seq_guard.prompt_timestamp = Some(now);
                                    // Start the timer using Instant for accurate duration measurement
                                    seq_guard.set_step_start_instant();
                                }
                            }
                        }

                        // For hybrid models under paged attention, restore recurrent state
                        // from block-hash keyed prefix snapshots before prompt prefill.
                        // Run before locking `guards` so any KV-pressure fallback requeueing
                        // can safely return sequences to `scheduler.waiting` instead of
                        // dropping them with `FinishedIgnored` (HTTP 500).
                        if is_prompt {
                            let mut fallback_requeue_ids = Vec::new();
                            {
                                let pipeline = get_mut_arcmutex!(self.pipeline);
                                if pipeline.has_hybrid_cache() {
                                    let block_size = scheduler.block_size().unwrap();
                                    let mut hybrid_cache = pipeline.cache().hybrid();
                                    let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);
                                    let kv_cache_manager = scheduler.kv_cache_manager().unwrap();

                                    for seq_arc in output.scheduled.iter() {
                                        let mut seq = get_mut_arcmutex!(seq_arc);
                                        // Continuing a yielded multi-chunk prefill: its recurrent slot
                                        // already holds live state at `seq.prefill_chunk_offset()`.
                                        if seq.prefill_started() {
                                            continue;
                                        }
                                        let cached_prefix_len = seq.prefix_cache_len();
                                        if cached_prefix_len == 0 {
                                            // A preempted hybrid sequence re-entering full prefill
                                            // still holds its pre-preemption recurrent state in its
                                            // pool slot; reset it cleanly before position-0 prefill.
                                            if let Some(slot_idx) = seq.recurrent_state_idx() {
                                                if hybrid_cache.recurrent_offset(slot_idx)
                                                    != Some(0)
                                                {
                                                    if let Err(e) = hybrid_cache.reset_seq(slot_idx)
                                                    {
                                                        tracing::warn!(
                                                            "Failed resetting recurrent state for re-prefilled sequence {}: {e}",
                                                            seq.id()
                                                        );
                                                    }
                                                }
                                            }
                                            seq.set_prefill_chunk_offset(0);
                                            continue;
                                        }

                                        let mut fallback_to_full_prompt = false;

                                        let slot_idx = match seq.recurrent_state_idx() {
                                            Some(idx) => idx,
                                            None => {
                                                tracing::warn!("Sequence {} has paged prefix hit but no recurrent_state_idx; recomputing full prompt.", seq.id());
                                                fallback_to_full_prompt = true;
                                                // Dummy value, unused in fallback path.
                                                0usize
                                            }
                                        };

                                        if !fallback_to_full_prompt {
                                            if cached_prefix_len % block_size != 0 {
                                                tracing::warn!(
                                                    "Sequence {} has non-aligned paged prefix len {}; recomputing full prompt.",
                                                    seq.id(),
                                                    cached_prefix_len
                                                );
                                                fallback_to_full_prompt = true;
                                            } else {
                                                let num_prefix_blocks =
                                                    cached_prefix_len / block_size;
                                                let block_hashes = compute_block_hashes(
                                                    seq.get_toks(),
                                                    block_size,
                                                    seq.mm_features(),
                                                    &seq.prefix_hash_keys(),
                                                );
                                                let scope = crate::pipeline::recurrent_prefix_scope(
                                                    &*pipeline, &seq,
                                                );
                                                let required_pools = pipeline
                                                    .recurrence_required_recurrent_pools(
                                                        seq.passes(),
                                                    );
                                                if block_hashes.len() < num_prefix_blocks {
                                                    fallback_to_full_prompt = true;
                                                } else if let Some((matched_blocks, snapshots)) =
                                                    find_longest_recurrent_prefix_snapshot(
                                                        num_prefix_blocks,
                                                        block_size,
                                                        |k, expected_len| {
                                                            prefix_cacher
                                                                .get_paged_recurrent_prefix_if_valid(
                                                                    &scope,
                                                                    &block_hashes[..k],
                                                                    |snapshots| {
                                                                        hybrid_cache
                                                                            .recurrent_prefix_snapshots_valid(
                                                                                snapshots,
                                                                                expected_len,
                                                                                required_pools,
                                                                            )
                                                                    },
                                                                )
                                                        },
                                                    )
                                                {
                                                    let matched_len = matched_blocks * block_size;
                                                    let mut kv_ready = true;
                                                    if matched_blocks < num_prefix_blocks {
                                                        let seq_id = *seq.id();
                                                        let num_tokens = seq.get_toks().len();
                                                        let mut kv_mgr =
                                                            get_mut_arcmutex!(kv_cache_manager);
                                                        kv_mgr.free(seq_id);
                                                        let computed = kv_mgr.get_computed_blocks(
                                                            &block_hashes[..matched_blocks],
                                                            num_tokens,
                                                        );
                                                        let realloc_ok = computed
                                                            .num_computed_tokens
                                                            == matched_len
                                                            && kv_mgr
                                                                .allocate_slots(
                                                                    seq_id,
                                                                    num_tokens,
                                                                    &computed.block_ids,
                                                                )
                                                                .is_some();
                                                        drop(kv_mgr);
                                                        if !realloc_ok {
                                                            kv_ready = false;
                                                        }
                                                    }

                                                    if !kv_ready {
                                                        seq.set_recurrent_snapshot_target(Some(
                                                            cached_prefix_len,
                                                        ));
                                                        fallback_to_full_prompt = true;
                                                    } else if let Err(e) = hybrid_cache
                                                        .restore_recurrent_state(
                                                            slot_idx, &snapshots,
                                                        )
                                                    {
                                                        tracing::warn!(
                                                            "Failed restoring paged recurrent prefix state for sequence {}: {e}",
                                                            seq.id()
                                                        );
                                                        seq.set_recurrent_snapshot_target(Some(
                                                            cached_prefix_len,
                                                        ));
                                                        fallback_to_full_prompt = true;
                                                    } else if matched_blocks < num_prefix_blocks {
                                                        tracing::debug!(
                                                            seq_id = seq.id(),
                                                            cached_prefix_len,
                                                            matched_len,
                                                            delta_tokens = seq
                                                                .get_toks()
                                                                .len()
                                                                .saturating_sub(matched_len),
                                                            "Walked back paged recurrent prefix snapshot for sequence {} from {} to {} tokens.",
                                                            seq.id(),
                                                            cached_prefix_len,
                                                            matched_len
                                                        );
                                                        seq.set_prefix_cache_len(matched_len);
                                                        // Capture the full KV-cached prefix boundary
                                                        // during this incremental prefill so future
                                                        // requests reuse the full shared prefix.
                                                        seq.set_recurrent_snapshot_target(Some(
                                                            cached_prefix_len,
                                                        ));
                                                    } else {
                                                        seq.set_recurrent_snapshot_target(None);
                                                    }
                                                } else {
                                                    if let Some(suppressed) =
                                                        RECURRENT_PREFIX_SNAPSHOT_WARN_LIMITER
                                                            .check()
                                                    {
                                                        tracing::warn!(
                                                            seq_id = seq.id(),
                                                            cached_prefix_len,
                                                            suppressed,
                                                            "No recurrent prefix snapshot for sequence {} at cached prefix length {}; recomputing full prompt and capturing snapshot at {}.",
                                                            seq.id(),
                                                            cached_prefix_len,
                                                            cached_prefix_len
                                                        );
                                                    } else {
                                                        tracing::debug!(
                                                            seq_id = seq.id(),
                                                            cached_prefix_len,
                                                            "No recurrent prefix snapshot for sequence {} at cached prefix length {}; recomputing full prompt and capturing snapshot at {}.",
                                                            seq.id(),
                                                            cached_prefix_len,
                                                            cached_prefix_len
                                                        );
                                                    }
                                                    seq.set_recurrent_snapshot_target(Some(
                                                        cached_prefix_len,
                                                    ));
                                                    fallback_to_full_prompt = true;
                                                }
                                            }
                                        }

                                        if fallback_to_full_prompt {
                                            let seq_id = *seq.id();
                                            let num_tokens = seq.get_toks().len();
                                            let mut kv_mgr = get_mut_arcmutex!(kv_cache_manager);
                                            kv_mgr.free(seq_id);
                                            let realloc_ok = kv_mgr
                                                .allocate_slots(seq_id, num_tokens, &[])
                                                .is_some();
                                            drop(kv_mgr);

                                            if !realloc_ok {
                                                if let Some(suppressed) =
                                                    KV_FALLBACK_REQUEUE_WARN_LIMITER.check()
                                                {
                                                    tracing::warn!(
                                                        seq_id,
                                                        suppressed,
                                                        "KV cache temporarily full during recurrent-prefix fallback for sequence {}; requeueing to waiting queue.",
                                                        seq_id
                                                    );
                                                } else {
                                                    tracing::debug!(
                                                        seq_id,
                                                        "KV cache temporarily full during recurrent-prefix fallback for sequence {}; requeueing to waiting queue.",
                                                        seq_id
                                                    );
                                                }
                                                fallback_requeue_ids.push(seq_id);
                                            } else if let Some(slot_idx) = seq.recurrent_state_idx()
                                            {
                                                if hybrid_cache.recurrent_offset(slot_idx)
                                                    != Some(0)
                                                {
                                                    if let Err(e) = hybrid_cache.reset_seq(slot_idx)
                                                    {
                                                        tracing::warn!(
                                                            "Failed resetting recurrent state for fallback sequence {}: {e}",
                                                            seq_id
                                                        );
                                                    }
                                                }
                                            }
                                            seq.set_prefix_cache_len(0);
                                        }
                                        let new_offset = seq.prefix_cache_len();
                                        seq.set_prefill_chunk_offset(new_offset);
                                    }
                                }
                            }
                            if !fallback_requeue_ids.is_empty() {
                                scheduler.requeue_prefill_ids(&fallback_requeue_ids);
                                let preempted_slots = scheduler.take_preempted_recurrent_indices();
                                if !preempted_slots.is_empty() {
                                    let pipeline = get_mut_arcmutex!(self.pipeline);
                                    if !pipeline.get_metadata().no_kv_cache
                                        && pipeline.has_hybrid_cache()
                                    {
                                        let mut hybrid_cache = pipeline.cache().hybrid();
                                        for idx in preempted_slots {
                                            hybrid_cache.free_seq(idx);
                                        }
                                    }
                                }
                                output.scheduled.retain(|s| {
                                    !fallback_requeue_ids.contains(get_mut_arcmutex!(s).id())
                                });
                                if output.scheduled.is_empty() {
                                    let has_active = scheduler.running_len() > 0;
                                    consecutive_empty_steps =
                                        consecutive_empty_steps.saturating_add(1);
                                    drop(scheduler);
                                    if should_backoff_empty_step(
                                        has_active,
                                        consecutive_empty_steps,
                                    ) {
                                        select! {
                                            _ = tokio::time::sleep(EMPTY_STEP_BACKOFF) => {}
                                            _ = self.pending_notify.notified() => {}
                                        }
                                    }
                                    continue 'lp;
                                }
                            }
                        }

                        consecutive_empty_steps = 0;

                        let mut guards = output
                            .scheduled
                            .iter_mut()
                            .map(|seq| seq.lock().unwrap())
                            .collect::<Vec<_>>();

                        let mut guards_mut =
                            guards.iter_mut().map(|seq| &mut **seq).collect::<Vec<_>>();

                        let pre_step_offsets: Vec<usize>;
                        let res = {
                            let mut pipeline = get_mut_arcmutex!(self.pipeline);

                            let block_size = scheduler.block_size().unwrap();

                            pre_step_offsets = guards_mut
                                .iter()
                                .map(|seq| seq.prefill_chunk_offset())
                                .collect();

                            if guards_mut.is_empty() {
                                Ok(Duration::ZERO)
                            } else {
                                let metadata = PagedAttentionMeta {
                                    block_size,
                                    sliding_window: pipeline.get_metadata().sliding_window,
                                    attention_backend: if matches!(
                                        pipeline
                                            .get_metadata()
                                            .cache_config
                                            .as_ref()
                                            .map(|c| c.cache_type),
                                        Some(
                                            crate::paged_attention::PagedCacheType::F8E4M3
                                                | crate::paged_attention::PagedCacheType::Int8
                                                | crate::paged_attention::PagedCacheType::Q4
                                                | crate::paged_attention::PagedCacheType::Q3
                                        )
                                    ) {
                                        crate::paged_attention::AttentionBackendKind::Standard
                                    } else {
                                        pipeline
                                            .get_metadata()
                                            .model_metadata
                                            .as_ref()
                                            .map(|metadata| metadata.attention_backend_kind())
                                            .unwrap_or(
                                                crate::paged_attention::AttentionBackendKind::Standard,
                                            )
                                    },
                                    kv_cache_manager: scheduler.kv_cache_manager().unwrap(),
                                };

                                let return_raw_logits = guards_mut[0].return_raw_logits;
                                assert!(
                                    guards_mut
                                        .iter()
                                        .all(|seq| seq.return_raw_logits == return_raw_logits),
                                    "All sequences must either return raw logits, or not."
                                );

                                pipeline
                                    .step(
                                        &mut guards_mut,
                                        is_prompt,
                                        return_raw_logits,
                                        &mut *get_mut_arcmutex!(self.prefix_cacher),
                                        self.disable_eos_stop,
                                        rng.clone(),
                                        CacheBackendMetadata::PagedAttention { metadata },
                                    )
                                    .await
                            }
                        };

                        let step_exec_time = handle_pipeline_forward_error!(
                            "step",
                            res,
                            &mut guards_mut,
                            self.pipeline,
                            'lp,
                            self.prefix_cacher
                        );
                        scheduler.record_step_duration(step_exec_time);
                        self.logger.beat(Phase::Loop);

                        let total_processed_tokens: usize = guards_mut
                            .iter()
                            .zip(pre_step_offsets.iter())
                            .map(|(seq, &before)| {
                                if is_prompt {
                                    let delta = seq.prefill_chunk_offset().saturating_sub(before);
                                    if delta > 0 {
                                        delta
                                    } else {
                                        seq.get_toks().len().saturating_sub(seq.prefix_cache_len())
                                    }
                                } else {
                                    1
                                }
                            })
                            .sum();
                        self.logger.add_tokens_processed(total_processed_tokens);

                        // Capture recurrent states at full-block boundaries so hybrid models can
                        // reuse recurrent prefix state when paged prefix caching hits. The step
                        // has already appended its sampled token, which no layer has consumed,
                        // so the boundary is where the state is, not where the sequence is.
                        {
                            let pipeline = get_mut_arcmutex!(self.pipeline);
                            if pipeline.has_hybrid_cache() {
                                let block_size = scheduler.block_size().unwrap();
                                let hybrid_cache = pipeline.cache().hybrid();
                                let mut prefix_cacher = get_mut_arcmutex!(self.prefix_cacher);

                                for seq in guards_mut.iter() {
                                    if seq.narrowed_from_budget() {
                                        continue;
                                    }
                                    let Some(slot_idx) = seq.recurrent_state_idx() else {
                                        continue;
                                    };
                                    let Some(seq_len) = hybrid_cache.recurrent_offset(slot_idx)
                                    else {
                                        continue;
                                    };
                                    if seq_len == 0
                                        || seq_len % block_size != 0
                                        || seq_len > seq.get_toks().len()
                                    {
                                        continue;
                                    }

                                    let snapshots = match hybrid_cache
                                        .snapshot_recurrent_state(slot_idx)
                                    {
                                        Ok(snapshots) => snapshots,
                                        Err(e) => {
                                            tracing::warn!(
                                                    "Failed snapshotting recurrent state for sequence {}: {e}",
                                                    seq.id()
                                                );
                                            continue;
                                        }
                                    };
                                    if snapshots.is_empty() {
                                        continue;
                                    }

                                    let num_blocks = seq_len / block_size;
                                    let block_hashes = compute_block_hashes(
                                        seq.get_toks(),
                                        block_size,
                                        seq.mm_features(),
                                        &seq.prefix_hash_keys(),
                                    );
                                    if block_hashes.len() < num_blocks {
                                        continue;
                                    }
                                    let scope =
                                        crate::pipeline::recurrent_prefix_scope(&*pipeline, seq);
                                    prefix_cacher.add_paged_recurrent_prefix(
                                        scope,
                                        block_hashes[..num_blocks].to_vec(),
                                        snapshots,
                                    );
                                }
                            }
                        }

                        if self.is_debug {
                            let ms_from_last_run = run_start.elapsed().as_secs_f64();
                            let total_len = guards.len();
                            if total_len > 0 {
                                let lengths = guards
                                    .iter()
                                    .map(|seq| seq.len().to_string())
                                    .collect::<Vec<_>>()
                                    .join(", ");

                                let (prompt_lengths, completion_lengths) = if is_prompt {
                                    (lengths, "".to_string())
                                } else {
                                    ("".to_string(), lengths)
                                };

                                tracing::info!(
                                    "Prompt[{}] Completion[{}] - {}ms",
                                    prompt_lengths,
                                    completion_lengths,
                                    ms_from_last_run * 1000.,
                                );
                            }
                        }

                        if is_prompt {
                            #[allow(clippy::cast_precision_loss)]
                            for mut seq in guards {
                                // Only finalize prompt timing and transition to decode once the
                                // final prefill chunk completes; yielded mid-prefill sequences
                                // stay in `RunningPrompt` with their original `step_start_instant`.
                                if seq.is_prefill_in_progress() {
                                    continue;
                                }
                                after_prompt_step(&seq);
                                // Use Instant duration for accurate prompt timing
                                if let Some(start) = seq.step_start_instant {
                                    let duration = start.elapsed();
                                    seq.prompt_tok_per_sec =
                                        seq.len() as f32 / duration.as_secs_f32();
                                    // Fallback only: sampling records prefill time at the
                                    // first token (before response build). Keep the real
                                    // value if it was already recorded there.
                                    if seq.total_prompt_time.is_none() {
                                        seq.total_prompt_time = Some(duration.as_millis());
                                    }
                                    seq.step_start_instant = None;
                                }
                                let now = SystemTime::now()
                                    .duration_since(UNIX_EPOCH)
                                    .expect("Time travel has occurred!")
                                    .as_millis();
                                seq.prompt_timestamp = Some(now);
                            }
                            // A prefill's large temporaries go back to the box; decode reuses small ones.
                            get_mut_arcmutex!(self.pipeline).device().trim();
                        }
                    } else if scheduler.waiting_len() > 0 {
                        let has_active = scheduler.running_len() > 0;
                        consecutive_empty_steps = consecutive_empty_steps.saturating_add(1);
                        if should_backoff_empty_step(has_active, consecutive_empty_steps) {
                            self.reap_finished_sequences(&mut *scheduler);
                            drop(scheduler);
                            select! {
                                _ = tokio::time::sleep(EMPTY_STEP_BACKOFF) => {}
                                _ = self.pending_notify.notified() => {}
                            }
                            continue 'lp;
                        }
                    }
                }
            }

            self.reap_finished_sequences(&mut *scheduler);
        }
    }

    /// Reap finished and errored sequences from `scheduler`, freeing hybrid recurrent-state
    /// slots, paged KV blocks, and speculative draft caches. Called both at the end of each
    /// step and at the top of `'lp` so early `continue 'lp` jumps from
    /// `handle_pipeline_forward_error!` never resurrect or infinitely retry failed sequences.
    fn reap_finished_sequences(&self, scheduler: &mut dyn Scheduler) {
        {
            let pipeline = get_mut_arcmutex!(self.pipeline);
            if !pipeline.get_metadata().no_kv_cache && pipeline.has_hybrid_cache() {
                let mut recurrent_indices = scheduler.get_finished_recurrent_indices();
                recurrent_indices.extend(scheduler.take_preempted_recurrent_indices());
                if !recurrent_indices.is_empty() {
                    let mut hybrid_cache = pipeline.cache().hybrid();
                    for idx in recurrent_indices {
                        hybrid_cache.free_seq(idx);
                    }
                }
            }
        }
        scheduler.free_finished_sequence_groups();

        // Release speculative draft-proposer per-seq KV caches for sequences reaped this step
        // so a long-running server doesn't leak; no-op unless a draft proposer is attached.
        let live = scheduler.running_seq_ids();
        get_mut_arcmutex!(self.pipeline).retain_speculative_seqs(&live);
    }

    /// Publish the scheduler's load, the paged pool's occupancy and the prefix cache's counts to
    /// the logger, where `/health`, `/metrics` and `/cache` read them without an engine lock.
    fn publish(&self, scheduler: &dyn Scheduler) {
        let kv_cache_manager = scheduler.kv_cache_manager();
        let kv = kv_cache_manager
            .as_ref()
            .map(|kv| get_mut_arcmutex!(kv).occupancy());
        self.logger.set_load(Load {
            running: scheduler.running_len(),
            waiting: scheduler.waiting_len(),
            oldest: scheduler.oldest_running(),
            kv,
        });
        let (entries, stores, evicted) = match &kv_cache_manager {
            Some(kv) => get_mut_arcmutex!(kv).block_pool().prefix_counts(),
            None => get_mut_arcmutex!(self.prefix_cacher).counts(),
        };
        self.logger.set_prefix_counts(entries, stores, evicted);
    }

    fn build_sequence_recognizer(
        factory: &Option<Arc<ParserFactory>>,
        constraint: &Constraint,
    ) -> anyhow::Result<SequenceRecognizer> {
        if let Some(grm) = llg_grammar_from_constraint(constraint)? {
            let factory = factory
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("No token environment (llg_factory) found."))?;
            let llg = constraint_from_llg_grammar(factory, grm)?;
            Ok(SequenceRecognizer::Llguidance(Box::new(llg)))
        } else {
            Ok(SequenceRecognizer::None)
        }
    }

    fn replicate_request_to_daemons(&self, request: &Request) {
        // Only replicate in an actual NCCL or ring tensor-parallel cluster. PP workers are driven
        // by activations on the ring, and a single-node run has no daemons to replicate to.
        if crate::pipeline_parallel::use_pipeline_parallel()
            || (!hanzo_quant::distributed::use_nccl() && !hanzo_quant::distributed::use_ring())
        {
            return;
        }
        if !distributed::is_daemon() && hanzo_quant::distributed::use_nccl() {
            let name = distributed::ipc_name().unwrap();
            let num_workers =
                hanzo_quant::distributed::get_global_tp_size_from_devices().unwrap() - 1;
            let listener = ListenerOptions::new().name(name).create_sync().unwrap();

            for _ in 0..num_workers {
                let stream = listener.accept().unwrap();
                let mut writer = BufWriter::new(stream);
                let req = format!("{}\n", serde_json::to_string(&request).unwrap());
                writer.write_all(req.as_bytes()).unwrap();
            }
        } else if !distributed::is_daemon() && cfg!(feature = "ring") {
            let num_workers =
                hanzo_quant::distributed::get_global_tp_size_from_devices().unwrap() - 1;
            let master_port = RingConfig::load().master_port;
            let listener =
                TcpListener::bind(format!("0.0.0.0:{master_port}")).expect("bind replicator");

            for _ in 0..num_workers {
                let (stream, _) = listener.accept().unwrap();
                let mut writer = BufWriter::new(stream);
                let req = format!("{}\n", serde_json::to_string(&request).unwrap());
                writer.write_all(req.as_bytes()).unwrap();
            }
        }
    }
}

/// Walk backwards from `num_prefix_blocks` down to `1` to find the longest
/// valid recurrent prefix snapshot whose `seqlen_offset == k * block_size`
/// (along with any caller-supplied pool validity checks).
///
/// Continuing the walk-back when a longer candidate is absent or fails
/// validation preserves partial prefix reuse instead of falling back to a
/// full prompt recompute from token 0.
pub(crate) fn find_longest_recurrent_prefix_snapshot<S, Lookup>(
    num_prefix_blocks: usize,
    block_size: usize,
    mut lookup_valid: Lookup,
) -> Option<(usize, S)>
where
    Lookup: FnMut(usize, usize) -> Option<S>,
{
    if block_size == 0 || num_prefix_blocks == 0 {
        return None;
    }
    for matched_blocks in (1..=num_prefix_blocks).rev() {
        let expected_len = matched_blocks * block_size;
        if let Some(snapshots) = lookup_valid(matched_blocks, expected_len) {
            return Some((matched_blocks, snapshots));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{
        after_prompt_step, find_longest_recurrent_prefix_snapshot, should_backoff_empty_step,
        WarnRateLimiter, BACKPRESSURE_WARN_INTERVAL_SECS,
    };
    use crate::sequence::{test_sequence, SequenceState, StopReason};
    use std::sync::Arc;
    use std::time::Duration;

    /// A running sequence goes on to decode; one its prompt step finished stays finished, so it is
    /// never decoded again nor finished twice.
    #[test]
    fn a_prompt_step_finish_is_kept() {
        let seq = test_sequence(vec![1, 2, 3], None);
        seq.set_state(SequenceState::RunningPrompt);
        after_prompt_step(&seq);
        assert!(seq.is_completion());

        let seq = test_sequence(vec![1, 2, 3], None);
        seq.set_state(SequenceState::Done(StopReason::Length(1)));
        after_prompt_step(&seq);
        assert!(matches!(
            seq.getstate(),
            SequenceState::Done(StopReason::Length(1))
        ));
    }

    /// 10,000 consecutive full-pool events within 100 ms emit <= 1 warning log, track the
    /// exact suppressed count (9,999), and emit again with `suppressed = 9999` once the
    /// 5-second rate-limit window elapses.
    #[test]
    fn warn_rate_limiter_suppresses_burst_and_reports_count_after_window() {
        let limiter = WarnRateLimiter::new(Duration::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS));
        let mut emitted = Vec::new();
        for i in 0..10_000u64 {
            // Spread 10,000 events across a 100 ms burst (0..100 ms).
            let now_ms = i / 100;
            if let Some(suppressed) = limiter.check_at(now_ms) {
                emitted.push((now_ms, suppressed));
            }
        }
        assert_eq!(
            emitted,
            vec![(0, 0)],
            "10,000 events within 100 ms must emit exactly once"
        );
        assert_eq!(limiter.pending_suppressed(), 9_999);

        // Just before the 5,000 ms window closes: still suppressed.
        assert_eq!(limiter.check_at(4_999), None);
        assert_eq!(limiter.pending_suppressed(), 10_000);

        // Exactly at 5,000 ms: emits again with the exact suppressed count and resets counter.
        // Verify with a fresh 10,000-event burst that the post-window emission reports 9,999.
        let limiter_exact =
            WarnRateLimiter::new(Duration::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS));
        let mut burst_emits = 0u64;
        for i in 0..10_000u64 {
            if limiter_exact.check_at(i / 100).is_some() {
                burst_emits += 1;
            }
        }
        assert_eq!(burst_emits, 1);
        assert_eq!(limiter_exact.check_at(5_000), Some(9_999));
        assert_eq!(limiter_exact.pending_suppressed(), 0);
        // Subsequent event inside the new window is suppressed again.
        assert_eq!(limiter_exact.check_at(5_001), None);
        assert_eq!(limiter_exact.pending_suppressed(), 1);
        assert_eq!(limiter_exact.check_at(10_000), Some(1));
    }

    /// Real monotonic clock check: 10,000 back-to-back calls emit exactly 1 warning.
    #[test]
    fn warn_rate_limiter_real_clock_caps_rapid_burst() {
        let limiter = WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS);
        let mut emits = 0u64;
        for _ in 0..10_000 {
            if let Some(suppressed) = limiter.check() {
                assert_eq!(suppressed, 0);
                emits += 1;
            }
        }
        assert_eq!(emits, 1);
        assert_eq!(limiter.pending_suppressed(), 9_999);
    }

    /// Multi-threaded contention preserves exact event conservation.
    #[test]
    fn warn_rate_limiter_concurrent_conservation() {
        let limiter = Arc::new(WarnRateLimiter::from_secs(BACKPRESSURE_WARN_INTERVAL_SECS));
        let threads = 8;
        let per_thread = 1_250u64;
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                let lim = Arc::clone(&limiter);
                std::thread::spawn(move || {
                    let mut emitted = 0u64;
                    let mut reported_suppressed = 0u64;
                    for _ in 0..per_thread {
                        if let Some(sup) = lim.check() {
                            emitted += 1;
                            reported_suppressed += sup;
                        }
                    }
                    (emitted, reported_suppressed)
                })
            })
            .collect();

        let (mut total_emitted, mut total_reported) = (0u64, 0u64);
        for h in handles {
            let (e, r) = h.join().unwrap();
            total_emitted += e;
            total_reported += r;
        }
        assert_eq!(total_emitted, 1);
        assert_eq!(
            total_emitted + total_reported + limiter.pending_suppressed(),
            threads as u64 * per_thread
        );
    }

    /// Backoff never fires on the first requeue when active decode/prefill exists,
    /// immediately backs off when no active sequences exist, and breaks any multi-tick
    /// zero-progress spin loop.
    #[test]
    fn empty_step_backoff_policy_preserves_active_latency_and_stops_spins() {
        // Active decode/prefill present: first empty requeue retries immediately (0 ms).
        assert!(!should_backoff_empty_step(true, 1));
        // Repeated zero-progress ticks with active work still back off to prevent spin.
        assert!(should_backoff_empty_step(true, 2));
        assert!(should_backoff_empty_step(true, 10));
        // No active decode/prefill: back off immediately so saturated pool never spins.
        assert!(should_backoff_empty_step(false, 1));
        assert!(should_backoff_empty_step(false, 2));
    }

    #[test]
    fn find_longest_recurrent_prefix_snapshot_exact_partial_and_fallback() {
        const BLOCK_SIZE: usize = 32;

        // 1. Exact match at num_prefix_blocks=4 -> stops immediately at k=4.
        let mut probed = Vec::new();
        let exact = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            (k == 4).then_some(expected_len)
        });
        assert_eq!(exact, Some((4, 128)));
        assert_eq!(probed, vec![(4, 128)]);

        // 2. Partial walk-back: missing at k=4,3 -> hits at k=2.
        probed.clear();
        let partial = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            (k == 2 || k == 1).then_some(expected_len)
        });
        assert_eq!(partial, Some((2, 64)));
        assert_eq!(probed, vec![(4, 128), (3, 96), (2, 64)]);

        // 3. Validation-failure walk-back: snapshot exists at k=4 with mismatched seqlen_offset
        //    (e.g. stale/insufficient pools), while valid snapshot exists at k=2 -> walks back
        //    instead of falling back to 0.
        let stored_offsets = [(4usize, 999usize), (2usize, 64usize)];
        let validated = find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
            stored_offsets.iter().find_map(|&(blocks, offset)| {
                (blocks == k && offset == expected_len).then_some(offset)
            })
        });
        assert_eq!(validated, Some((2, 64)));

        // 4. Zero-match fallback: no valid snapshot for any k >= 1 -> None.
        probed.clear();
        let none = find_longest_recurrent_prefix_snapshot(3, BLOCK_SIZE, |k, expected_len| {
            probed.push((k, expected_len));
            Option::<usize>::None
        });
        assert_eq!(none, None);
        assert_eq!(probed, vec![(3, 96), (2, 64), (1, 32)]);

        // 5. Degenerate inputs never panic or loop.
        assert_eq!(
            find_longest_recurrent_prefix_snapshot(0, BLOCK_SIZE, |_, _| Some(0usize)),
            None
        );
        assert_eq!(
            find_longest_recurrent_prefix_snapshot(4, 0, |_, _| Some(0usize)),
            None
        );
    }

    #[test]
    fn recurrent_prefix_walkback_realigns_prefix_cacher_and_kv_blocks() -> hanzo_ml::Result<()> {
        use crate::kv_cache::RecurrentStateSnapshot;
        use crate::paged_attention::block_hash::compute_block_hashes;
        use crate::paged_attention::kv_cache_manager::KVCacheManager;
        use crate::prefix_cacher::{PrefixCacheManagerV2, RecurrentPrefixScope};
        use hanzo_ml::{DType, Device, Tensor};

        const BLOCK_SIZE: usize = 16;
        let make_snap = |offset: usize| -> hanzo_ml::Result<RecurrentStateSnapshot> {
            Ok(RecurrentStateSnapshot {
                conv_state: Tensor::zeros((1, 2, 2), DType::F32, &Device::Cpu)?,
                recurrent_state: Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu)?,
                seqlen_offset: offset,
            })
        };

        let mut prefix_cacher = PrefixCacheManagerV2::new(8, false, true);
        let mut kv_mgr = KVCacheManager::new(32, BLOCK_SIZE, true, vec![0]);
        let scope = RecurrentPrefixScope::default();

        // Prompt of 5 blocks (80 tokens); first 4 blocks (64 tokens) cached in PagedAttention.
        let toks: Vec<u32> = (1..=80).collect();
        let hashes = compute_block_hashes(&toks, BLOCK_SIZE, &[], &[]);
        assert_eq!(hashes.len(), 5);

        // Seed PagedAttention KV cache with the first 4 full blocks via an earlier request.
        assert!(kv_mgr.allocate_slots(1, 64, &[]).is_some());
        kv_mgr.cache_blocks(1, &hashes, 64);
        kv_mgr.free(1);

        // Seed recurrent prefix cache with:
        // - an INVALID snapshot at k=4 (wrong seqlen_offset, e.g. incompatible pool state)
        // - a VALID snapshot at k=2 (seqlen_offset == 32).
        prefix_cacher.add_paged_recurrent_prefix(
            scope.clone(),
            hashes[..4].to_vec(),
            vec![make_snap(0)?],
        );
        prefix_cacher.add_paged_recurrent_prefix(
            scope.clone(),
            hashes[..2].to_vec(),
            vec![make_snap(2 * BLOCK_SIZE)?],
        );

        // Incoming sequence 2 matches 4 cached KV blocks (64 tokens).
        let initial_computed = kv_mgr.get_computed_blocks(&hashes, toks.len());
        assert_eq!(initial_computed.num_computed_tokens, 64);
        assert!(kv_mgr
            .allocate_slots(2, toks.len(), &initial_computed.block_ids)
            .is_some());

        // Walk back from k=4 -> skips invalid k=4, misses k=3, hits valid k=2!
        let (matched_blocks, restored) =
            find_longest_recurrent_prefix_snapshot(4, BLOCK_SIZE, |k, expected_len| {
                prefix_cacher.get_paged_recurrent_prefix_if_valid(&scope, &hashes[..k], |snaps| {
                    snaps.iter().all(|s| s.seqlen_offset == expected_len)
                })
            })
            .expect("must walk back past invalid k=4 to valid k=2");
        assert_eq!(matched_blocks, 2);
        assert_eq!(restored[0].seqlen_offset, 32);

        // Safely realign KV blocks for seq 2 to reuse only the first 2 cached blocks
        // and allocate fresh unshared blocks for the delta tokens [32..80).
        let matched_len = matched_blocks * BLOCK_SIZE;
        kv_mgr.free(2);
        let trimmed = kv_mgr.get_computed_blocks(&hashes[..matched_blocks], toks.len());
        assert_eq!(trimmed.num_computed_tokens, matched_len);
        assert_eq!(trimmed.block_ids.len(), matched_blocks);
        assert!(kv_mgr
            .allocate_slots(2, toks.len(), &trimmed.block_ids)
            .is_some());
        assert_eq!(kv_mgr.num_cached_blocks(2), matched_blocks);
        assert_eq!(kv_mgr.num_blocks_for_request(2), 5);
        Ok(())
    }
}
