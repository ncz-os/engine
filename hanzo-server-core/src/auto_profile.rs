//! Research-driven auto-optimal hardware profiles, zero-env-var speculative decoding
//! auto-discovery (DFlash 2 + Prompt-Lookup/SA fallback), and speculative encoding telemetry.

use std::path::{Path, PathBuf};

use hanzo_engine::{
    LsaConfig, PagedCacheType, PrefixMode, PrefixStats, RocmDeviceInfo, SparseKvTierConfig,
    VulkanDeviceInfo,
};
use hanzo_ml::Device;
use hanzo_quant::rocm_dispatch::RocmCompiledKernels;
use serde::{Deserialize, Serialize};
use tracing::info;

/// Resolved zero-config QSA/LSA sparse KV tiering & idle-session flexing summary exposed in
/// `/health` and startup logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SparseKvTierProfile {
    pub enabled: bool,
    pub page_size: usize,
    pub hot_pages_per_session: usize,
    pub gpu_hot_budget_mib: usize,
    pub idle_flex_threshold_ms: u64,
    pub min_offload_context_tokens: usize,
    pub nvme_cold_tier: bool,
    pub radix_prefix_sharing: bool,
}

impl SparseKvTierProfile {
    pub fn from_config(cfg: &SparseKvTierConfig) -> Self {
        Self {
            enabled: cfg.enabled,
            page_size: cfg.page_size,
            hot_pages_per_session: cfg.hot_pages_per_session,
            gpu_hot_budget_mib: cfg.gpu_hot_budget_bytes / (1024 * 1024),
            idle_flex_threshold_ms: cfg.idle_flex_threshold_ms,
            min_offload_context_tokens: cfg.min_offload_context_tokens,
            nvme_cold_tier: cfg.nvme_cold_dir.is_some(),
            radix_prefix_sharing: cfg.radix_prefix_sharing,
        }
    }
}

/// Vulkan adapter capability summary attached to [`AutoHardwareProfile`] on Vulkan devices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VulkanHardwareSummary {
    pub device_name: String,
    pub vendor: String,
    pub architecture: String,
    pub unified_memory: bool,
    pub vram_mib: u64,
    pub subgroup_size: u32,
    pub native_subgroup_size: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_subgroup_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coopmat_f16_tile: Option<(u32, u32, u32)>,
    pub coopmat_bf16_ready: bool,
    pub int_dot8: bool,
    /// Storage float dtype used by `hanzo-ml` Vulkan buffers (`"F32"` until native F16/BF16 storage lands).
    pub storage_dtype: String,
    /// Active matrix-core / dot-product compute path (`f16->f32(16x16x16)`, `dp4a-int8`, `f32-scalar`).
    pub matrix_core_dtype: String,
}

impl VulkanHardwareSummary {
    pub fn from_device_info(info: &VulkanDeviceInfo) -> Self {
        Self {
            device_name: info.name.clone(),
            vendor: info.vendor.as_str().to_string(),
            architecture: info.architecture_tag().to_string(),
            unified_memory: info.is_unified_memory(),
            vram_mib: info.vram_mib(),
            subgroup_size: info.subgroup_size,
            native_subgroup_size: info.native_subgroup_size,
            pinned_subgroup_size: info.required_subgroup_size,
            coopmat_f16_tile: info.coopmat.active_f16_tile,
            coopmat_bf16_ready: info.coopmat.bf16_16x16x16,
            int_dot8: info.coopmat.int_dot8,
            storage_dtype: "F32".to_string(),
            matrix_core_dtype: info.matrix_core_summary().to_string(),
        }
    }
}

/// AMD ROCm / Instinct hardware capability summary attached to [`AutoHardwareProfile`] on ROCm devices.
///
/// Explicitly separates hardware capability readiness (`fp8_mfma_ready`, `mxfp4_mfma_ready`,
/// `bf16_mfma_ready`) from compiled HIP kernel availability (`fp8_kernel_compiled`,
/// `mxfp4_kernel_compiled`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmHardwareSummary {
    pub device_name: String,
    pub gcn_arch: String,
    pub arch_family: String,
    pub unified_memory: bool,
    pub vram_mib: u64,
    pub wavefront_size: u32,
    pub recommended_max_context_len: usize,
    pub fp8_mfma_ready: bool,
    pub mxfp4_mfma_ready: bool,
    pub bf16_mfma_ready: bool,
    /// `true` only when a native ROCm FP8 MFMA or rocBLASLt FP8 kernel is compiled into this binary.
    pub fp8_kernel_compiled: bool,
    /// `true` only when a native CDNA4 MXFP4 MFMA kernel is compiled into this binary.
    pub mxfp4_kernel_compiled: bool,
}

impl RocmHardwareSummary {
    pub fn from_device_info(info: &RocmDeviceInfo) -> Self {
        let compiled = RocmCompiledKernels::current();
        Self {
            device_name: info.name.clone(),
            gcn_arch: info.short_gcn_arch().to_string(),
            arch_family: info.arch.family_name().to_string(),
            unified_memory: info.is_unified_memory(),
            vram_mib: info.vram_mib(),
            wavefront_size: info.wavefront_size,
            recommended_max_context_len: info.recommended_max_context_len(),
            fp8_mfma_ready: info.fp8_mfma_ready,
            mxfp4_mfma_ready: info.mxfp4_mfma_ready,
            bf16_mfma_ready: info.bf16_mfma_ready,
            fp8_kernel_compiled: compiled.hip_fp8_mfma || compiled.hip_rocblaslt_fp8,
            mxfp4_kernel_compiled: compiled.hip_mxfp4_mfma,
        }
    }
}

/// Active Latent Sparse Attention (Paged-LSA) summary for `/health` and startup logs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LsaProfile {
    pub enabled: bool,
    pub min_seq_len: usize,
    pub top_k: usize,
    pub top_p: usize,
    pub dispatches: u64,
}

/// Active speculative encoding / prefill acceleration summary exposed in `/health`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpeculativeEncodingStatus {
    pub qsa_sparse_prefill: bool,
    pub lsa: LsaProfile,
    pub sparse_kv_tier: SparseKvTierProfile,
    pub prefix_cache_enabled: bool,
    pub prefix_cache_mode: String,
    pub prefix_cache_hit_rate: Option<f64>,
    pub chunked_wy_gdn: bool,
}

/// Resolved zero-env-var hardware optimization profile for the active device/platform.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoHardwareProfile {
    pub profile_name: String,
    pub backend: String,
    pub kv_cache_dtype: String,
    pub paged_attn_default: bool,
    pub recommended_max_seqs: usize,
    pub lsa: LsaProfile,
    pub sparse_kv_tier: SparseKvTierProfile,
    pub dflash_auto_discover: bool,
    pub decode_graphs: bool,
    pub chunked_wy_gdn: bool,
    pub qsa_sparse_prefill: bool,
    pub effort_loops: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vulkan: Option<VulkanHardwareSummary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rocm: Option<RocmHardwareSummary>,
}

/// Default long-context LSA activation threshold (tokens) when auto-enabled.
pub const DEFAULT_LSA_MIN_SEQ_LEN: usize = 16_384;
/// Default long-range unpacked key budget `top_k` for LSA.
pub const DEFAULT_LSA_TOP_K: usize = 4_096;
/// Default bucket count `top_p` for LSA.
pub const DEFAULT_LSA_TOP_P: usize = 1_024;

/// Default context length threshold (tokens) above which zero-config auto-selection promotes
/// KV cache precision to 4-bit `Q4` (`~5.31 GiB` per 1M tokens on Zen 7).
pub const DEFAULT_AUTO_Q4_CONTEXT_LEN: usize = 131_072;
/// Default aggregate concurrent token demand (`context_len * max_seqs`) above which zero-config
/// auto-selection promotes KV cache precision to 4-bit `Q4`.
pub const DEFAULT_AUTO_Q4_TOTAL_TOKENS: usize = 262_144;
/// Default aggregate concurrent token demand (`context_len * max_seqs`) above which zero-config
/// auto-selection promotes KV cache precision to 3-bit Polar/TurboQuant `Q3` (`~3.59 GiB` / 1M).
pub const DEFAULT_AUTO_Q3_TOTAL_TOKENS: usize = 1_048_576;

const GIB: usize = 1024 * 1024 * 1024;

/// Minimum extra unified-memory headroom required above the DFlash 2 drafter's weight footprint
/// before auto-enabling an opportunistically discovered drafter (4 GiB).
pub const DFLASH_AUTO_HEADROOM_MARGIN_BYTES: usize = 4 * GIB;

/// Unified-memory headroom below which zero-flag `max_seqs` clamps to 4 and KV cache promotes
/// to compact 4-bit `Q4` (8 GiB).
pub const TIGHT_UNIFIED_HEADROOM_BYTES: usize = 8 * GIB;

/// Unified-memory headroom below which zero-flag `max_seqs` clamps to 8 (16 GiB).
pub const MODERATE_UNIFIED_HEADROOM_BYTES: usize = 16 * GIB;

fn bytes_to_gib(bytes: usize) -> f64 {
    bytes as f64 / GIB as f64
}

/// Parse an explicit `ENGINE_KV_CACHE_DTYPE` / `HANZO_KV_CACHE_DTYPE` override
/// (`"q4" | "int4" | "q3" | "turboquant" | "polar" | "fp8" | "f8e4m3" | "int8" | "auto"`).
pub fn kv_cache_dtype_env_override() -> Option<PagedCacheType> {
    let raw = std::env::var("ENGINE_KV_CACHE_DTYPE")
        .ok()
        .or_else(|| std::env::var("HANZO_KV_CACHE_DTYPE").ok())?;
    raw.parse::<PagedCacheType>().ok()
}

/// Format a [`PagedCacheType`] concisely for startup logs and `/health` hardware profiles.
pub fn kv_cache_type_label(ct: PagedCacheType) -> &'static str {
    match ct {
        PagedCacheType::Auto => "Auto",
        PagedCacheType::F8E4M3 => "F8E4M3",
        PagedCacheType::Int8 => "Int8",
        PagedCacheType::Q4 => "Q4",
        PagedCacheType::Q3 => "Q3",
    }
}

/// Returns `true` when `ENGINE_DFLASH` or `HANZO_DFLASH` explicitly disables DFlash auto-discovery.
pub fn dflash_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_DFLASH", "HANZO_DFLASH")
}

/// Returns `true` when `ENGINE_LSA` or `HANZO_LSA` explicitly disables LSA.
pub fn lsa_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_LSA", "HANZO_LSA")
}

/// Returns `true` when `ENGINE_ZEN6_CUDA_GRAPHS` or `HANZO_ZEN6_CUDA_GRAPHS` explicitly disables CUDA graphs.
pub fn cuda_graphs_env_disabled() -> bool {
    env_is_explicitly_disabled("ENGINE_ZEN6_CUDA_GRAPHS", "HANZO_ZEN6_CUDA_GRAPHS")
}

/// Returns `true` when `ENGINE_SPARSE_KV_TIER` explicitly disables sparse KV cold-page tiering.
pub fn sparse_kv_tier_env_disabled() -> bool {
    SparseKvTierConfig::env_disabled()
}

/// Returns `true` when `ENGINE_VK_GRAPHS` / `VK_GRAPHS` / `HANZO_VK_GRAPHS` (or generic `GRAPHS`)
/// explicitly disables Vulkan decode command graphs.
pub fn vulkan_graphs_env_disabled() -> bool {
    for key in [
        "ENGINE_VK_GRAPHS",
        "VK_GRAPHS",
        "HANZO_VK_GRAPHS",
        "ENGINE_GRAPHS",
        "GRAPHS",
        "HANZO_GRAPHS",
    ] {
        if let Ok(val) = std::env::var(key) {
            return matches!(
                val.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "no" | "off"
            );
        }
    }
    false
}

fn env_is_explicitly_disabled(primary: &str, legacy: &str) -> bool {
    let val = std::env::var(primary)
        .ok()
        .or_else(|| std::env::var(legacy).ok());
    matches!(
        val.as_deref()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("0" | "false" | "no" | "off")
    )
}

/// Returns `true` when a model identifier or checkpoint path refers to a Zen 7 model family.
pub fn is_zen7_model_id(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    lower.contains("zen7") || lower.contains("zen-7") || lower.contains("zen_7")
}

fn is_valid_dflash_dir(dir: &Path) -> bool {
    dir.is_dir() && dir.join("config.json").is_file() && dir.join("model.safetensors").is_file()
}

/// Estimates the on-disk weight footprint (bytes) of a DFlash 2 checkpoint directory or `.gguf`
/// file so unified-memory headroom checks can decide whether the drafter fits without crashing
/// the primary model load.
pub fn estimate_dflash_checkpoint_bytes(path: &Path) -> usize {
    if path.is_file() {
        return std::fs::metadata(path)
            .map(|m| m.len() as usize)
            .unwrap_or(0);
    }
    if !path.is_dir() {
        return 0;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    entries
        .flatten()
        .filter_map(|ent| {
            let p = ent.path();
            if !p.is_file() {
                return None;
            }
            let is_weight = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("safetensors") || e.eq_ignore_ascii_case("gguf")
            });
            is_weight
                .then(|| std::fs::metadata(&p).ok().map(|m| m.len() as usize))
                .flatten()
        })
        .fold(0usize, usize::saturating_add)
}

/// Candidate local directories searched for a `zen7-dflash2` checkpoint in priority order:
/// 1. `<model_dir>/../zen7-dflash2` (when `model_id` points to a local directory or file)
/// 2. `~/.hanzo/models/zen7-dflash2`
/// 3. `/data/models/zen7-dflash2`
pub fn dflash_candidate_dirs(model_id: &str, home_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut candidates = Vec::with_capacity(3);
    let model_path = Path::new(model_id);
    if model_path.exists() {
        let model_dir = if model_path.is_file() {
            model_path.parent()
        } else {
            Some(model_path)
        };
        if let Some(parent) = model_dir.and_then(Path::parent) {
            candidates.push(parent.join("zen7-dflash2"));
        }
    }
    if let Some(home) = home_dir {
        candidates.push(home.join(".hanzo").join("models").join("zen7-dflash2"));
    }
    candidates.push(PathBuf::from("/data/models/zen7-dflash2"));
    candidates
}

/// Resolve the DFlash 2 drafter `(path, block_size)` for `model_id` without unified-memory
/// headroom constraints (discrete VRAM GPU or CPU path).
///
/// Prefer [`resolve_dflash_for_model_with_headroom`] when running on unified-memory devices so
/// auto-discovered DFlash automatically skips when physical headroom is tight (requiring zero
/// `ENGINE_DFLASH=0` env vars).
pub fn auto_discover_dflash_for_model(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
) -> Option<(String, usize)> {
    resolve_dflash_for_model_with_headroom(model_id, explicit, disabled, None).unwrap_or(None)
}

/// Headroom-aware DFlash 2 drafter resolver for `model_id`:
/// - If `disabled` (`--no-dflash` or legacy `ENGINE_DFLASH=0`), returns `Ok(None)`.
/// - If `explicit` (`--dflash <path>`) is `Some(...)`:
///   - On unified-memory hosts (`available_headroom_bytes = Some(h)`), **fails closed** with
///     `ERR_UNIFIED_MEMORY_ADMISSION_DENIED` if `h < drafter_bytes` (no silent surprise when the
///     operator explicitly requested DFlash without sufficient room).
///   - Otherwise returns `Ok(Some(explicit))`.
/// - Otherwise, for Zen 7 models, auto-discovers a local `zen7-dflash2` directory containing both
///   `config.json` and `model.safetensors`:
///   - On unified-memory hosts (`Some(h)`), auto-enables seamlessly iff
///     `h >= drafter_bytes + 4 GiB` ([`DFLASH_AUTO_HEADROOM_MARGIN_BYTES`]); when headroom is
///     tight, cleanly logs `INFO` and returns `Ok(None)` so the primary model boots cleanly with
///     zero `ENGINE_DFLASH=0` env var and zero crash.
pub fn resolve_dflash_for_model_with_headroom(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    available_headroom_bytes: Option<usize>,
) -> anyhow::Result<Option<(String, usize)>> {
    let home = std::env::var_os("HOME").map(PathBuf::from);
    resolve_dflash_with_roots_and_headroom(
        model_id,
        explicit,
        disabled || dflash_env_disabled(),
        available_headroom_bytes,
        home.as_deref(),
        &[],
    )
}

/// Testable core of [`auto_discover_dflash_for_model`] allowing custom candidate roots.
pub fn auto_discover_dflash_with_roots(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    home_dir: Option<&Path>,
    extra_candidates: &[PathBuf],
) -> Option<(String, usize)> {
    resolve_dflash_with_roots_and_headroom(
        model_id,
        explicit,
        disabled,
        None,
        home_dir,
        extra_candidates,
    )
    .unwrap_or(None)
}

/// Testable core of [`resolve_dflash_for_model_with_headroom`] allowing custom candidate roots
/// and injected unified-memory headroom.
pub fn resolve_dflash_with_roots_and_headroom(
    model_id: &str,
    explicit: Option<&(String, usize)>,
    disabled: bool,
    available_headroom_bytes: Option<usize>,
    home_dir: Option<&Path>,
    extra_candidates: &[PathBuf],
) -> anyhow::Result<Option<(String, usize)>> {
    if disabled {
        return Ok(None);
    }
    if let Some(exp) = explicit {
        if let Some(headroom) = available_headroom_bytes {
            let drafter_path = Path::new(&exp.0);
            let drafter_bytes = estimate_dflash_checkpoint_bytes(drafter_path);
            if (drafter_bytes > 0 && headroom < drafter_bytes)
                || (drafter_path.exists() && headroom == 0)
            {
                anyhow::bail!(
                    "ERR_UNIFIED_MEMORY_ADMISSION_DENIED: explicit --dflash `{}` requires {:.2} GiB, \
                     but only {:.2} GiB unified-memory headroom remains after primary model + infra \
                     reserve + peer leases. Free host memory or omit --dflash.",
                    exp.0,
                    bytes_to_gib(drafter_bytes),
                    bytes_to_gib(headroom),
                );
            }
        }
        return Ok(Some(exp.clone()));
    }
    if !is_zen7_model_id(model_id) {
        return Ok(None);
    }
    let mut candidates = dflash_candidate_dirs(model_id, home_dir);
    candidates.extend(extra_candidates.iter().cloned());
    for dir in candidates {
        if is_valid_dflash_dir(&dir) {
            let resolved = dir.to_string_lossy().to_string();
            if let Some(headroom) = available_headroom_bytes {
                let drafter_bytes = estimate_dflash_checkpoint_bytes(&dir);
                let required = drafter_bytes.saturating_add(DFLASH_AUTO_HEADROOM_MARGIN_BYTES);
                if headroom < required {
                    info!(
                        "Auto-skipping optional Zen 7 DFlash 2 drafter at `{resolved}` for model \
                         `{model_id}`: unified-memory headroom {:.2} GiB < required {:.2} GiB \
                         (drafter {:.2} GiB + {:.2} GiB safety margin); primary model will boot \
                         cleanly without DFlash.",
                        bytes_to_gib(headroom),
                        bytes_to_gib(required),
                        bytes_to_gib(drafter_bytes),
                        bytes_to_gib(DFLASH_AUTO_HEADROOM_MARGIN_BYTES),
                    );
                    return Ok(None);
                }
                info!(
                    "Auto-discovered Zen 7 DFlash 2 drafter at `{resolved}` for model `{model_id}` \
                     (headroom {:.2} GiB >= required {:.2} GiB; pass --no-dflash to opt out).",
                    bytes_to_gib(headroom),
                    bytes_to_gib(required),
                );
                return Ok(Some((resolved, 0)));
            }
            info!(
                "Auto-discovered Zen 7 DFlash 2 drafter at `{resolved}` for model `{model_id}` \
                 (pass --no-dflash to opt out)."
            );
            return Ok(Some((resolved, 0)));
        }
    }
    Ok(None)
}

/// Resolve effective PagedAttention enablement when a DFlash drafter is attached.
///
/// Leaving `paged_attn=off` silently disables DFlash 2 verification on Metal/Vulkan and costs
/// ~50% decode speed at 4K context. When `dflash_attached` is `true` and the caller did NOT
/// explicitly disable PagedAttention (`explicit_paged_attn != Some(false)`), this enables
/// PagedAttention on any paged-capable accelerator (`CUDA`, `Metal`, `ROCm`, `Vulkan`, `NCCL`).
pub fn auto_paged_attn_for_dflash(
    device: &Device,
    explicit_paged_attn: Option<bool>,
    dflash_attached: bool,
) -> bool {
    let paged_path = device.is_cuda()
        || hanzo_engine::distributed::use_nccl()
        || device.is_metal()
        || device.is_rocm()
        || device.is_vulkan();
    if !paged_path {
        return false;
    }
    if let Some(explicit) = explicit_paged_attn {
        return explicit;
    }
    if dflash_attached && hanzo_engine::paged_attn_supported() {
        info!(
            "Auto-enabling PagedAttention for DFlash 2 speculative decoding \
             (pass --paged-attn off to opt out)."
        );
        return true;
    }
    hanzo_engine::paged_attn_default(device)
}

/// Build the current `LsaProfile` snapshot from the engine-wide LSA slot.
pub fn active_lsa_profile() -> LsaProfile {
    match LsaConfig::global() {
        Some(cfg) => LsaProfile {
            enabled: true,
            min_seq_len: cfg.min_seq_len,
            top_k: cfg.top_k,
            top_p: cfg.top_p,
            dispatches: LsaConfig::dispatches(),
        },
        None => LsaProfile {
            enabled: false,
            min_seq_len: DEFAULT_LSA_MIN_SEQ_LEN,
            top_k: DEFAULT_LSA_TOP_K,
            top_p: DEFAULT_LSA_TOP_P,
            dispatches: LsaConfig::dispatches(),
        },
    }
}

/// Build the `speculative_encoding` telemetry object for `/health`.
pub fn speculative_encoding_summary(
    prefix: &PrefixStats,
    profile: &AutoHardwareProfile,
) -> SpeculativeEncodingStatus {
    let (prefix_cache_enabled, prefix_cache_mode) = match prefix.mode {
        PrefixMode::Off => (false, "off".to_string()),
        PrefixMode::Sequence => (true, "sequences".to_string()),
        PrefixMode::Blocks(bs) => (true, format!("blocks({bs})")),
    };
    let total_lookups = prefix.hits + prefix.misses;
    let prefix_cache_hit_rate = if total_lookups > 0 {
        Some(((prefix.hits as f64 / total_lookups as f64) * 1000.0).round() / 1000.0)
    } else {
        None
    };
    SpeculativeEncodingStatus {
        qsa_sparse_prefill: profile.qsa_sparse_prefill,
        lsa: active_lsa_profile(),
        sparse_kv_tier: profile.sparse_kv_tier.clone(),
        prefix_cache_enabled,
        prefix_cache_mode,
        prefix_cache_hit_rate,
        chunked_wy_gdn: profile.chunked_wy_gdn,
    }
}

// Cached active hardware profile per initialized device location so `/health`
// reports the actual probed adapter (e.g. Mali-G720, Adreno, Radeon 780M, Intel Arc)
// without recreating a Vulkan instance on every health poll.
static ACTIVE_PROFILES: std::sync::LazyLock<
    std::sync::RwLock<std::collections::HashMap<hanzo_ml::DeviceLocation, AutoHardwareProfile>>,
> = std::sync::LazyLock::new(Default::default);

impl AutoHardwareProfile {
    /// Return the cached probed hardware profile for `device` (populated at startup by
    /// [`Self::apply_runtime_defaults`]), probing once and caching for GPU devices on a cache miss.
    pub(crate) fn for_health(device: &Device) -> Self {
        let profiles = ACTIVE_PROFILES.read().unwrap_or_else(|e| e.into_inner());
        if let Some(profile) = profiles.get(&device.location()) {
            return profile.clone();
        }
        drop(profiles);
        let detected = Self::detect_for_device(device);
        if !device.is_cpu() {
            ACTIVE_PROFILES
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(device.location(), detected.clone());
        }
        detected
    }

    fn backend_name(device: &Device) -> &'static str {
        if device.is_cuda() {
            "cuda"
        } else if device.is_metal() {
            "metal"
        } else if device.is_rocm() {
            "rocm"
        } else if device.is_vulkan() {
            "vulkan"
        } else {
            "cpu"
        }
    }

    /// Detect the optimal hardware profile for a concrete runtime [`Device`].
    pub fn detect_for_device(device: &Device) -> Self {
        if device.is_rocm() {
            if let Some(info) = hanzo_engine::rocm_device_info(device) {
                return Self::for_rocm_device(&info);
            }
        }
        if device.is_vulkan() {
            if let Some(info) = hanzo_engine::vulkan_device_info(device) {
                return Self::for_vulkan_device(&info);
            }
        }
        let backend = Self::backend_name(device);
        let sm_cap = hanzo_engine::cuda_device_compute_cap(device).or_else(|| {
            std::env::var("CUDA_COMPUTE_CAP")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
        });
        Self::for_backend(backend, sm_cap, cfg!(target_os = "ios"))
    }

    /// Build a tuned Vulkan hardware profile from probed adapter identity and `VK_KHR_cooperative_matrix`
    /// capabilities (covers Intel Arc B580 / Arc Pro B50 / Arc Pro B60 discrete VRAM cards, Core Ultra
    /// Xe2/Xe3 unified-memory iGPUs, AMD RDNA APUs/dGPUs, NVIDIA, and Apple/MoltenVK).
    pub fn for_vulkan_device(info: &VulkanDeviceInfo) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_backend("vulkan", None, false);
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        Self {
            profile_name: info.recommended_profile_name().to_string(),
            backend: "vulkan".to_string(),
            kv_cache_dtype: "Auto".to_string(),
            paged_attn_default: info.paged_attn_default(),
            recommended_max_seqs: info.recommended_max_seqs(),
            lsa,
            sparse_kv_tier,
            dflash_auto_discover,
            decode_graphs: !vulkan_graphs_env_disabled(),
            chunked_wy_gdn: true,
            qsa_sparse_prefill: true,
            effort_loops,
            vulkan: Some(VulkanHardwareSummary::from_device_info(info)),
            rocm: None,
        }
    }

    /// Build a tuned AMD ROCm / Instinct hardware profile from probed device identity and
    /// architecture capabilities (covers Instinct CDNA4 MI355X/MI350X `gfx950`, CDNA3
    /// MI325X/MI300X/MI300A `gfx942`, CDNA2 MI250X/MI210 `gfx90a`, RDNA4 `gfx120x`,
    /// Strix Halo RDNA3.5 `gfx115x`, and RDNA3 `gfx110x`).
    pub fn for_rocm_device(info: &RocmDeviceInfo) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_backend("rocm", None, false);
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        Self {
            profile_name: info.recommended_profile_name().to_string(),
            backend: "rocm".to_string(),
            kv_cache_dtype: info.recommended_kv_cache_dtype().to_string(),
            paged_attn_default: info.paged_attn_default(),
            recommended_max_seqs: info.recommended_max_seqs(),
            lsa,
            sparse_kv_tier,
            dflash_auto_discover,
            decode_graphs: true,
            chunked_wy_gdn: true,
            qsa_sparse_prefill: true,
            effort_loops,
            vulkan: None,
            rocm: Some(RocmHardwareSummary::from_device_info(info)),
        }
    }

    /// Detect the optimal hardware profile from compiled backend features and host platform.
    pub fn detect_host() -> Self {
        let backend = if cfg!(feature = "cuda") {
            "cuda"
        } else if cfg!(feature = "metal") {
            "metal"
        } else if cfg!(feature = "rocm") {
            "rocm"
        } else if cfg!(feature = "vulkan") {
            "vulkan"
        } else {
            "cpu"
        };
        let sm_cap = std::env::var("CUDA_COMPUTE_CAP")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok());
        Self::for_backend(backend, sm_cap, cfg!(target_os = "ios"))
    }

    /// Pure deterministic profile constructor (unit-tested across all 6 hardware classes).
    pub fn for_backend(backend: &str, cuda_sm_cap: Option<u32>, is_ios: bool) -> Self {
        let lsa = active_lsa_profile();
        let dflash_auto_discover = !dflash_env_disabled();
        let effort_loops = hanzo_engine::recurrence::effort_loops_enabled();
        let sparse_cfg = SparseKvTierConfig::for_backend(backend, cuda_sm_cap, is_ios);
        let sparse_kv_tier = SparseKvTierProfile::from_config(&sparse_cfg);

        match backend {
            "cuda" => {
                let sm = cuda_sm_cap.unwrap_or(121);
                let (profile_name, kv_cache_dtype, recommended_max_seqs) = if sm >= 100 {
                    ("nvidia-blackwell-cuda", "F8E4M3", 16)
                } else if sm >= 89 {
                    ("nvidia-ada-hopper-cuda", "F8E4M3", 16)
                } else {
                    ("nvidia-ampere-cuda", "Auto", 8)
                };
                Self {
                    profile_name: profile_name.to_string(),
                    backend: "cuda".to_string(),
                    kv_cache_dtype: kv_cache_dtype.to_string(),
                    paged_attn_default: true,
                    recommended_max_seqs,
                    lsa,
                    sparse_kv_tier,
                    dflash_auto_discover,
                    decode_graphs: !cuda_graphs_env_disabled(),
                    chunked_wy_gdn: true,
                    qsa_sparse_prefill: true,
                    effort_loops,
                    vulkan: None,
                    rocm: None,
                }
            }
            "metal" if is_ios => Self {
                profile_name: "ios-mobile-metal".to_string(),
                backend: "metal".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 2,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
            },
            "metal" => Self {
                profile_name: "apple-silicon-metal".to_string(),
                backend: "metal".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 8,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
            },
            "rocm" => Self {
                profile_name: "amd-strix-halo-rocm".to_string(),
                backend: "rocm".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 16,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: true,
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
            },
            "vulkan" => Self {
                // Without a probed Vulkan adapter (e.g. fallback or compile-time host check),
                // never mislabel arbitrary Vulkan GPUs (ARM Mali, Qualcomm Adreno, AMD, etc.)
                // as Intel Arc Xe2.
                profile_name: "vulkan-generic".to_string(),
                backend: "vulkan".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: true,
                recommended_max_seqs: 8,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: !vulkan_graphs_env_disabled(),
                chunked_wy_gdn: true,
                qsa_sparse_prefill: true,
                effort_loops,
                vulkan: None,
                rocm: None,
            },
            _ => Self {
                profile_name: "cpu-portable".to_string(),
                backend: "cpu".to_string(),
                kv_cache_dtype: "Auto".to_string(),
                paged_attn_default: false,
                recommended_max_seqs: 4,
                lsa,
                sparse_kv_tier,
                dflash_auto_discover,
                decode_graphs: false,
                chunked_wy_gdn: false,
                qsa_sparse_prefill: false,
                effort_loops,
                vulkan: None,
                rocm: None,
            },
        }
    }

    /// Resolve the effective [`PagedCacheType`] for this hardware profile and workload:
    /// 1. Explicit non-`Auto` CLI/API `requested` (`--pa-cache-type q4|q3|fp8|int8`) always wins.
    /// 2. Explicit `ENGINE_KV_CACHE_DTYPE` / `HANZO_KV_CACHE_DTYPE` env override wins next.
    /// 3. Zero-config auto-selection for high-concurrency / long-context workloads:
    ///    - `total_tokens >= 1M` (e.g. multi-session 512K+ or 1M+ aggregate) -> `Q3` (3-bit Polar/TurboQuant)
    ///    - `context_len >= 128K` or `total_tokens >= 256K` -> `Q4` (4-bit RHT + group-64 LM4)
    ///    - Otherwise preserves `Auto` (full precision / backend default).
    pub fn resolve_kv_cache_type(
        &self,
        requested: PagedCacheType,
        target_context_len: Option<usize>,
        max_seqs: usize,
    ) -> PagedCacheType {
        self.resolve_kv_cache_type_with_headroom(
            requested,
            kv_cache_dtype_env_override(),
            target_context_len,
            max_seqs,
            None,
        )
    }

    /// Headroom-aware variant of [`Self::resolve_kv_cache_type`]: when unified-memory headroom
    /// after primary weights + overhead + `infra_reserve` is tight (`< 8 GiB`), automatically
    /// promotes `Auto` KV cache to 4-bit `Q4` so bare `hanzo-engine serve -m <model>` fits
    /// without `--pa-cache-type` or `ENGINE_KV_CACHE_DTYPE`.
    pub fn resolve_kv_cache_type_for_headroom(
        &self,
        requested: PagedCacheType,
        target_context_len: Option<usize>,
        max_seqs: usize,
        available_headroom_bytes: Option<usize>,
    ) -> PagedCacheType {
        self.resolve_kv_cache_type_with_headroom(
            requested,
            kv_cache_dtype_env_override(),
            target_context_len,
            max_seqs,
            available_headroom_bytes,
        )
    }

    /// Resolve effective concurrent sequence limit without requiring `--max-seqs`:
    /// - Explicit `--max-seqs N` (`Some(n)`) always wins (`n.max(1)`).
    /// - Otherwise starts from the hardware profile's `recommended_max_seqs` and clamps cleanly
    ///   on tight unified-memory hosts (`< 8 GiB` headroom -> `<= 4`, `< 16 GiB` -> `<= 8`).
    pub fn resolve_max_seqs(
        &self,
        explicit: Option<usize>,
        available_headroom_bytes: Option<usize>,
    ) -> usize {
        if let Some(n) = explicit {
            return n.max(1);
        }
        let base = self.recommended_max_seqs.max(1);
        match available_headroom_bytes {
            Some(h) if h < TIGHT_UNIFIED_HEADROOM_BYTES => base.min(4),
            Some(h) if h < MODERATE_UNIFIED_HEADROOM_BYTES => base.min(8),
            _ => base,
        }
    }

    /// Record the KV cache type the engine will actually use, so the startup banner
    /// and `/observe` report it instead of the hardware recommendation. Below the
    /// Q4/Q3 tiers `resolve_kv_cache_type` returns `Auto` (full precision), while
    /// `kv_cache_dtype` may still hold the profile's recommendation (`F8E4M3` on
    /// sm >= 89).
    pub fn set_effective_kv_cache_type(&mut self, effective: PagedCacheType) {
        self.kv_cache_dtype = kv_cache_type_label(effective).to_string();
    }

    /// Record the resolved `max_seqs` so startup logs and `/health` reflect the active limit.
    pub fn set_effective_max_seqs(&mut self, max_seqs: usize) {
        self.recommended_max_seqs = max_seqs.max(1);
    }

    /// Record whether DFlash 2 was actually enabled after headroom checks.
    pub fn set_effective_dflash_auto(&mut self, enabled: bool) {
        self.dflash_auto_discover = enabled;
    }

    /// Deterministic testable core of [`Self::resolve_kv_cache_type`].
    pub fn resolve_kv_cache_type_with_env(
        &self,
        requested: PagedCacheType,
        env_override: Option<PagedCacheType>,
        target_context_len: Option<usize>,
        max_seqs: usize,
    ) -> PagedCacheType {
        self.resolve_kv_cache_type_with_headroom(
            requested,
            env_override,
            target_context_len,
            max_seqs,
            None,
        )
    }

    /// Deterministic testable core of [`Self::resolve_kv_cache_type_for_headroom`].
    pub fn resolve_kv_cache_type_with_headroom(
        &self,
        requested: PagedCacheType,
        env_override: Option<PagedCacheType>,
        target_context_len: Option<usize>,
        max_seqs: usize,
        available_headroom_bytes: Option<usize>,
    ) -> PagedCacheType {
        if requested != PagedCacheType::Auto {
            return requested;
        }
        if let Some(ov) = env_override {
            return ov;
        }
        let ctx = target_context_len.unwrap_or(0);
        let seqs = max_seqs.max(1);
        let total_tokens = ctx.saturating_mul(seqs);

        if ctx >= 524_288 && seqs >= 2 || total_tokens >= DEFAULT_AUTO_Q3_TOTAL_TOKENS {
            return PagedCacheType::Q3;
        }
        if ctx >= DEFAULT_AUTO_Q4_CONTEXT_LEN || total_tokens >= DEFAULT_AUTO_Q4_TOTAL_TOKENS {
            return PagedCacheType::Q4;
        }
        if available_headroom_bytes.is_some_and(|h| h < TIGHT_UNIFIED_HEADROOM_BYTES) {
            return PagedCacheType::Q4;
        }
        PagedCacheType::Auto
    }

    /// Install the zero-config [`SparseKvTierConfig`] resolved for this hardware profile into
    /// the engine-wide active config slot (unless explicitly opted out via
    /// `ENGINE_SPARSE_KV_TIER=0`).
    pub fn apply_runtime_defaults(&self, device: &Device) {
        let sm_cap = hanzo_engine::cuda_device_compute_cap(device).or_else(|| {
            std::env::var("CUDA_COMPUTE_CAP")
                .ok()
                .and_then(|v| v.trim().parse::<u32>().ok())
        });
        let cfg = SparseKvTierConfig::for_backend(&self.backend, sm_cap, cfg!(target_os = "ios"));
        SparseKvTierConfig::set_global(cfg);
        ACTIVE_PROFILES
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(device.location(), self.clone());
    }

    /// Log a concise one-line startup banner summarizing all active zero-env-var optimizations.
    pub fn log_startup(&self) {
        if let Some(rocm) = &self.rocm {
            info!(
                "AutoHardwareProfile [{}] backend={} arch={}({}) vram_mib={} unified={} wave={} \
                 fp8_mfma_ready={} mxfp4_mfma_ready={} kv_cache={} max_ctx={} paged_attn_default={} \
                 max_seqs={} lsa={}(min_seq={},k={},p={}) dflash_auto={} graphs={} chunked_wy={} \
                 qsa_sparse={} effort_loops={}",
                self.profile_name,
                self.backend,
                rocm.gcn_arch,
                rocm.arch_family,
                rocm.vram_mib,
                rocm.unified_memory,
                rocm.wavefront_size,
                rocm.fp8_mfma_ready,
                rocm.mxfp4_mfma_ready,
                self.kv_cache_dtype,
                rocm.recommended_max_context_len,
                self.paged_attn_default,
                self.recommended_max_seqs,
                self.lsa.enabled,
                self.lsa.min_seq_len,
                self.lsa.top_k,
                self.lsa.top_p,
                self.dflash_auto_discover,
                self.decode_graphs,
                self.chunked_wy_gdn,
                self.qsa_sparse_prefill,
                self.effort_loops,
            );
            return;
        }
        if let Some(vk) = &self.vulkan {
            info!(
                "AutoHardwareProfile [{}] backend={} arch={} vram_mib={} unified={} sg={} coopmat={} \
                 kv_cache={} paged_attn_default={} max_seqs={} lsa={}(min_seq={},k={},p={}) \
                 dflash_auto={} graphs={} chunked_wy={} qsa_sparse={} effort_loops={}",
                self.profile_name,
                self.backend,
                vk.architecture,
                vk.vram_mib,
                vk.unified_memory,
                vk.subgroup_size,
                vk.matrix_core_dtype,
                self.kv_cache_dtype,
                self.paged_attn_default,
                self.recommended_max_seqs,
                self.lsa.enabled,
                self.lsa.min_seq_len,
                self.lsa.top_k,
                self.lsa.top_p,
                self.dflash_auto_discover,
                self.decode_graphs,
                self.chunked_wy_gdn,
                self.qsa_sparse_prefill,
                self.effort_loops,
            );
            return;
        }
        info!(
            "AutoHardwareProfile [{}] backend={} kv_cache={} paged_attn_default={} max_seqs={} \
             lsa={}(min_seq={},k={},p={}) sparse_kv_tier={}(page={},hot={},idle_flex_ms={},radix={}) \
             dflash_auto={} graphs={} chunked_wy={} qsa_sparse={} effort_loops={}",
            self.profile_name,
            self.backend,
            self.kv_cache_dtype,
            self.paged_attn_default,
            self.recommended_max_seqs,
            self.lsa.enabled,
            self.lsa.min_seq_len,
            self.lsa.top_k,
            self.lsa.top_p,
            self.sparse_kv_tier.enabled,
            self.sparse_kv_tier.page_size,
            self.sparse_kv_tier.hot_pages_per_session,
            self.sparse_kv_tier.idle_flex_threshold_ms,
            self.sparse_kv_tier.radix_prefix_sharing,
            self.dflash_auto_discover,
            self.decode_graphs,
            self.chunked_wy_gdn,
            self.qsa_sparse_prefill,
            self.effort_loops,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_profile_covers_all_hardware_classes() {
        let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        assert_eq!(blackwell.profile_name, "nvidia-blackwell-cuda");
        assert_eq!(blackwell.kv_cache_dtype, "F8E4M3");
        assert!(blackwell.paged_attn_default);
        assert!(blackwell.decode_graphs);
        assert!(blackwell.chunked_wy_gdn);
        assert!(blackwell.qsa_sparse_prefill);

        let ampere = AutoHardwareProfile::for_backend("cuda", Some(80), false);
        assert_eq!(ampere.profile_name, "nvidia-ampere-cuda");
        assert_eq!(ampere.kv_cache_dtype, "Auto");

        let metal = AutoHardwareProfile::for_backend("metal", None, false);
        assert_eq!(metal.profile_name, "apple-silicon-metal");
        assert!(metal.chunked_wy_gdn);
        assert!(metal.qsa_sparse_prefill);

        let ios = AutoHardwareProfile::for_backend("metal", None, true);
        assert_eq!(ios.profile_name, "ios-mobile-metal");
        assert_eq!(ios.recommended_max_seqs, 2);

        let rocm = AutoHardwareProfile::for_backend("rocm", None, false);
        assert_eq!(rocm.profile_name, "amd-strix-halo-rocm");
        assert!(rocm.decode_graphs);

        let vulkan = AutoHardwareProfile::for_backend("vulkan", None, false);
        assert_eq!(vulkan.profile_name, "vulkan-generic");
        assert!(vulkan.vulkan.is_none());
        assert!(vulkan.qsa_sparse_prefill);

        let cpu = AutoHardwareProfile::for_backend("cpu", None, false);
        assert_eq!(cpu.profile_name, "cpu-portable");
        assert!(!cpu.paged_attn_default);
    }

    #[test]
    fn dflash_auto_discovery_finds_sibling_and_respects_opt_out_and_model_family() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("zen7-35b-a3b-nvfp4-v2f");
        let dflash_dir = tmp.path().join("zen7-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        std::fs::write(dflash_dir.join("model.safetensors"), "stub").unwrap();

        let model_str = model_dir.to_string_lossy().to_string();
        let found = auto_discover_dflash_with_roots(&model_str, None, false, None, &[]);
        assert_eq!(found, Some((dflash_dir.to_string_lossy().to_string(), 0)));

        // Disabled via --no-dflash / ENGINE_DFLASH=0 -> None
        assert_eq!(
            auto_discover_dflash_with_roots(&model_str, None, true, None, &[]),
            None
        );

        // Explicit --dflash always wins
        let explicit = ("/custom/dflash".to_string(), 8usize);
        assert_eq!(
            auto_discover_dflash_with_roots(&model_str, Some(&explicit), false, None, &[]),
            Some(explicit.clone())
        );

        // Non-Zen7 model never auto-attaches zen7-dflash2
        let non_zen = tmp.path().join("llama3-8b");
        std::fs::create_dir_all(&non_zen).unwrap();
        assert_eq!(
            auto_discover_dflash_with_roots(&non_zen.to_string_lossy(), None, false, None, &[]),
            None
        );
    }

    #[test]
    fn dflash_auto_discovery_is_headroom_aware_and_explicit_fails_closed() {
        let tmp = tempfile::tempdir().unwrap();
        let model_dir = tmp.path().join("zen7-35b-a3b-nvfp4-v2f");
        let dflash_dir = tmp.path().join("zen7-dflash2");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::create_dir_all(&dflash_dir).unwrap();
        std::fs::write(dflash_dir.join("config.json"), "{}").unwrap();
        // Sparse 2 GiB drafter checkpoint so metadata reports exact size without using disk.
        let weights = dflash_dir.join("model.safetensors");
        std::fs::File::create(&weights)
            .unwrap()
            .set_len((2 * GIB) as u64)
            .unwrap();

        let model_str = model_dir.to_string_lossy().to_string();
        let dflash_str = dflash_dir.to_string_lossy().to_string();
        assert_eq!(estimate_dflash_checkpoint_bytes(&dflash_dir), 2 * GIB);

        // 1. Ample headroom (10 GiB >= 2 GiB drafter + 4 GiB margin = 6 GiB) -> auto-enabled
        //    seamlessly with zero env vars.
        let ample = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(10 * GIB),
            None,
            &[],
        )
        .expect("ample headroom must succeed");
        assert_eq!(ample, Some((dflash_str.clone(), 0)));

        // Exact boundary (6 GiB == 2 GiB drafter + 4 GiB margin) -> auto-enabled.
        let boundary = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(6 * GIB),
            None,
            &[],
        )
        .expect("boundary headroom must succeed");
        assert_eq!(boundary, Some((dflash_str.clone(), 0)));

        // 2. Tight headroom (5 GiB < 6 GiB required, or 1 GiB) -> auto-discovered DFlash is
        //    cleanly skipped (Ok(None)) so primary model boots without ENGINE_DFLASH=0 or crash.
        let tight = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(5 * GIB),
            None,
            &[],
        )
        .expect("tight headroom must cleanly skip optional auto-discovered DFlash");
        assert_eq!(tight, None);

        let very_tight = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            false,
            Some(1 * GIB),
            None,
            &[],
        )
        .expect("very tight headroom must cleanly skip optional auto-discovered DFlash");
        assert_eq!(very_tight, None);

        // 3. Explicit --dflash with insufficient headroom (< 2 GiB drafter) MUST fail closed!
        let explicit = (dflash_str.clone(), 8usize);
        let err = resolve_dflash_with_roots_and_headroom(
            &model_str,
            Some(&explicit),
            false,
            Some(1 * GIB),
            None,
            &[],
        )
        .expect_err("explicit --dflash without enough headroom must fail closed")
        .to_string();
        assert!(err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"), "{err}");

        // Explicit --dflash when headroom covers the drafter (>= 2 GiB) succeeds even inside the
        // 4 GiB opportunistic auto-discovery margin.
        let explicit_ok = resolve_dflash_with_roots_and_headroom(
            &model_str,
            Some(&explicit),
            false,
            Some(3 * GIB),
            None,
            &[],
        )
        .expect("explicit --dflash with headroom >= drafter_bytes must succeed");
        assert_eq!(explicit_ok, Some(explicit));

        // 4. Explicit --no-dflash forces off even with ample headroom.
        let opted_out = resolve_dflash_with_roots_and_headroom(
            &model_str,
            None,
            true,
            Some(32 * GIB),
            None,
            &[],
        )
        .expect("--no-dflash must succeed");
        assert_eq!(opted_out, None);
    }

    #[test]
    fn zero_flag_max_seqs_and_kv_cache_adapt_to_unified_headroom() {
        let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        let cpu = AutoHardwareProfile::for_backend("cpu", None, false);

        // Ample headroom keeps hardware-recommended max_seqs and full-precision Auto KV cache.
        assert_eq!(blackwell.resolve_max_seqs(None, Some(32 * GIB)), 16);
        assert_eq!(cpu.resolve_max_seqs(None, Some(32 * GIB)), 4);
        assert_eq!(
            blackwell.resolve_kv_cache_type_with_headroom(
                PagedCacheType::Auto,
                None,
                Some(32_768),
                16,
                Some(32 * GIB),
            ),
            PagedCacheType::Q4 // 32768 * 16 = 524288 >= 262144
        );
        assert_eq!(
            blackwell.resolve_kv_cache_type_with_headroom(
                PagedCacheType::Auto,
                None,
                Some(8_192),
                4,
                Some(32 * GIB),
            ),
            PagedCacheType::Auto
        );

        // Moderate headroom (< 16 GiB) clamps max_seqs to <= 8; tight (< 8 GiB) clamps to <= 4
        // and promotes KV cache to compact Q4 with zero flags and zero env vars.
        assert_eq!(blackwell.resolve_max_seqs(None, Some(12 * GIB)), 8);
        assert_eq!(blackwell.resolve_max_seqs(None, Some(4 * GIB)), 4);
        assert_eq!(
            blackwell.resolve_kv_cache_type_with_headroom(
                PagedCacheType::Auto,
                None,
                Some(8_192),
                4,
                Some(4 * GIB),
            ),
            PagedCacheType::Q4
        );

        // Explicit --max-seqs and --pa-cache-type always win.
        assert_eq!(blackwell.resolve_max_seqs(Some(24), Some(4 * GIB)), 24);
        assert_eq!(
            blackwell.resolve_kv_cache_type_with_headroom(
                PagedCacheType::F8E4M3,
                None,
                Some(8_192),
                4,
                Some(4 * GIB),
            ),
            PagedCacheType::F8E4M3
        );
    }

    #[test]
    fn dflash_auto_enables_paged_attn_unless_explicitly_disabled() {
        // On CPU, paged_attn stays false even with dflash_attached.
        assert!(!auto_paged_attn_for_dflash(&Device::Cpu, None, true));
        assert!(!auto_paged_attn_for_dflash(&Device::Cpu, Some(false), true));
    }

    #[test]
    fn speculative_encoding_reports_active_prefill_acceleration_and_hit_rate() {
        let profile = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        let prefix = PrefixStats {
            mode: PrefixMode::Blocks(16),
            hits: 19,
            misses: 1,
            tokens_saved: 0,
            entries: 0,
            stores: 0,
            evicted: 0,
        };
        let enc = speculative_encoding_summary(&prefix, &profile);
        assert!(enc.qsa_sparse_prefill);
        assert!(enc.chunked_wy_gdn);
        assert!(enc.prefix_cache_enabled);
        assert_eq!(enc.prefix_cache_mode, "blocks(16)");
        assert_eq!(enc.prefix_cache_hit_rate, Some(0.95));
        assert!(enc.sparse_kv_tier.enabled);
        assert_eq!(enc.sparse_kv_tier.page_size, 64);
        assert_eq!(enc.sparse_kv_tier.hot_pages_per_session, 128);
        assert!(enc.sparse_kv_tier.radix_prefix_sharing);
    }

    #[test]
    fn sparse_kv_tier_zero_config_defaults_cover_all_backends() {
        for (backend, sm, is_ios, expected_hot) in [
            ("cuda", Some(121), false, 128usize),
            ("cuda", Some(89), false, 128),
            ("cuda", Some(80), false, 64),
            ("metal", None, false, 128),
            ("metal", None, true, 32),
            ("rocm", None, false, 128),
            ("vulkan", None, false, 96),
            ("cpu", None, false, 64),
        ] {
            let profile = AutoHardwareProfile::for_backend(backend, sm, is_ios);
            assert!(profile.sparse_kv_tier.enabled);
            assert_eq!(profile.sparse_kv_tier.page_size, 64);
            assert_eq!(profile.sparse_kv_tier.hot_pages_per_session, expected_hot);
            assert!(profile.sparse_kv_tier.idle_flex_threshold_ms > 0);
            assert!(profile.sparse_kv_tier.radix_prefix_sharing);
        }

        let cpu_profile = AutoHardwareProfile::for_backend("cpu", None, false);
        cpu_profile.apply_runtime_defaults(&Device::Cpu);
        assert_eq!(AutoHardwareProfile::for_health(&Device::Cpu), cpu_profile);
        let global = SparseKvTierConfig::global().expect("global sparse kv tier config set");
        assert!(global.enabled);
        assert_eq!(global.page_size, 64);
    }

    #[test]
    fn reported_kv_cache_dtype_follows_the_resolved_type() {
        // Blackwell recommends F8E4M3, but a short-context, low-concurrency workload
        // resolves to Auto (full precision); the profile must then report Auto.
        let mut blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        assert_eq!(blackwell.kv_cache_dtype, "F8E4M3");
        let effective =
            blackwell.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(40_960), 4);
        assert_eq!(effective, PagedCacheType::Auto);
        blackwell.set_effective_kv_cache_type(effective);
        assert_eq!(blackwell.kv_cache_dtype, "Auto");

        // Long context resolves to Q4 and is reported as such.
        let mut long_ctx = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        let effective =
            long_ctx.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(131_072), 1);
        long_ctx.set_effective_kv_cache_type(effective);
        assert_eq!(long_ctx.kv_cache_dtype, "Q4");
    }

    #[test]
    fn auto_profile_selects_q4_and_q3_for_long_context_and_respects_overrides() {
        let metal = AutoHardwareProfile::for_backend("metal", None, false);
        let blackwell = AutoHardwareProfile::for_backend("cuda", Some(121), false);
        let rocm = AutoHardwareProfile::for_backend("rocm", None, false);
        let vulkan = AutoHardwareProfile::for_backend("vulkan", None, false);

        for profile in [&metal, &blackwell, &rocm, &vulkan] {
            // Short context / default -> Auto
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(32_768), 4),
                PagedCacheType::Auto
            );
            // High-concurrency / >=128K context -> Q4
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(
                    PagedCacheType::Auto,
                    None,
                    Some(131_072),
                    1
                ),
                PagedCacheType::Q4
            );
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(PagedCacheType::Auto, None, Some(65_536), 4),
                PagedCacheType::Q4
            );
            // Ultra-long / 1M+ aggregate token demand -> Q3 Polar/TurboQuant
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(
                    PagedCacheType::Auto,
                    None,
                    Some(1_048_576),
                    1
                ),
                PagedCacheType::Q3
            );
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(
                    PagedCacheType::Auto,
                    None,
                    Some(524_288),
                    2
                ),
                PagedCacheType::Q3
            );
            // Explicit CLI override always wins over env and auto heuristics
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(
                    PagedCacheType::F8E4M3,
                    Some(PagedCacheType::Q3),
                    Some(1_048_576),
                    4
                ),
                PagedCacheType::F8E4M3
            );
            // Env override wins when CLI is Auto
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(
                    PagedCacheType::Auto,
                    Some(PagedCacheType::Q4),
                    Some(4_096),
                    1
                ),
                PagedCacheType::Q4
            );
            assert_eq!(
                profile.resolve_kv_cache_type_with_env(
                    PagedCacheType::Auto,
                    Some(PagedCacheType::Auto),
                    Some(1_048_576),
                    4
                ),
                PagedCacheType::Auto
            );
        }
    }

    #[test]
    fn vulkan_auto_profile_distinguishes_intel_battlemage_core_ultra_and_amd() {
        use hanzo_engine::{
            classify_intel_arch, VulkanCoopMatCaps, VulkanDeviceType, VulkanVendor, VENDOR_ID_AMD,
            VENDOR_ID_APPLE, VENDOR_ID_ARM, VENDOR_ID_INTEL, VENDOR_ID_NVIDIA, VENDOR_ID_QUALCOMM,
        };
        const GIB: u64 = 1024 * 1024 * 1024;

        let xmx = VulkanCoopMatCaps {
            f16_16x16x16: true,
            f16_8x16x16: true,
            bf16_16x16x16: true,
            i8_16x16x16: false,
            active_f16_tile: Some((16, 16, 16)),
            shader_float16: true,
            shader_bfloat16: true,
            int_dot8: true,
        };

        let mk_info = |name: &str,
                       vendor_id: u32,
                       device_id: u32,
                       device_type: VulkanDeviceType,
                       vram_gib: u64,
                       sg: u32,
                       native_sg: u32,
                       pin: Option<u32>,
                       cm: VulkanCoopMatCaps| VulkanDeviceInfo {
            ordinal: 0,
            name: name.to_string(),
            vendor_id,
            device_id,
            vendor: VulkanVendor::from_vendor_id_and_name(vendor_id, name),
            device_type,
            intel_arch: classify_intel_arch(vendor_id, device_id, name, device_type),
            api_version_major: 1,
            api_version_minor: 3,
            api_version_patch: 281,
            device_local_bytes: vram_gib * GIB,
            available_memory_bytes: Some(vram_gib * GIB),
            has_memory_budget: true,
            subgroup_size: sg,
            native_subgroup_size: native_sg,
            required_subgroup_size: pin,
            coopmat: cm,
            supports_mmq_q4k_wave64: sg == 64 && cm.i8_16x16x16,
        };

        let b60 = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) Pro B60 Graphics",
            VENDOR_ID_INTEL,
            0xe211,
            VulkanDeviceType::DiscreteGpu,
            24,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(b60.profile_name, "intel-arc-pro-b60-vulkan");
        assert!(b60.paged_attn_default);
        assert_eq!(b60.recommended_max_seqs, 16);
        assert!(b60.decode_graphs);
        assert!(b60.chunked_wy_gdn);
        let b60_vk = b60.vulkan.as_ref().expect("vulkan summary");
        assert!(!b60_vk.unified_memory);
        assert_eq!(b60_vk.vram_mib, 24 * 1024);
        assert_eq!(b60_vk.coopmat_f16_tile, Some((16, 16, 16)));
        assert!(b60_vk.coopmat_bf16_ready);

        let b50 = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) Pro B50 Graphics",
            VENDOR_ID_INTEL,
            0xe210,
            VulkanDeviceType::DiscreteGpu,
            16,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(b50.profile_name, "intel-arc-pro-b50-vulkan");
        assert!(b50.paged_attn_default);
        assert_eq!(b50.recommended_max_seqs, 12);

        let b580 = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) B580 Graphics",
            VENDOR_ID_INTEL,
            0xe20b,
            VulkanDeviceType::DiscreteGpu,
            12,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(b580.profile_name, "intel-arc-b580-vulkan");
        assert!(b580.paged_attn_default);
        assert_eq!(b580.recommended_max_seqs, 8);

        let xe2_igpu = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) 140V GPU (LNL)",
            VENDOR_ID_INTEL,
            0x64a0,
            VulkanDeviceType::IntegratedGpu,
            32,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(xe2_igpu.profile_name, "intel-core-ultra-xe2-vulkan");
        assert!(!xe2_igpu.paged_attn_default);
        assert_eq!(xe2_igpu.recommended_max_seqs, 8);
        assert!(xe2_igpu.vulkan.as_ref().unwrap().unified_memory);

        let xe3_igpu = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "Intel(R) Arc(TM) B390 Graphics (PTL Xe3)",
            VENDOR_ID_INTEL,
            0xb080,
            VulkanDeviceType::IntegratedGpu,
            16,
            32,
            16,
            Some(32),
            xmx,
        ));
        assert_eq!(xe3_igpu.profile_name, "intel-core-ultra-xe3-vulkan");
        assert!(!xe3_igpu.paged_attn_default);
        assert_eq!(xe3_igpu.recommended_max_seqs, 4);

        let amd_apu = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "AMD Radeon 8060S Graphics (RADV GFX1151)",
            VENDOR_ID_AMD,
            0x1586,
            VulkanDeviceType::IntegratedGpu,
            96,
            64,
            64,
            None,
            VulkanCoopMatCaps {
                f16_16x16x16: true,
                i8_16x16x16: true,
                active_f16_tile: Some((16, 16, 16)),
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
        ));
        assert_eq!(amd_apu.profile_name, "amd-radeon-apu-vulkan");
        assert!(!amd_apu.paged_attn_default);
        assert_eq!(amd_apu.recommended_max_seqs, 8);

        // AMD Radeon 780M (RDNA3 APU)
        let radeon_780m = AutoHardwareProfile::for_vulkan_device(&mk_info(
            "AMD Radeon 780M (RADV PHOENIX)",
            VENDOR_ID_AMD,
            0x15bf,
            VulkanDeviceType::IntegratedGpu,
            16,
            64,
            64,
            None,
            VulkanCoopMatCaps {
                f16_16x16x16: true,
                i8_16x16x16: true,
                active_f16_tile: Some((16, 16, 16)),
                shader_float16: true,
                int_dot8: true,
                ..Default::default()
            },
        ));
        assert_eq!(radeon_780m.profile_name, "amd-radeon-apu-vulkan");
        assert!(!radeon_780m.paged_attn_default);
        assert_eq!(radeon_780m.recommended_max_seqs, 4);
        let r780m_vk = radeon_780m.vulkan.as_ref().expect("radeon 780m summary");
        assert_eq!(r780m_vk.vendor, "amd");
        assert_eq!(r780m_vk.architecture, "amd-rdna-w64");
        assert!(r780m_vk.unified_memory);

        // ARM Mali-G720 (0x13B5), Qualcomm Adreno (0x5143), Apple (0x106B), NVIDIA (0x10DE),
        // and unknown vendor fallback (0xFFFF) must NEVER fall through to intel-arc-xe2-vulkan.
        for (name, vendor_id, dev_type, sg, expected_profile, expected_vendor, expected_arch) in [
            (
                "Mali-G720 (PanVK)",
                VENDOR_ID_ARM,
                VulkanDeviceType::IntegratedGpu,
                16,
                "arm-mali-vulkan",
                "arm",
                "arm-mali",
            ),
            (
                "Mali-G720-Immortalis MC12",
                VENDOR_ID_ARM,
                VulkanDeviceType::IntegratedGpu,
                16,
                "arm-mali-vulkan",
                "arm",
                "arm-mali",
            ),
            (
                "Immortalis-G925",
                VENDOR_ID_ARM,
                VulkanDeviceType::IntegratedGpu,
                16,
                "arm-mali-vulkan",
                "arm",
                "arm-mali",
            ),
            (
                "Panfrost G720",
                0,
                VulkanDeviceType::IntegratedGpu,
                16,
                "arm-mali-vulkan",
                "arm",
                "arm-mali",
            ),
            (
                "ARM Generic GPU",
                VENDOR_ID_ARM,
                VulkanDeviceType::IntegratedGpu,
                16,
                "arm-vulkan",
                "arm",
                "arm-vulkan",
            ),
            (
                "Turnip Adreno (TM) 740",
                VENDOR_ID_QUALCOMM,
                VulkanDeviceType::IntegratedGpu,
                64,
                "qualcomm-adreno-vulkan",
                "qualcomm",
                "qualcomm-adreno",
            ),
            (
                "Adreno (TM) 750",
                VENDOR_ID_QUALCOMM,
                VulkanDeviceType::IntegratedGpu,
                64,
                "qualcomm-adreno-vulkan",
                "qualcomm",
                "qualcomm-adreno",
            ),
            (
                "Freedreno Turnip A750",
                0,
                VulkanDeviceType::IntegratedGpu,
                64,
                "qualcomm-adreno-vulkan",
                "qualcomm",
                "qualcomm-adreno",
            ),
            (
                "Qualcomm Generic GPU",
                VENDOR_ID_QUALCOMM,
                VulkanDeviceType::IntegratedGpu,
                64,
                "qualcomm-vulkan",
                "qualcomm",
                "qualcomm-vulkan",
            ),
            (
                "Apple M4 Max",
                VENDOR_ID_APPLE,
                VulkanDeviceType::IntegratedGpu,
                32,
                "apple-silicon-vulkan",
                "apple",
                "apple-w32",
            ),
            (
                "NVIDIA GeForce RTX 4090",
                VENDOR_ID_NVIDIA,
                VulkanDeviceType::DiscreteGpu,
                32,
                "nvidia-vulkan",
                "nvidia",
                "nvidia-w32",
            ),
            (
                "Unknown Vendor GPU",
                0xffff,
                VulkanDeviceType::IntegratedGpu,
                32,
                "vulkan-generic",
                "other",
                "vulkan-generic",
            ),
        ] {
            let detected = AutoHardwareProfile::for_vulkan_device(&mk_info(
                name,
                vendor_id,
                0,
                dev_type,
                12,
                sg,
                sg,
                None,
                VulkanCoopMatCaps::default(),
            ));
            assert_eq!(detected.profile_name, expected_profile, "adapter={name}");
            assert_ne!(
                detected.profile_name, "intel-arc-xe2-vulkan",
                "non-Intel adapter {name} must never be labeled intel-arc-xe2-vulkan"
            );
            let vk = detected.vulkan.as_ref().expect("vulkan summary");
            assert_eq!(vk.vendor, expected_vendor, "adapter={name}");
            assert_eq!(vk.architecture, expected_arch, "adapter={name}");
            assert_eq!(vk.device_name, name);
        }
    }

    #[test]
    fn rocm_auto_profile_covers_instinct_cdna2_3_4_and_rdna_generations() {
        use hanzo_engine::classify_rocm_device;
        const GIB: u64 = 1024 * 1024 * 1024;

        let mi355x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Instinct MI355X",
            "gfx950",
            288 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x75a0),
            Some(256),
            None,
        ));
        assert_eq!(mi355x.profile_name, "amd-instinct-mi355x-rocm");
        assert_eq!(mi355x.backend, "rocm");
        assert_eq!(mi355x.kv_cache_dtype, "F8E4M3");
        assert!(mi355x.paged_attn_default);
        assert_eq!(mi355x.recommended_max_seqs, 128);
        assert!(mi355x.decode_graphs);
        let mi355x_r = mi355x.rocm.as_ref().expect("rocm summary");
        assert_eq!(mi355x_r.gcn_arch, "gfx950");
        assert_eq!(mi355x_r.arch_family, "CDNA4");
        assert!(!mi355x_r.unified_memory);
        assert_eq!(mi355x_r.wavefront_size, 64);
        assert_eq!(mi355x_r.recommended_max_context_len, 262_144);
        assert!(mi355x_r.fp8_mfma_ready);
        assert!(mi355x_r.mxfp4_mfma_ready);
        assert!(mi355x_r.bf16_mfma_ready);
        assert!(!mi355x_r.fp8_kernel_compiled);
        assert!(!mi355x_r.mxfp4_kernel_compiled);

        let mi325x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Instinct MI325X",
            "gfx942:sramecc+:xnack-",
            256 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x74a5),
            Some(304),
            None,
        ));
        assert_eq!(mi325x.profile_name, "amd-instinct-mi325x-rocm");
        assert_eq!(mi325x.kv_cache_dtype, "F8E4M3");
        assert_eq!(mi325x.recommended_max_seqs, 96);
        assert_eq!(
            mi325x.rocm.as_ref().unwrap().recommended_max_context_len,
            262_144
        );
        assert!(!mi325x.rocm.as_ref().unwrap().unified_memory);

        let mi300x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Instinct MI300X",
            "gfx942:sramecc+:xnack-",
            192 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x74a1),
            Some(304),
            None,
        ));
        assert_eq!(mi300x.profile_name, "amd-instinct-mi300x-rocm");
        assert_eq!(mi300x.kv_cache_dtype, "F8E4M3");
        assert_eq!(mi300x.recommended_max_seqs, 64);
        assert_eq!(
            mi300x.rocm.as_ref().unwrap().recommended_max_context_len,
            262_144
        );
        assert!(!mi300x.rocm.as_ref().unwrap().unified_memory);

        let mi300a = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Instinct MI300A",
            "gfx942",
            128 * GIB,
            None,
            Some(64),
            Some(true),
            Some(0x74a0),
            Some(228),
            None,
        ));
        assert_eq!(mi300a.profile_name, "amd-instinct-mi300a-rocm");
        assert_eq!(mi300a.recommended_max_seqs, 32);
        assert!(mi300a.rocm.as_ref().unwrap().unified_memory);

        let mi250x = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Instinct MI250X",
            "gfx90a",
            64 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x7408),
            Some(110),
            None,
        ));
        assert_eq!(mi250x.profile_name, "amd-instinct-cdna2-rocm");
        assert_eq!(mi250x.kv_cache_dtype, "Auto");
        assert_eq!(mi250x.recommended_max_seqs, 32);
        assert!(!mi250x.rocm.as_ref().unwrap().unified_memory);
        assert!(mi250x.rocm.as_ref().unwrap().bf16_mfma_ready);
        assert!(!mi250x.rocm.as_ref().unwrap().fp8_mfma_ready);

        let rdna4 = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Radeon RX 9070 XT",
            "gfx1201",
            16 * GIB,
            None,
            Some(32),
            Some(false),
            Some(0x7550),
            Some(64),
            None,
        ));
        assert_eq!(rdna4.profile_name, "amd-radeon-rdna4-rocm");
        assert!(!rdna4.rocm.as_ref().unwrap().unified_memory);
        assert_eq!(rdna4.rocm.as_ref().unwrap().wavefront_size, 32);
        assert!(rdna4.rocm.as_ref().unwrap().fp8_mfma_ready);

        let halo = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Radeon 8060S Graphics",
            "gfx1151",
            128 * GIB,
            None,
            Some(32),
            Some(true),
            Some(0x1586),
            Some(40),
            None,
        ));
        assert_eq!(halo.profile_name, "amd-strix-halo-rocm");
        assert!(halo.rocm.as_ref().unwrap().unified_memory);
        assert_eq!(halo.rocm.as_ref().unwrap().wavefront_size, 32);

        let rdna3 = AutoHardwareProfile::for_rocm_device(&classify_rocm_device(
            0,
            "AMD Radeon RX 7900 XTX",
            "gfx1100",
            24 * GIB,
            None,
            Some(32),
            Some(false),
            Some(0x744c),
            Some(96),
            None,
        ));
        assert_eq!(rdna3.profile_name, "amd-radeon-rdna3-rocm");
        assert!(!rdna3.rocm.as_ref().unwrap().unified_memory);
        assert_eq!(rdna3.rocm.as_ref().unwrap().wavefront_size, 32);
    }
}
