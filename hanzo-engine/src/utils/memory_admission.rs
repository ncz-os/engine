//! Atomic, cross-process physical-memory admission control for unified-memory hosts.
//!
//! On unified-memory architectures (NVIDIA Grace-Blackwell GB10/GH200, AMD Strix Halo ROCm/Vulkan,
//! Apple Silicon Metal), GPU weight and KV allocations consume non-swappable wired physical RAM
//! shared directly with the OS kernel, `sqld`, `k3s`, `hanzod`, and userspace services.
//!
//! A single-process preflight check is insufficient because:
//! 1. Two processes starting concurrently race on `/proc/meminfo` (`MemAvailable`) before either
//!    wires its weights into GPU memory (TOCTOU).
//! 2. An agent or operator launching a second `hanzo-engine` binary on another port can exhaust
//!    physical RAM and wedge host userspace while swap is miscounted as free capacity.
//!
//! This module enforces a shared, `flock(2)`-serialized reservation ledger (zero extra daemons):
//! - Counts **physical RAM only** (never swap).
//! - Reserves an infrastructure floor (`infra_reserve_bytes`) so `sshd`, `k3s`, `sqld`, and
//!   `hanzod` cannot be starved.
//! - Atomically acquires weight + overhead reservations **before** model loading allocates GPU
//!   memory, and atomically validates/expands the same lease **before** KV cache allocation.
//! - Auto-reaps crashed/SIGKILLed holders via PID liveness + Linux `/proc/<pid>/stat` start time.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use hanzo_ml::Device;
use serde::{Deserialize, Serialize};
use tracing::{info, warn};

const GIB: usize = 1024 * 1024 * 1024;
const MIB: usize = 1024 * 1024;

/// Models with weight footprint >= 8 GiB count as a "large inference instance".
/// By default, at most 1 large inference instance may run concurrently on a unified-memory node
/// (small sidecars such as 2 GiB classifiers still coexist cleanly within the physical budget).
pub const LARGE_MODEL_THRESHOLD_BYTES: usize = 8 * GIB;

/// Default runtime/activation overhead added to each admitted model's weight + KV reservation.
pub const DEFAULT_RUNTIME_OVERHEAD_BYTES: usize = 2 * GIB;

/// Conservative resident working-set estimate for demand-paged SSD-mmapped PLE tables
/// (`*-ple-*.gguf`, `ple-*.safetensors`). Host `MAP_SHARED` PLE tables are never wired wholesale
/// into GPU RAM; active touched pages are ~0.2 GiB rather than the full ~20 GiB on-disk file.
pub const PLE_MMAP_RESIDENT_ESTIMATE_BYTES: usize = 256 * MIB;

/// Minimum infrastructure reserve enforced on >=16 GiB unified-memory hosts so an environment
/// override cannot silently zero out OS/database headroom.
const MIN_INFRA_RESERVE_BYTES: usize = 2 * GIB;

/// Physical host memory snapshot (explicitly excludes swap from capacity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhysicalMemory {
    pub total_bytes: usize,
    pub available_bytes: usize,
    pub swap_used_bytes: usize,
}

impl PhysicalMemory {
    /// Reads current physical RAM from the OS without treating swap as available capacity.
    pub fn read_host() -> anyhow::Result<Self> {
        #[cfg(target_os = "linux")]
        {
            Self::read_linux_proc_meminfo("/proc/meminfo")
        }
        #[cfg(target_os = "macos")]
        {
            Self::read_macos_physical()
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            use sysinfo::{MemoryRefreshKind, RefreshKind, System};
            let sys = System::new_with_specifics(
                RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
            );
            Ok(Self {
                total_bytes: usize::try_from(sys.total_memory())?,
                available_bytes: usize::try_from(sys.available_memory())?,
                swap_used_bytes: 0,
            })
        }
    }

    #[cfg(any(target_os = "linux", test))]
    pub(crate) fn parse_linux_meminfo(content: &str) -> anyhow::Result<Self> {
        let mut mem_total_kb: Option<u64> = None;
        let mut mem_avail_kb: Option<u64> = None;
        let mut mem_free_kb: Option<u64> = None;
        let mut swap_total_kb: u64 = 0;
        let mut swap_free_kb: u64 = 0;

        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val) = parts.next().and_then(|v| v.parse::<u64>().ok()) else {
                continue;
            };
            match key {
                "MemTotal:" => mem_total_kb = Some(val),
                "MemAvailable:" => mem_avail_kb = Some(val),
                "MemFree:" => mem_free_kb = Some(val),
                "SwapTotal:" => swap_total_kb = val,
                "SwapFree:" => swap_free_kb = val,
                _ => {}
            }
        }

        let total_kb =
            mem_total_kb.ok_or_else(|| anyhow::anyhow!("missing MemTotal in /proc/meminfo"))?;
        // Strictly physical RAM: MemAvailable (or MemFree fallback), NEVER SwapFree/SwapTotal.
        let avail_kb = mem_avail_kb.or(mem_free_kb).unwrap_or(0);
        let swap_used_kb = swap_total_kb.saturating_sub(swap_free_kb);

        Ok(Self {
            total_bytes: usize::try_from(total_kb.saturating_mul(1024))?,
            available_bytes: usize::try_from(avail_kb.saturating_mul(1024))?,
            swap_used_bytes: usize::try_from(swap_used_kb.saturating_mul(1024))?,
        })
    }

    #[cfg(target_os = "linux")]
    fn read_linux_proc_meminfo(path: &str) -> anyhow::Result<Self> {
        let content = fs::read_to_string(path)?;
        let mut phys = Self::parse_linux_meminfo(&content)?;
        // On Linux AMD APUs (e.g. Strix Halo gfx1151), cap live total/available headroom by DRM
        // GTT+VRAM counters when kernel TTM limits are tighter than physical RAM so KV admission
        // never triggers AMDGPU page faults under multi-user (c=10) load.
        #[cfg(any(feature = "rocm", feature = "vulkan"))]
        if let Some(drm) = crate::utils::memory_usage::read_linux_drm_gpu_memory() {
            if drm.gtt_total > 0 && drm.vram_total <= phys.total_bytes / 2 {
                phys.total_bytes = phys.total_bytes.min(drm.total_pool());
                phys.available_bytes = phys.available_bytes.min(drm.total_free());
            }
        }
        Ok(phys)
    }

    #[cfg(target_os = "macos")]
    fn read_macos_physical() -> anyhow::Result<Self> {
        let total_out = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()?;
        let total_bytes = String::from_utf8(total_out.stdout)?
            .trim()
            .parse::<usize>()?;

        // Read reclaimable/free physical pages via `vm_stat` (excludes swap).
        let vm_out = std::process::Command::new("vm_stat").output()?;
        let text = String::from_utf8_lossy(&vm_out.stdout);
        let page_size = text
            .lines()
            .next()
            .and_then(|l| l.split("page size of ").nth(1))
            .and_then(|s| s.split_whitespace().next())
            .and_then(|n| n.parse::<usize>().ok())
            .unwrap_or(16384);

        let parse_pages = |prefix: &str| -> usize {
            text.lines()
                .find(|l| l.starts_with(prefix))
                .and_then(|l| l.split(':').nth(1))
                .map(|s| s.trim().trim_end_matches('.'))
                .and_then(|n| n.parse::<usize>().ok())
                .unwrap_or(0)
        };

        let free_pages = parse_pages("Pages free")
            + parse_pages("Pages inactive")
            + parse_pages("Pages speculative")
            + parse_pages("Pages purgeable");
        let available_bytes = free_pages.saturating_mul(page_size).min(total_bytes);

        let swap_out = std::process::Command::new("sysctl")
            .args(["-n", "vm.swapusage"])
            .output()
            .ok();
        let swap_used_bytes = swap_out
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| {
                let used = s.split("used = ").nth(1)?.split_whitespace().next()?;
                if let Some(m) = used.strip_suffix('M') {
                    m.parse::<f64>().ok().map(|v| (v * MIB as f64) as usize)
                } else if let Some(g) = used.strip_suffix('G') {
                    g.parse::<f64>().ok().map(|v| (v * GIB as f64) as usize)
                } else {
                    None
                }
            })
            .unwrap_or(0);

        Ok(Self {
            total_bytes,
            available_bytes,
            swap_used_bytes,
        })
    }
}

/// Host unified-memory admission budget derived from physical RAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionPolicy {
    /// Physical RAM floor strictly reserved for OS, `sshd`, `k3s`, `sqld`, and `hanzod`.
    pub infra_reserve_bytes: usize,
    /// Maximum aggregate inference reservation allowed across all live model leases on this host.
    pub host_budget_bytes: usize,
    /// Maximum number of concurrent large (>= 8 GiB weight) inference instances allowed on this
    /// unified-memory host (default `1`).
    pub max_concurrent_large_models: usize,
}

impl AdmissionPolicy {
    /// Derives the enforceable policy for a unified-memory host from its physical RAM.
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn for_host(phys: PhysicalMemory) -> Self {
        #[cfg(target_os = "macos")]
        let default_reserve = if phys.total_bytes >= 16 * GIB {
            // macOS `vm_stat` available bytes already exclude wired kernel + active desktop apps;
            // reserve 12.5% (min 4 GiB, e.g. 8 GiB on 64 GiB Mac) as an untouched safety buffer.
            (4 * GIB).max(phys.total_bytes / 8)
        } else {
            phys.total_bytes / 4
        };
        #[cfg(not(target_os = "macos"))]
        let default_reserve = if phys.total_bytes >= 64 * GIB {
            (24 * GIB).max(phys.total_bytes / 5)
        } else if phys.total_bytes >= 16 * GIB {
            (4 * GIB).max(phys.total_bytes / 4)
        } else {
            phys.total_bytes / 4
        };

        let env_reserve = std::env::var("HANZO_INFRA_RESERVE_MIB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|mib| mib.saturating_mul(MIB))
            .or_else(|| {
                std::env::var("HANZO_INFRA_RESERVE_GIB")
                    .ok()
                    .and_then(|v| v.parse::<f64>().ok())
                    .filter(|g| g.is_finite() && *g >= 0.0)
                    .map(|g| (g * GIB as f64) as usize)
            });

        let floor = if phys.total_bytes >= 16 * GIB {
            MIN_INFRA_RESERVE_BYTES
        } else {
            0
        };
        let infra_reserve_bytes = env_reserve
            .unwrap_or(default_reserve)
            .max(floor)
            .min(phys.total_bytes);

        let fraction = std::env::var("IGPU_MEMORY_FRACTION")
            .ok()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|f| f.is_finite() && *f > 0.0 && *f <= 1.0)
            .unwrap_or(0.85);

        let frac_budget = (phys.total_bytes as f64 * fraction) as usize;
        let host_budget_bytes =
            frac_budget.min(phys.total_bytes.saturating_sub(infra_reserve_bytes));

        let max_concurrent_large_models = std::env::var("HANZO_MAX_CONCURRENT_LARGE_MODELS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1);

        Self {
            infra_reserve_bytes,
            host_budget_bytes,
            max_concurrent_large_models,
        }
    }
}

/// Backing file identity for a `MAP_SHARED`-mmapped host weight file (e.g. a shared
/// `Zen7-35B-A3B-PLE-Q8_0.gguf` table) whose OS page-cache pages are deduplicated across
/// processes opening the same `(dev, ino)` inode.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct SharedWeightInode {
    pub dev: u64,
    pub ino: u64,
    pub bytes: usize,
}

/// Weight footprint split into private (per-process wired) bytes and `MAP_SHARED` file inodes
/// whose physical RAM pages are shared by the OS page cache across processes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WeightFootprint {
    pub private_bytes: usize,
    pub shared_inodes: Vec<SharedWeightInode>,
}

impl WeightFootprint {
    pub fn total_bytes(&self) -> usize {
        self.shared_inodes
            .iter()
            .map(|s| s.bytes)
            .fold(self.private_bytes, usize::saturating_add)
    }
}

/// On-disk record of one active physical-memory reservation held by a live process.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemoryLeaseRecord {
    pub lease_id: String,
    pub pid: u32,
    /// Linux `/proc/<pid>/stat` field 22 (process start ticks) to prevent PID-reuse collisions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub process_start_ticks: Option<u64>,
    pub model_id: String,
    pub weights_bytes: usize,
    pub kv_bytes: usize,
    pub overhead_bytes: usize,
    pub total_bytes: usize,
    pub updated_at_unix: u64,
    /// `MAP_SHARED` weight inodes opened by this lease (e.g. shared PLE GGUF tables).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_inodes: Vec<SharedWeightInode>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AdmissionLedgerFile {
    pub version: u32,
    pub host_total_bytes: usize,
    pub host_budget_bytes: usize,
    pub infra_reserve_bytes: usize,
    pub leases: Vec<MemoryLeaseRecord>,
}

/// Diagnostic snapshot returned to callers and `/v1/engine/status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdmissionSnapshot {
    pub ledger_path: String,
    pub physical_total_bytes: usize,
    pub physical_available_bytes: usize,
    pub swap_used_bytes: usize,
    pub infra_reserve_bytes: usize,
    pub host_budget_bytes: usize,
    pub reserved_total_bytes: usize,
    pub active_leases: Vec<MemoryLeaseRecord>,
}

/// Unified-memory headroom available for optional add-ons (such as auto-discovered DFlash 2)
/// computed under the exact same physical-RAM, `infra_reserve`, peer-lease, and ancestor-job
/// accounting enforced by [`AdmissionController::acquire`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnifiedMemoryHeadroom {
    pub physical_total_bytes: usize,
    pub physical_available_bytes: usize,
    pub infra_reserve_bytes: usize,
    pub host_budget_bytes: usize,
    pub peer_reserved_bytes: usize,
    pub peer_unmaterialized_bytes: usize,
    pub primary_estimated_bytes: usize,
    /// Bytes available above `infra_reserve`, peer leases, and the primary model estimate
    /// without breaching either `host_budget_bytes` or `infra_reserve_bytes`.
    pub available_headroom_bytes: usize,
}

struct PeerLeaseSummary<'a> {
    other_leases: Vec<&'a MemoryLeaseRecord>,
    reserved_bytes: usize,
    unmaterialized_bytes: usize,
    peer_dev_inos: std::collections::HashSet<(u64, u64)>,
    peer_inos_only: std::collections::HashSet<u64>,
    excluded_self_job_bytes: usize,
}

fn summarize_peer_leases<'a, FRss, FSharedInos, FAncestor>(
    leases: &'a [MemoryLeaseRecord],
    exclude_lease_id: Option<&str>,
    active_job_id: Option<&str>,
    rss_fn: &mut FRss,
    peer_shared_inos_fn: &mut FSharedInos,
    is_ancestor_hanzod_fn: &mut FAncestor,
) -> PeerLeaseSummary<'a>
where
    FRss: FnMut(u32) -> usize,
    FSharedInos: FnMut(u32) -> Vec<u64>,
    FAncestor: FnMut(u32) -> bool,
{
    let mut other_leases: Vec<&MemoryLeaseRecord> = Vec::with_capacity(leases.len());
    let mut excluded_self_job_bytes = 0usize;
    for l in leases {
        if exclude_lease_id.is_some_and(|id| l.lease_id == id) {
            continue;
        }
        if is_own_parent_job_lease(l, active_job_id, is_ancestor_hanzod_fn) {
            excluded_self_job_bytes = excluded_self_job_bytes.saturating_add(l.total_bytes);
            continue;
        }
        other_leases.push(l);
    }

    let mut peer_dev_inos: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::new();
    let mut peer_inos_only: std::collections::HashSet<u64> = std::collections::HashSet::new();
    let mut reserved_bytes = 0usize;
    let mut reserved_by_pid: HashMap<u32, usize> = HashMap::new();
    for peer in &other_leases {
        reserved_bytes = reserved_bytes.saturating_add(peer.total_bytes);
        let entry = reserved_by_pid.entry(peer.pid).or_insert(0);
        *entry = entry.saturating_add(peer.total_bytes);
        for s in &peer.shared_inodes {
            peer_dev_inos.insert((s.dev, s.ino));
            peer_inos_only.insert(s.ino);
        }
        for ino in peer_shared_inos_fn(peer.pid) {
            peer_inos_only.insert(ino);
        }
    }
    let unmaterialized_bytes = reserved_by_pid
        .into_iter()
        .map(|(p, total)| total.saturating_sub(rss_fn(p)))
        .fold(0usize, usize::saturating_add);

    PeerLeaseSummary {
        other_leases,
        reserved_bytes,
        unmaterialized_bytes,
        peer_dev_inos,
        peer_inos_only,
        excluded_self_job_bytes,
    }
}

fn dedup_shared_inodes_bytes(
    shared_inodes: &[SharedWeightInode],
    peer_dev_inos: &std::collections::HashSet<(u64, u64)>,
    peer_inos_only: &std::collections::HashSet<u64>,
) -> (usize, usize) {
    let mut deduped_shared_bytes = 0usize;
    let mut newly_charged_shared_bytes = 0usize;
    for s in shared_inodes {
        let already_resident =
            peer_dev_inos.contains(&(s.dev, s.ino)) || peer_inos_only.contains(&s.ino);
        if already_resident {
            deduped_shared_bytes = deduped_shared_bytes.saturating_add(s.bytes);
        } else {
            newly_charged_shared_bytes = newly_charged_shared_bytes.saturating_add(s.bytes);
        }
    }
    (deduped_shared_bytes, newly_charged_shared_bytes)
}

/// Returns `true` when `device` shares host physical RAM (unified memory).
/// Note: `is_integrated_gpu` distinguishes unified ROCm APUs (MI300A, Strix Halo gfx1151) from
/// discrete Instinct HBM cards (MI210/MI250X/MI300X/MI325X/MI350X/MI355X), and distinguishes
/// unified Vulkan iGPUs/APUs (Intel Core Ultra Xe2/Xe3, AMD Radeon 8060S) from discrete Vulkan
/// cards (Intel Arc B580 / Arc Pro B50 / B60).
pub fn is_unified_memory_device(device: &Device) -> bool {
    if crate::utils::normal::is_integrated_gpu(device) {
        return true;
    }
    // `is_integrated_gpu` distinguishes unified Vulkan/ROCm APUs from discrete HBM/VRAM GPUs.
    #[cfg(feature = "metal")]
    if device.is_metal() {
        return true;
    }
    false
}

/// Canonical ledger path shared between `hanzo-engine` and `hanzod` (zero extra daemons).
pub fn default_ledger_path() -> PathBuf {
    if let Ok(p) = std::env::var("HANZO_MEMORY_ADMISSION_PATH") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let system_dir = Path::new("/run/hanzo");
    if system_dir.is_dir() && is_dir_writable(system_dir) {
        return system_dir.join("memory-admission.json");
    }
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        let p = PathBuf::from(&xdg);
        if !xdg.trim().is_empty() && p.is_dir() && is_dir_writable(&p) {
            return p.join("hanzo-memory-admission.json");
        }
    }
    std::env::temp_dir().join("hanzo-memory-admission.json")
}

fn is_dir_writable(dir: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        if let Ok(c) = CString::new(dir.as_os_str().as_bytes()) {
            return unsafe { libc::access(c.as_ptr(), libc::W_OK | libc::X_OK) == 0 };
        }
    }
    dir.metadata()
        .map(|m| !m.permissions().readonly())
        .unwrap_or(false)
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn current_process_start_ticks(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        let rparen = stat.rfind(')')?;
        let rest = stat.get(rparen + 2..)?;
        // Field 22 in /proc/<pid>/stat is index 19 after ") " (which starts at field 3).
        rest.split_whitespace().nth(19)?.parse::<u64>().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

#[cfg(any(target_os = "linux", test))]
fn is_linux_proc_stat_alive(stat: &str, expected_start_ticks: Option<u64>) -> bool {
    let Some(rparen) = stat.rfind(')') else {
        return true;
    };
    let Some(rest) = stat.get(rparen + 2..) else {
        return true;
    };
    let mut fields = rest.split_whitespace();
    // Field 3 is process state; zombies (Z) and dead tasks (X/x) hold no memory.
    if matches!(fields.next(), Some("Z" | "X" | "x")) {
        return false;
    }
    if let Some(expected) = expected_start_ticks {
        // Field 22 is index 19 after ") ", i.e. index 18 after consuming field 3.
        if let Some(actual) = fields.nth(18).and_then(|v| v.parse::<u64>().ok()) {
            if actual != expected {
                return false;
            }
        }
    }
    true
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_proc_stat_comm_and_ppid(stat: &str) -> Option<(&str, u32)> {
    let lparen = stat.find('(')?;
    let rparen = stat.rfind(')')?;
    if rparen <= lparen {
        return None;
    }
    let comm = &stat[lparen + 1..rparen];
    let rest = stat.get(rparen + 2..)?;
    // After ") ": field 3 is process state (index 0), field 4 is ppid (index 1).
    let ppid = rest.split_whitespace().nth(1)?.parse::<u32>().ok()?;
    Some((comm, ppid))
}

#[cfg(any(target_os = "linux", test))]
fn is_hanzod_comm(comm: &str) -> bool {
    matches!(comm, "hanzod" | "luxd" | "zood")
}

fn resolve_job_id_from(hanzo_job_id: Option<&str>, job_id: Option<&str>) -> Option<String> {
    for raw in [hanzo_job_id, job_id].into_iter().flatten() {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    None
}

fn current_job_id() -> Option<String> {
    let hanzo_job_id = std::env::var("HANZO_JOB_ID").ok();
    let job_id = std::env::var("JOB_ID").ok();
    resolve_job_id_from(hanzo_job_id.as_deref(), job_id.as_deref())
}

/// Returns `true` iff `candidate_pid` is a strict ancestor of `current_pid` whose executable
/// comm is `hanzod` (`luxd`/`zood`). Fails closed (`false`) on any lookup error or non-Linux OS.
fn is_ancestor_hanzod_pid(current_pid: u32, candidate_pid: u32) -> bool {
    if candidate_pid == 0 || current_pid == 0 || candidate_pid == current_pid {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        let mut cursor = current_pid;
        for _ in 0..64 {
            let Ok(stat) = fs::read_to_string(format!("/proc/{cursor}/stat")) else {
                return false;
            };
            let Some((_, ppid)) = parse_linux_proc_stat_comm_and_ppid(&stat) else {
                return false;
            };
            if ppid == 0 || ppid == cursor {
                return false;
            }
            if ppid == candidate_pid {
                let Ok(cand_stat) = fs::read_to_string(format!("/proc/{candidate_pid}/stat"))
                else {
                    return false;
                };
                return parse_linux_proc_stat_comm_and_ppid(&cand_stat)
                    .is_some_and(|(comm, _)| is_hanzod_comm(comm));
            }
            if ppid == 1 {
                return false;
            }
            cursor = ppid;
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

/// Returns `true` iff `lease` is the job reservation held by this process's own ancestor `hanzod`
/// for the currently active `HANZO_JOB_ID` / `JOB_ID`. Only job leases (`weights_bytes == 0`,
/// `model_id == "job:<active_job_id>"`) owned by an ancestor `hanzod` match; every other peer
/// lease fails closed.
fn is_own_parent_job_lease<FAncestor>(
    lease: &MemoryLeaseRecord,
    active_job_id: Option<&str>,
    is_ancestor_hanzod_fn: &mut FAncestor,
) -> bool
where
    FAncestor: FnMut(u32) -> bool,
{
    let Some(job_id) = active_job_id.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if lease.weights_bytes != 0 {
        return false;
    }
    if lease.model_id.strip_prefix("job:") != Some(job_id) {
        return false;
    }
    is_ancestor_hanzod_fn(lease.pid)
}

fn is_pid_alive(pid: u32, expected_start_ticks: Option<u64>) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ESRCH) {
                return false;
            }
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) {
            if !is_linux_proc_stat_alive(&stat, expected_start_ticks) {
                return false;
            }
        } else if expected_start_ticks.is_some() {
            return false;
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = expected_start_ticks;
    true
}

/// Parses Linux `/proc/<pid>/fdinfo/*` DRM client memory counters (`drm-resident-gtt`,
/// `drm-resident-vram`, falling back to `drm-memory-gtt`/`drm-memory-vram`). Deduplicates by
/// `drm-client-id` so duplicated file descriptors are never double-counted.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_drm_fdinfo_entries(fdinfos: &[String]) -> usize {
    let mut per_client: HashMap<String, usize> = HashMap::new();
    for (idx, content) in fdinfos.iter().enumerate() {
        let mut client_id: Option<String> = None;
        let mut resident_gtt: Option<usize> = None;
        let mut resident_vram: Option<usize> = None;
        let mut memory_gtt: Option<usize> = None;
        let mut memory_vram: Option<usize> = None;
        for line in content.lines() {
            let Some((key, val)) = line.split_once(':') else {
                continue;
            };
            let key = key.trim();
            let val = val.trim();
            match key {
                "drm-client-id" => client_id = Some(val.to_string()),
                "drm-resident-gtt" => resident_gtt = parse_kib_or_bytes(val),
                "drm-resident-vram" => resident_vram = parse_kib_or_bytes(val),
                "drm-memory-gtt" => memory_gtt = parse_kib_or_bytes(val),
                "drm-memory-vram" => memory_vram = parse_kib_or_bytes(val),
                _ => {}
            }
        }
        let gtt = resident_gtt.or(memory_gtt).unwrap_or(0);
        let vram = resident_vram.or(memory_vram).unwrap_or(0);
        let total = gtt.saturating_add(vram);
        if total > 0 {
            let cid = client_id.unwrap_or_else(|| format!("anon-{idx}"));
            let entry = per_client.entry(cid).or_insert(0);
            if total > *entry {
                *entry = total;
            }
        }
    }
    per_client
        .values()
        .copied()
        .fold(0usize, usize::saturating_add)
}

#[cfg(any(target_os = "linux", test))]
fn parse_kib_or_bytes(val: &str) -> Option<usize> {
    let mut parts = val.split_whitespace();
    let num = parts.next()?.parse::<u64>().ok()?;
    let unit = parts.next().unwrap_or("");
    let bytes = match unit {
        "KiB" | "kB" | "KB" => num.saturating_mul(1024),
        "MiB" | "MB" => num.saturating_mul(1024 * 1024),
        "GiB" | "GB" => num.saturating_mul(1024 * 1024 * 1024),
        _ => num,
    };
    usize::try_from(bytes).ok()
}

/// Parses Linux `/proc/<pid>/maps` for `MAP_SHARED` (`r--s`) GGUF mappings, returning
/// `(inodes_set, total_mapped_bytes)`. Used both to detect shared PLE inodes opened by peer
/// processes (even those started by older binaries) and to avoid treating reclaimable shared
/// page-cache mappings as unmaterialized private wired RAM.
#[cfg(any(target_os = "linux", test))]
pub(crate) fn parse_shared_gguf_maps(maps: &str) -> (Vec<u64>, usize) {
    let mut inos = Vec::new();
    let mut total_bytes = 0usize;
    for line in maps.lines() {
        let mut parts = line.split_whitespace();
        let Some(range) = parts.next() else { continue };
        let Some(perms) = parts.next() else { continue };
        if !perms.ends_with('s') {
            continue;
        }
        let _offset = parts.next();
        let _dev = parts.next();
        let Some(ino_str) = parts.next() else {
            continue;
        };
        let Some(path) = parts.next() else { continue };
        if !path.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        if let Ok(ino) = ino_str.parse::<u64>() {
            if ino != 0 && !inos.contains(&ino) {
                inos.push(ino);
            }
        }
        if let Some((start_s, end_s)) = range.split_once('-') {
            if let (Ok(start), Ok(end)) = (
                usize::from_str_radix(start_s, 16),
                usize::from_str_radix(end_s, 16),
            ) {
                total_bytes = total_bytes.saturating_add(end.saturating_sub(start));
            }
        }
    }
    (inos, total_bytes)
}

fn live_pid_shared_inodes(pid: u32) -> Vec<u64> {
    #[cfg(target_os = "linux")]
    {
        fs::read_to_string(format!("/proc/{pid}/maps"))
            .map(|m| parse_shared_gguf_maps(&m).0)
            .unwrap_or_default()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        Vec::new()
    }
}

/// Best-effort live physical footprint of `pid` (Linux `/proc/<pid>/status` `VmRSS` plus
/// AMD/DRM `drm-resident-gtt`/`drm-resident-vram` from `/proc/<pid>/fdinfo/*` plus `MAP_SHARED`
/// `.gguf` mappings from `/proc/<pid>/maps`), used so already-wired GPU/unified memory (including
/// ROCm GTT allocations that do not appear in `VmRSS`) and shared page-cache mappings are not
/// double-counted as unmaterialized reservations.
fn live_pid_rss_bytes(pid: u32) -> usize {
    #[cfg(target_os = "linux")]
    {
        let mut rss = 0usize;
        if let Ok(status) = fs::read_to_string(format!("/proc/{pid}/status")) {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb) = rest
                        .split_whitespace()
                        .next()
                        .and_then(|v| v.parse::<u64>().ok())
                    {
                        rss = usize::try_from(kb.saturating_mul(1024)).unwrap_or(0);
                        break;
                    }
                }
            }
        }
        let mut fdinfos = Vec::new();
        if let Ok(entries) = fs::read_dir(format!("/proc/{pid}/fdinfo")) {
            for entry in entries.flatten() {
                if let Ok(text) = fs::read_to_string(entry.path()) {
                    if text.contains("drm-") {
                        fdinfos.push(text);
                    }
                }
            }
        }
        let drm_bytes = parse_drm_fdinfo_entries(&fdinfos);
        let shared_gguf_bytes = fs::read_to_string(format!("/proc/{pid}/maps"))
            .map(|m| parse_shared_gguf_maps(&m).1)
            .unwrap_or(0);
        rss.saturating_add(drm_bytes)
            .saturating_add(shared_gguf_bytes)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        0
    }
}

struct FlockGuard {
    _file: File,
}

impl FlockGuard {
    fn lock(ledger_path: &Path) -> anyhow::Result<Self> {
        if let Some(parent) = ledger_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut lock_os = ledger_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
            if rc != 0 {
                return Err(anyhow::anyhow!(
                    "failed to flock {}: {}",
                    lock_path.display(),
                    std::io::Error::last_os_error()
                ));
            }
        }
        Ok(Self { _file: file })
    }
}

/// Atomic cross-process unified-memory admission controller backed by `flock(2)`.
#[derive(Debug, Clone)]
pub struct AdmissionController {
    ledger_path: PathBuf,
}

impl AdmissionController {
    pub fn default_host() -> Self {
        Self {
            ledger_path: default_ledger_path(),
        }
    }

    pub fn with_path(ledger_path: PathBuf) -> Self {
        Self { ledger_path }
    }

    pub fn ledger_path(&self) -> &Path {
        &self.ledger_path
    }

    fn read_ledger_unlocked(&self) -> AdmissionLedgerFile {
        fs::read_to_string(&self.ledger_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_else(|| AdmissionLedgerFile {
                version: 1,
                ..Default::default()
            })
    }

    fn write_ledger_unlocked(&self, ledger: &AdmissionLedgerFile) -> anyhow::Result<()> {
        let mut tmp_os = self.ledger_path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{}", std::process::id()));
        let tmp_path = PathBuf::from(tmp_os);
        let payload = serde_json::to_vec_pretty(ledger)?;
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            f.write_all(&payload)?;
            f.sync_all()?;
        }
        fs::rename(&tmp_path, &self.ledger_path)?;
        Ok(())
    }

    fn reap_dead_leases<F>(leases: &mut Vec<MemoryLeaseRecord>, mut alive_fn: F)
    where
        F: FnMut(u32, Option<u64>) -> bool,
    {
        leases.retain(|l| alive_fn(l.pid, l.process_start_ticks));
    }

    /// Atomically reserves physical memory for a model load (or updates an existing lease for KV
    /// cache sizing) using live OS physical RAM and live PID liveness.
    pub fn acquire(
        &self,
        lease_id: String,
        model_id: String,
        weights_bytes: usize,
        kv_bytes: usize,
        overhead_bytes: usize,
    ) -> anyhow::Result<MemoryLeaseRecord> {
        self.acquire_with_shared_inodes(
            lease_id,
            model_id,
            weights_bytes,
            Vec::new(),
            kv_bytes,
            overhead_bytes,
        )
    }

    /// Atomically reserves physical memory while deduplicating `MAP_SHARED` weight inodes (such
    /// as shared `Zen7-35B-A3B-PLE-Q8_0.gguf` tables) that are already resident in peer leases.
    pub fn acquire_with_shared_inodes(
        &self,
        lease_id: String,
        model_id: String,
        private_weights_bytes: usize,
        shared_inodes: Vec<SharedWeightInode>,
        kv_bytes: usize,
        overhead_bytes: usize,
    ) -> anyhow::Result<MemoryLeaseRecord> {
        let phys = PhysicalMemory::read_host()?;
        let policy = AdmissionPolicy::for_host(phys);
        let pid = std::process::id();
        let job_id = current_job_id();
        self.acquire_with_full_probes(
            lease_id,
            pid,
            current_process_start_ticks(pid),
            model_id,
            private_weights_bytes,
            shared_inodes,
            kv_bytes,
            overhead_bytes,
            phys,
            policy,
            is_pid_alive,
            live_pid_rss_bytes,
            live_pid_shared_inodes,
            job_id.as_deref(),
            |cand_pid| is_ancestor_hanzod_pid(pid, cand_pid),
        )
    }

    /// Testable atomic reservation core with injectable memory/PID/RSS probes.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_with_probes<FAlive, FRss>(
        &self,
        lease_id: String,
        pid: u32,
        start_ticks: Option<u64>,
        model_id: String,
        weights_bytes: usize,
        kv_bytes: usize,
        overhead_bytes: usize,
        phys: PhysicalMemory,
        policy: AdmissionPolicy,
        alive_fn: FAlive,
        rss_fn: FRss,
    ) -> anyhow::Result<MemoryLeaseRecord>
    where
        FAlive: FnMut(u32, Option<u64>) -> bool,
        FRss: FnMut(u32) -> usize,
    {
        self.acquire_with_probes_and_shared(
            lease_id,
            pid,
            start_ticks,
            model_id,
            weights_bytes,
            Vec::new(),
            kv_bytes,
            overhead_bytes,
            phys,
            policy,
            alive_fn,
            rss_fn,
            |_| Vec::new(),
        )
    }

    /// Testable atomic reservation core with shared-inode (`MAP_SHARED`) page-cache deduplication.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_with_probes_and_shared<FAlive, FRss, FSharedInos>(
        &self,
        lease_id: String,
        pid: u32,
        start_ticks: Option<u64>,
        model_id: String,
        private_weights_bytes: usize,
        shared_inodes: Vec<SharedWeightInode>,
        kv_bytes: usize,
        overhead_bytes: usize,
        phys: PhysicalMemory,
        policy: AdmissionPolicy,
        alive_fn: FAlive,
        rss_fn: FRss,
        peer_shared_inos_fn: FSharedInos,
    ) -> anyhow::Result<MemoryLeaseRecord>
    where
        FAlive: FnMut(u32, Option<u64>) -> bool,
        FRss: FnMut(u32) -> usize,
        FSharedInos: FnMut(u32) -> Vec<u64>,
    {
        self.acquire_with_full_probes(
            lease_id,
            pid,
            start_ticks,
            model_id,
            private_weights_bytes,
            shared_inodes,
            kv_bytes,
            overhead_bytes,
            phys,
            policy,
            alive_fn,
            rss_fn,
            peer_shared_inos_fn,
            None,
            |_| false,
        )
    }

    /// Full testable atomic reservation core with injectable ancestor-job probe so a child
    /// `hanzo-engine` spawned inside a `hanzod` job does not double-count its own parent
    /// `job:<JOB_ID>` reservation while keeping every peer lease fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub fn acquire_with_full_probes<FAlive, FRss, FSharedInos, FAncestor>(
        &self,
        lease_id: String,
        pid: u32,
        start_ticks: Option<u64>,
        model_id: String,
        private_weights_bytes: usize,
        shared_inodes: Vec<SharedWeightInode>,
        kv_bytes: usize,
        overhead_bytes: usize,
        phys: PhysicalMemory,
        policy: AdmissionPolicy,
        alive_fn: FAlive,
        mut rss_fn: FRss,
        mut peer_shared_inos_fn: FSharedInos,
        active_job_id: Option<&str>,
        mut is_ancestor_hanzod_fn: FAncestor,
    ) -> anyhow::Result<MemoryLeaseRecord>
    where
        FAlive: FnMut(u32, Option<u64>) -> bool,
        FRss: FnMut(u32) -> usize,
        FSharedInos: FnMut(u32) -> Vec<u64>,
        FAncestor: FnMut(u32) -> bool,
    {
        let _guard = FlockGuard::lock(&self.ledger_path)?;
        let mut ledger = self.read_ledger_unlocked();
        Self::reap_dead_leases(&mut ledger.leases, alive_fn);

        let prior_self = ledger
            .leases
            .iter()
            .find(|l| l.lease_id == lease_id)
            .cloned();

        let peer_summary = summarize_peer_leases(
            &ledger.leases,
            Some(&lease_id),
            active_job_id,
            &mut rss_fn,
            &mut peer_shared_inos_fn,
            &mut is_ancestor_hanzod_fn,
        );
        if peer_summary.excluded_self_job_bytes > 0 {
            info!(
                "Unified-memory admission excluded {:.2} GiB own parent job lease (job={}) from peer accounting for model '{}'",
                to_gib(peer_summary.excluded_self_job_bytes),
                active_job_id.unwrap_or_default(),
                model_id,
            );
        }

        // Only charge physical RAM for `MAP_SHARED` inodes that are NOT already resident in a
        // live peer lease. When e.g. `zen7-mini` opens the exact same `Zen7-35B-A3B-PLE-Q8_0.gguf`
        // inode as `zen7`, Linux page cache stores only one physical copy (0 duplicate PLE RAM).
        let (deduped_shared_bytes, newly_charged_shared_bytes) = dedup_shared_inodes_bytes(
            &shared_inodes,
            &peer_summary.peer_dev_inos,
            &peer_summary.peer_inos_only,
        );

        let weights_bytes = private_weights_bytes.saturating_add(newly_charged_shared_bytes);
        if deduped_shared_bytes > 0 {
            info!(
                "Unified-memory admission deduplicated {:.2} GiB of MAP_SHARED weight inode(s) already resident in peer lease(s) for model '{}'",
                to_gib(deduped_shared_bytes),
                model_id,
            );
        }

        let requested_total = weights_bytes
            .saturating_add(kv_bytes)
            .saturating_add(overhead_bytes);
        let other_leases = &peer_summary.other_leases;

        // Invariant 0: By default, at most `max_concurrent_large_models` (1) distinct peer
        // processes may hold large (>= 8 GiB) inference footprints concurrently on a
        // unified-memory node. Additional models loaded inside the SAME process (e.g.
        // `hanzo-engine from-config` multi-model serving sharing base weights / PLE) are governed
        // by Invariants 1 & 2 (aggregate incremental physical budget and live MemAvailable).
        if weights_bytes >= LARGE_MODEL_THRESHOLD_BYTES {
            let mut peer_large_weights: HashMap<u32, usize> = HashMap::new();
            for l in other_leases {
                if l.pid != pid {
                    let entry = peer_large_weights.entry(l.pid).or_insert(0);
                    *entry = entry.saturating_add(l.weights_bytes);
                }
            }
            let active_peer_pids: std::collections::HashSet<u32> = peer_large_weights
                .into_iter()
                .filter(|&(_, w)| w >= LARGE_MODEL_THRESHOLD_BYTES)
                .map(|(p, _)| p)
                .collect();
            if active_peer_pids.len() >= policy.max_concurrent_large_models {
                let active_large: Vec<&MemoryLeaseRecord> = other_leases
                    .iter()
                    .copied()
                    .filter(|l| active_peer_pids.contains(&l.pid))
                    .collect();
                let holders = format_holders(&active_large);
                anyhow::bail!(
                    "ERR_UNIFIED_MEMORY_ADMISSION_DENIED: model '{}' ({:.2} GiB weights) rejected — \
                     {} large inference instance(s) already active{} (max_concurrent_large_models={}). \
                     Stop/unload the existing model before loading another.",
                    model_id,
                    to_gib(weights_bytes),
                    active_peer_pids.len(),
                    holders,
                    policy.max_concurrent_large_models,
                );
            }
        }

        let other_reserved = peer_summary.reserved_bytes;

        // Invariant 1: Aggregate active leases MUST fit inside the host unified-memory budget
        // (prevents concurrent TOCTOU races before either process touches GPU memory).
        let projected_total = other_reserved.saturating_add(requested_total);
        if projected_total > policy.host_budget_bytes {
            let shortfall = projected_total - policy.host_budget_bytes;
            let holders = format_holders(other_leases);
            anyhow::bail!(
                "ERR_UNIFIED_MEMORY_ADMISSION_DENIED: model '{}' requires {:.2} GiB (weights {:.2} + kv {:.2} + overhead {:.2}), \
                 which with active reservations ({:.2} GiB{}) reaches {:.2} GiB and exceeds host physical inference budget {:.2} GiB \
                 by {:.2} GiB (physical total {:.2} GiB, infra reserve {:.2} GiB; swap {:.2} GiB excluded). \
                 Stop/unload existing model instances before loading another.",
                model_id,
                to_gib(requested_total),
                to_gib(weights_bytes),
                to_gib(kv_bytes),
                to_gib(overhead_bytes),
                to_gib(other_reserved),
                holders,
                to_gib(projected_total),
                to_gib(policy.host_budget_bytes),
                to_gib(shortfall),
                to_gib(phys.total_bytes),
                to_gib(policy.infra_reserve_bytes),
                to_gib(phys.swap_used_bytes),
            );
        }

        // Invariant 2: Live physical RAM headroom MUST cover incremental unmaterialized bytes plus
        // the strict infrastructure reserve floor (swap is NEVER treated as capacity).
        // On Linux AMD APUs (e.g. Strix Halo gfx1151), also cap live headroom by DRM GTT+VRAM free
        // space when kernel TTM GTT limits are tighter than physical RAM so KV admission never
        // triggers AMDGPU page faults under multi-user (c=10) load.
        let other_unmaterialized = peer_summary.unmaterialized_bytes;

        let incremental_need = match &prior_self {
            Some(prev) => requested_total.saturating_sub(prev.total_bytes),
            None => requested_total,
        };
        let effective_avail = phys.available_bytes.saturating_sub(other_unmaterialized);
        let required_avail = incremental_need.saturating_add(policy.infra_reserve_bytes);
        if effective_avail < required_avail {
            let shortfall = required_avail - effective_avail;
            let holders = format_holders(other_leases);
            anyhow::bail!(
                "ERR_UNIFIED_MEMORY_ADMISSION_DENIED: model '{}' needs {:.2} GiB additional physical RAM plus {:.2} GiB infra reserve \
                 ({:.2} GiB total), but only {:.2} GiB effective physical RAM is available \
                 (MemAvailable {:.2} GiB minus {:.2} GiB unmaterialized peer leases{}; short by {:.2} GiB; \
                 swap {:.2} GiB is NEVER counted as model capacity).",
                model_id,
                to_gib(incremental_need),
                to_gib(policy.infra_reserve_bytes),
                to_gib(required_avail),
                to_gib(effective_avail),
                to_gib(phys.available_bytes),
                to_gib(other_unmaterialized),
                holders,
                to_gib(shortfall),
                to_gib(phys.swap_used_bytes),
            );
        }

        let preserved_shared = if shared_inodes.is_empty() {
            prior_self
                .as_ref()
                .map(|p| p.shared_inodes.clone())
                .unwrap_or_default()
        } else {
            shared_inodes
        };

        let record = MemoryLeaseRecord {
            lease_id: lease_id.clone(),
            pid,
            process_start_ticks: start_ticks,
            model_id,
            weights_bytes,
            kv_bytes,
            overhead_bytes,
            total_bytes: requested_total,
            updated_at_unix: now_unix(),
            shared_inodes: preserved_shared,
        };

        ledger.version = 1;
        ledger.host_total_bytes = phys.total_bytes;
        ledger.host_budget_bytes = policy.host_budget_bytes;
        ledger.infra_reserve_bytes = policy.infra_reserve_bytes;
        ledger.leases.retain(|l| l.lease_id != lease_id);
        ledger.leases.push(record.clone());
        self.write_ledger_unlocked(&ledger)?;

        Ok(record)
    }

    /// Atomically releases `lease_id` from the ledger.
    pub fn release(&self, lease_id: &str) -> anyhow::Result<()> {
        let _guard = FlockGuard::lock(&self.ledger_path)?;
        let mut ledger = self.read_ledger_unlocked();
        Self::reap_dead_leases(&mut ledger.leases, is_pid_alive);
        let before = ledger.leases.len();
        ledger.leases.retain(|l| l.lease_id != lease_id);
        if ledger.leases.len() != before {
            self.write_ledger_unlocked(&ledger)?;
        }
        Ok(())
    }

    /// Computes read-only unified-memory headroom remaining after accounting for `infra_reserve`,
    /// live peer leases (excluding own ancestor `hanzod` `JOB_ID` lease), and `primary_footprint`
    /// + `primary_overhead_bytes`.
    pub fn unified_memory_headroom(
        &self,
        primary_footprint: &WeightFootprint,
        primary_overhead_bytes: usize,
    ) -> anyhow::Result<UnifiedMemoryHeadroom> {
        let phys = PhysicalMemory::read_host()?;
        let policy = AdmissionPolicy::for_host(phys);
        let pid = std::process::id();
        let job_id = current_job_id();
        self.unified_memory_headroom_with_probes(
            primary_footprint,
            primary_overhead_bytes,
            phys,
            policy,
            is_pid_alive,
            live_pid_rss_bytes,
            live_pid_shared_inodes,
            job_id.as_deref(),
            |cand_pid| is_ancestor_hanzod_pid(pid, cand_pid),
        )
    }

    /// Testable read-only unified-memory headroom probe using the exact same budget, peer-lease,
    /// `MAP_SHARED` inode dedup, and own-ancestor-job exclusion rules as
    /// [`Self::acquire_with_full_probes`].
    #[allow(clippy::too_many_arguments)]
    pub fn unified_memory_headroom_with_probes<FAlive, FRss, FSharedInos, FAncestor>(
        &self,
        primary_footprint: &WeightFootprint,
        primary_overhead_bytes: usize,
        phys: PhysicalMemory,
        policy: AdmissionPolicy,
        alive_fn: FAlive,
        mut rss_fn: FRss,
        mut peer_shared_inos_fn: FSharedInos,
        active_job_id: Option<&str>,
        mut is_ancestor_hanzod_fn: FAncestor,
    ) -> anyhow::Result<UnifiedMemoryHeadroom>
    where
        FAlive: FnMut(u32, Option<u64>) -> bool,
        FRss: FnMut(u32) -> usize,
        FSharedInos: FnMut(u32) -> Vec<u64>,
        FAncestor: FnMut(u32) -> bool,
    {
        let _guard = FlockGuard::lock(&self.ledger_path)?;
        let mut ledger = self.read_ledger_unlocked();
        Self::reap_dead_leases(&mut ledger.leases, alive_fn);

        let peer_summary = summarize_peer_leases(
            &ledger.leases,
            None,
            active_job_id,
            &mut rss_fn,
            &mut peer_shared_inos_fn,
            &mut is_ancestor_hanzod_fn,
        );
        let (_, newly_charged_shared_bytes) = dedup_shared_inodes_bytes(
            &primary_footprint.shared_inodes,
            &peer_summary.peer_dev_inos,
            &peer_summary.peer_inos_only,
        );
        let primary_weights_bytes = primary_footprint
            .private_bytes
            .saturating_add(newly_charged_shared_bytes);
        let primary_estimated_bytes = primary_weights_bytes.saturating_add(primary_overhead_bytes);

        let budget_headroom = policy
            .host_budget_bytes
            .saturating_sub(peer_summary.reserved_bytes);
        let effective_avail = phys
            .available_bytes
            .saturating_sub(peer_summary.unmaterialized_bytes);
        let phys_headroom = effective_avail.saturating_sub(policy.infra_reserve_bytes);
        let available_headroom_bytes = budget_headroom
            .min(phys_headroom)
            .saturating_sub(primary_estimated_bytes);

        Ok(UnifiedMemoryHeadroom {
            physical_total_bytes: phys.total_bytes,
            physical_available_bytes: phys.available_bytes,
            infra_reserve_bytes: policy.infra_reserve_bytes,
            host_budget_bytes: policy.host_budget_bytes,
            peer_reserved_bytes: peer_summary.reserved_bytes,
            peer_unmaterialized_bytes: peer_summary.unmaterialized_bytes,
            primary_estimated_bytes,
            available_headroom_bytes,
        })
    }

    /// Returns a live snapshot of physical memory, policy, and active reservations.
    pub fn snapshot(&self) -> anyhow::Result<AdmissionSnapshot> {
        let phys = PhysicalMemory::read_host()?;
        let policy = AdmissionPolicy::for_host(phys);
        let _guard = FlockGuard::lock(&self.ledger_path)?;
        let mut ledger = self.read_ledger_unlocked();
        Self::reap_dead_leases(&mut ledger.leases, is_pid_alive);
        let reserved_total_bytes = ledger
            .leases
            .iter()
            .map(|l| l.total_bytes)
            .fold(0usize, usize::saturating_add);
        Ok(AdmissionSnapshot {
            ledger_path: self.ledger_path.display().to_string(),
            physical_total_bytes: phys.total_bytes,
            physical_available_bytes: phys.available_bytes,
            swap_used_bytes: phys.swap_used_bytes,
            infra_reserve_bytes: policy.infra_reserve_bytes,
            host_budget_bytes: policy.host_budget_bytes,
            reserved_total_bytes,
            active_leases: ledger.leases,
        })
    }
}

fn to_gib(bytes: usize) -> f64 {
    bytes as f64 / GIB as f64
}

fn format_holders(leases: &[&MemoryLeaseRecord]) -> String {
    if leases.is_empty() {
        return String::new();
    }
    let items: Vec<String> = leases
        .iter()
        .map(|l| {
            format!(
                "pid={} {}={:.2}GiB",
                l.pid,
                l.model_id,
                to_gib(l.total_bytes)
            )
        })
        .collect();
    format!(" [{}]", items.join(", "))
}

/// RAII lease handle held for the lifetime of a loaded model; releases atomically on drop.
pub struct AdmissionGuard {
    controller: AdmissionController,
    lease_id: String,
    released: Mutex<bool>,
}

impl AdmissionGuard {
    pub fn lease_id(&self) -> &str {
        &self.lease_id
    }

    pub fn release_now(&self) {
        let mut rel = self.released.lock().unwrap_or_else(|e| e.into_inner());
        if !*rel {
            *rel = true;
            if let Err(e) = self.controller.release(&self.lease_id) {
                warn!(
                    "unified-memory admission release failed for {}: {e}",
                    self.lease_id
                );
            }
        }
    }
}

impl Drop for AdmissionGuard {
    fn drop(&mut self) {
        self.release_now();
    }
}

/// Process-local registry tracking active model leases so KV cache sizing (`calculate_cache_config`)
/// can atomically validate and expand the active reservation for the model currently being loaded.
struct ActiveProcessLeases {
    controller: AdmissionController,
    leases: HashMap<String, (MemoryLeaseRecord, Arc<AdmissionGuard>)>,
    current_loading: Option<String>,
}

fn process_leases() -> &'static Mutex<ActiveProcessLeases> {
    static STATE: OnceLock<Mutex<ActiveProcessLeases>> = OnceLock::new();
    STATE.get_or_init(|| {
        Mutex::new(ActiveProcessLeases {
            controller: AdmissionController::default_host(),
            leases: HashMap::new(),
            current_loading: None,
        })
    })
}

/// Sums the on-disk size in bytes of model weight files.
pub fn sum_weight_file_bytes(paths: &[PathBuf]) -> usize {
    paths
        .iter()
        .filter_map(|p| fs::metadata(p).ok().map(|m| m.len() as usize))
        .fold(0usize, usize::saturating_add)
}

/// Returns `true` for host-resident `MAP_SHARED`-mmapped PLE shards (`*-ple-*.gguf`,
/// `*_ple_*.gguf`, `ple-*.safetensors`, `ple_*.safetensors`, `*_ple.safetensors`) OR any
/// `.safetensors` shard whose header declares `ngram_embedding` (such as NVFP4's
/// `model-00001-of-00011.safetensors` 20.48 GiB FP8 PLE table) whose pages are
/// demand-paged from SSD and deduplicated by `(dev, ino)` across co-resident models/processes.
pub(crate) fn is_shared_ple_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".gguf") {
        lower.contains("-ple-") || lower.contains("_ple_") || lower.starts_with("ple-")
    } else if lower.ends_with(".safetensors") {
        lower.starts_with("ple-")
            || lower.starts_with("ple_")
            || lower.contains("-ple-")
            || lower.contains("_ple_")
            || lower.ends_with("_ple.safetensors")
            || lower.ends_with("-ple.safetensors")
            || safetensors_header_is_ple(path)
    } else {
        false
    }
}

/// Inspects a `.safetensors` file's JSON header (8-byte LE length prefix) for
/// `"ngram_embedding"` (the FP8 PLE table in `model-00001-of-00011.safetensors`).
fn safetensors_header_is_ple(path: &Path) -> bool {
    use std::io::Read;
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut len_buf = [0u8; 8];
    if f.read_exact(&mut len_buf).is_err() {
        return false;
    }
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > 16 * 1024 * 1024 {
        return false;
    }
    let to_read = (header_len as usize).min(512 * 1024);
    let mut buf = vec![0u8; to_read];
    if f.read_exact(&mut buf).is_err() {
        return false;
    }
    std::str::from_utf8(&buf)
        .map(|s| s.contains("ngram_embedding"))
        .unwrap_or(false)
}

/// Conservative post-ISQ weight footprint multiplier for unquantized BF16/F16 `.safetensors`
/// shards quantized on load (`--isq q8_0`, `q4k`, etc.). Keeps a 15% unquantized floor for
/// embeddings, `lm_head`, norms, and routers while dividing the remaining 85% by
/// `IsqType::pack_factor(DType::BF16)`.
pub fn isq_weight_ratio(isq: hanzo_quant::IsqType) -> f64 {
    let pack = isq.pack_factor(hanzo_ml::DType::BF16).max(1) as f64;
    (0.15 + 0.85 / pack).min(1.0)
}

/// Splits model weight files into private wired bytes vs. inode-deduplicated shared weight files:
/// - Host-mmapped PLE files (`*-ple-*.gguf`, `ple-*.safetensors`, etc.) are demand-paged from SSD
///   and capped at [`PLE_MMAP_RESIDENT_ESTIMATE_BYTES`] on first open (0 on duplicate inodes).
/// - Regular `.safetensors` / `.gguf` shards record their `(dev, ino, bytes)` in `shared_inodes`
///   so hardlinked or identical checkpoint shards shared via `ResidentRegistry` / `hanzo_ml::resident`
///   are charged once on first load and 0 on subsequent co-resident models.
pub fn classify_weight_files(paths: &[PathBuf]) -> WeightFootprint {
    classify_weight_files_with_isq(paths, None)
}

/// Variant of [`classify_weight_files`] that applies [`isq_weight_ratio`] to non-PLE,
/// non-GGUF weight shards when in-situ quantization (`--isq`) quantizes weights on load.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn classify_weight_files_with_isq(
    paths: &[PathBuf],
    in_situ_quant: Option<hanzo_quant::IsqType>,
) -> WeightFootprint {
    let isq_ratio = in_situ_quant.map(isq_weight_ratio);
    let mut footprint = WeightFootprint::default();
    let mut seen_shared: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::new();
    for p in paths {
        let Ok(meta) = fs::metadata(p) else {
            continue;
        };
        let raw_bytes = meta.len() as usize;
        let is_ple = is_shared_ple_file(p);
        let is_gguf = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
        let charge_bytes = if is_ple {
            raw_bytes.min(PLE_MMAP_RESIDENT_ESTIMATE_BYTES)
        } else if let (false, Some(ratio)) = (is_gguf, isq_ratio) {
            ((raw_bytes as f64) * ratio).ceil() as usize
        } else {
            raw_bytes
        };
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let key = (meta.dev(), meta.ino());
            if seen_shared.insert(key) {
                footprint.shared_inodes.push(SharedWeightInode {
                    dev: key.0,
                    ino: key.1,
                    bytes: charge_bytes,
                });
            }
            continue;
        }
        #[cfg(not(unix))]
        {
            footprint.private_bytes = footprint.private_bytes.saturating_add(charge_bytes);
        }
    }
    footprint
}

fn next_lease_seq() -> u64 {
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Collects local weight files (`.safetensors`, `.gguf`, `.uqff`) from a single model file or
/// checkpoint directory. Returns an empty `Vec` for non-local Hugging Face repo IDs.
pub fn collect_local_weight_paths(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    if !path.is_dir() {
        return Vec::new();
    }
    let mut files = Vec::new();
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            let is_weight = p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                e.eq_ignore_ascii_case("safetensors")
                    || e.eq_ignore_ascii_case("gguf")
                    || e.eq_ignore_ascii_case("uqff")
            });
            if is_weight {
                files.push(p);
            }
        }
    }
    files.sort();
    files
}

/// Probes available unified-memory headroom remaining after accounting for `infra_reserve`,
/// live peer leases (excluding own ancestor `hanzod` `JOB_ID` lease), and the primary model's
/// ISQ-scaled weight + runtime overhead estimate.
///
/// Returns `Ok(None)` on non-unified-memory devices (discrete VRAM GPUs, CPU).
pub fn probe_unified_memory_headroom(
    device: &Device,
    primary_weight_paths: &[PathBuf],
    in_situ_quant: Option<hanzo_quant::IsqType>,
) -> anyhow::Result<Option<UnifiedMemoryHeadroom>> {
    if !is_unified_memory_device(device) {
        return Ok(None);
    }
    let footprint = classify_weight_files_with_isq(primary_weight_paths, in_situ_quant);
    let controller = AdmissionController::default_host();
    Ok(Some(controller.unified_memory_headroom(
        &footprint,
        DEFAULT_RUNTIME_OVERHEAD_BYTES,
    )?))
}

/// Acquires an atomic unified-memory admission lease BEFORE GPU weight allocation starts.
///
/// No-op (`Ok(None)`) on discrete-VRAM GPUs (where dedicated VRAM is isolated from system RAM).
/// On unified-memory devices, enforces physical RAM + cross-process ledger ceilings unconditionally.
pub fn admit_model_load(
    device: &Device,
    model_id: &str,
    weights_bytes: usize,
    initial_kv_bytes: usize,
) -> anyhow::Result<Option<Arc<AdmissionGuard>>> {
    admit_model_load_with_shared(
        device,
        model_id,
        weights_bytes,
        Vec::new(),
        initial_kv_bytes,
    )
}

/// Variant of [`admit_model_load`] that deduplicates `MAP_SHARED` weight inodes already resident
/// in live peer leases on the same host.
pub fn admit_model_load_with_shared(
    device: &Device,
    model_id: &str,
    private_weights_bytes: usize,
    shared_inodes: Vec<SharedWeightInode>,
    initial_kv_bytes: usize,
) -> anyhow::Result<Option<Arc<AdmissionGuard>>> {
    if !is_unified_memory_device(device) {
        return Ok(None);
    }
    let controller = AdmissionController::default_host();
    let lease_id = format!(
        "pid-{}-{}-{}",
        std::process::id(),
        now_unix(),
        next_lease_seq()
    );
    let rec = controller.acquire_with_shared_inodes(
        lease_id.clone(),
        model_id.to_string(),
        private_weights_bytes,
        shared_inodes,
        initial_kv_bytes,
        DEFAULT_RUNTIME_OVERHEAD_BYTES,
    )?;
    info!(
        "Unified-memory admission granted: model='{}' weights={:.2} GiB kv={:.2} GiB overhead={:.2} GiB total={:.2} GiB (lease={}, ledger={})",
        rec.model_id,
        to_gib(rec.weights_bytes),
        to_gib(rec.kv_bytes),
        to_gib(rec.overhead_bytes),
        to_gib(rec.total_bytes),
        rec.lease_id,
        controller.ledger_path().display(),
    );
    let guard = Arc::new(AdmissionGuard {
        controller,
        lease_id: lease_id.clone(),
        released: Mutex::new(false),
    });
    let mut state = process_leases().lock().unwrap_or_else(|e| e.into_inner());
    state.current_loading = Some(lease_id.clone());
    state.leases.insert(lease_id, (rec, guard.clone()));
    Ok(Some(guard))
}

/// Admits a lightweight per-expert SwitchLinear adapter (e.g. `1.9 GiB` coder or `241 MiB` cyber)
/// sharing an already-loaded base model's weights, PLE, and KV cache (0 extra KV or runtime
/// overhead).
pub fn admit_adapter_bytes(
    device: &Device,
    sku: &str,
    adapter_bytes: usize,
) -> anyhow::Result<Option<Arc<AdmissionGuard>>> {
    if !is_unified_memory_device(device) || adapter_bytes == 0 {
        return Ok(None);
    }
    let controller = AdmissionController::default_host();
    let lease_id = format!(
        "pid-{}-adapter-{}-{}",
        std::process::id(),
        now_unix(),
        next_lease_seq()
    );
    let rec = controller.acquire(lease_id.clone(), sku.to_string(), adapter_bytes, 0, 0)?;
    info!(
        "Unified-memory adapter admission granted: sku='{}' adapter={:.2} GiB (lease={}, ledger={})",
        rec.model_id,
        to_gib(rec.weights_bytes),
        rec.lease_id,
        controller.ledger_path().display(),
    );
    let guard = Arc::new(AdmissionGuard {
        controller,
        lease_id: lease_id.clone(),
        released: Mutex::new(false),
    });
    let mut state = process_leases().lock().unwrap_or_else(|e| e.into_inner());
    state.leases.insert(lease_id, (rec, guard.clone()));
    Ok(Some(guard))
}

/// Marks the currently-loading model lease as retained (load succeeded) or releases it on error.
pub fn finish_model_load(guard: Option<Arc<AdmissionGuard>>, succeeded: bool) {
    let Some(g) = guard else { return };
    let mut state = process_leases().lock().unwrap_or_else(|e| e.into_inner());
    if state.current_loading.as_deref() == Some(g.lease_id()) {
        state.current_loading = None;
    }
    if !succeeded {
        state.leases.remove(g.lease_id());
        drop(state);
        g.release_now();
    }
}

/// RAII scope guard for model loading: automatically releases the unified-memory reservation if
/// loading aborts early via `?`, or retains it for the model's lifetime when `commit()` is called.
pub struct ScopedLoadLease {
    guard: Option<Arc<AdmissionGuard>>,
    committed: bool,
}

impl ScopedLoadLease {
    pub fn acquire(
        device: &Device,
        model_id: &str,
        weights_bytes: usize,
        initial_kv_bytes: usize,
    ) -> anyhow::Result<Self> {
        let guard = admit_model_load(device, model_id, weights_bytes, initial_kv_bytes)?;
        Ok(Self {
            guard,
            committed: false,
        })
    }

    /// Acquires a unified-memory lease for a set of weight files, deduplicating `MAP_SHARED`
    /// host-resident PLE GGUF inodes already opened by live peer leases on the same host.
    pub fn acquire_for_files(
        device: &Device,
        model_id: &str,
        paths: &[PathBuf],
        initial_kv_bytes: usize,
    ) -> anyhow::Result<Self> {
        Self::acquire_for_files_with_isq(device, model_id, paths, None, initial_kv_bytes)
    }

    /// Acquires a unified-memory lease for a set of weight files, applying conservative ISQ
    /// compression scaling when `in_situ_quant` quantizes unquantized `.safetensors` on load.
    pub fn acquire_for_files_with_isq(
        device: &Device,
        model_id: &str,
        paths: &[PathBuf],
        in_situ_quant: Option<hanzo_quant::IsqType>,
        initial_kv_bytes: usize,
    ) -> anyhow::Result<Self> {
        let footprint = classify_weight_files_with_isq(paths, in_situ_quant);
        let guard = admit_model_load_with_shared(
            device,
            model_id,
            footprint.private_bytes,
            footprint.shared_inodes,
            initial_kv_bytes,
        )?;
        Ok(Self {
            guard,
            committed: false,
        })
    }

    pub fn commit(mut self) {
        self.committed = true;
        finish_model_load(self.guard.take(), true);
    }
}

impl Drop for ScopedLoadLease {
    fn drop(&mut self) {
        if !self.committed {
            finish_model_load(self.guard.take(), false);
        }
    }
}

/// Atomically validates and records KV cache bytes against the active unified-memory lease BEFORE
/// PagedAttention allocates KV tensors.
pub fn admit_kv_allocation(device: &Device, kv_bytes: usize) -> anyhow::Result<()> {
    if !is_unified_memory_device(device) || kv_bytes == 0 {
        return Ok(());
    }
    let mut state = process_leases().lock().unwrap_or_else(|e| e.into_inner());
    let controller = state.controller.clone();
    if let Some(active_id) = state.current_loading.clone() {
        if let Some((rec, _)) = state.leases.get(&active_id).cloned() {
            let updated = controller.acquire(
                rec.lease_id.clone(),
                rec.model_id.clone(),
                rec.weights_bytes,
                kv_bytes,
                rec.overhead_bytes,
            )?;
            if let Some(entry) = state.leases.get_mut(&active_id) {
                entry.0 = updated;
            }
            return Ok(());
        }
    }
    // Standalone KV allocation without a prior model-load lease still checks physical budget.
    let kv_lease_id = format!("pid-{}-kv-{}", std::process::id(), now_unix());
    let rec = controller.acquire(kv_lease_id.clone(), "kv-cache".to_string(), 0, kv_bytes, 0)?;
    let guard = Arc::new(AdmissionGuard {
        controller,
        lease_id: kv_lease_id.clone(),
        released: Mutex::new(false),
    });
    state.leases.insert(kv_lease_id, (rec, guard));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn dgx_gb10_phys(available_gib: usize, swap_used_gib: usize) -> PhysicalMemory {
        PhysicalMemory {
            total_bytes: 121 * GIB,
            available_bytes: available_gib * GIB,
            swap_used_bytes: swap_used_gib * GIB,
        }
    }

    fn temp_ledger(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "hanzo-mem-adm-test-{}-{}",
            std::process::id(),
            name
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir.join("memory-admission.json")
    }

    #[test]
    fn parse_linux_meminfo_never_counts_swap_as_capacity() {
        let sample = "\
MemTotal:       126877696 kB
MemFree:         20971520 kB
MemAvailable:    52428800 kB
SwapTotal:       99614720 kB
SwapFree:        72351744 kB
";
        let phys = PhysicalMemory::parse_linux_meminfo(sample).unwrap();
        assert_eq!(phys.total_bytes, 121 * GIB);
        // Must equal MemAvailable (50 GiB), NEVER MemAvailable + SwapFree!
        assert_eq!(phys.available_bytes, 50 * GIB);
        assert_eq!(phys.swap_used_bytes, 26 * GIB);
    }

    #[test]
    fn dgx_second_32gib_model_is_atomically_denied_even_with_69gib_free_swap() {
        // Reproduces the exact DGX GB10 incident:
        // 121 GiB unified RAM, 24.2 GiB infra reserve, 96.8 GiB max budget.
        // Production :1234 already loaded 32.4 GiB weights + 3.2 GiB KV + 2 GiB overhead (37.6 GiB),
        // plus k3s/sqld/desktop (~35 GiB) -> MemAvailable = 48 GiB (with 69 GiB free swap!).
        let path = temp_ledger("dgx-duplicate-denied");
        let ctrl = AdmissionController::with_path(path.clone());
        let phys_initial = dgx_gb10_phys(86, 26);
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };

        // 1. Production model admitted cleanly.
        let prod = ctrl
            .acquire_with_probes(
                "prod-1234".into(),
                1001,
                Some(111),
                "Zen7-35B-A3B".into(),
                32 * GIB,
                4 * GIB,
                2 * GIB,
                phys_initial,
                policy,
                |_, _| true,
                |_| 0,
            )
            .expect("production model must fit");
        assert_eq!(prod.total_bytes, 38 * GIB);

        // 2a. Even with max_concurrent_large_models=2, physical headroom denies a second 32 GiB
        // instance on :1245 while MemAvailable=48 GiB (and 69 GiB free swap exists).
        let phys_after_prod = dgx_gb10_phys(48, 26);
        let err = ctrl
            .acquire_with_probes(
                "bench-1245".into(),
                1002,
                Some(222),
                "Zen7-35B-A3B-bench".into(),
                32 * GIB,
                4 * GIB,
                2 * GIB,
                phys_after_prod,
                AdmissionPolicy {
                    max_concurrent_large_models: 2,
                    ..policy
                },
                |_, _| true,
                // Production already materialized its 38 GiB in MemAvailable.
                |pid| if pid == 1001 { 38 * GIB } else { 0 },
            )
            .expect_err("second 32 GiB model MUST be denied by physical headroom")
            .to_string();
        assert!(err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"), "{err}");
        assert!(err.contains("NEVER counted as model capacity"), "{err}");
        assert!(err.contains("pid=1001"), "{err}");

        // 2b. Default max_concurrent_large_models=1 denies a second >=8 GiB model EVEN when
        // physical MemAvailable is temporarily generous (e.g. fresh boot before k3s warms up).
        let err_cap = ctrl
            .acquire_with_probes(
                "bench-1245-fresh".into(),
                1003,
                Some(333),
                "Zen7-35B-A3B-bench".into(),
                12 * GIB,
                2 * GIB,
                2 * GIB,
                dgx_gb10_phys(80, 0),
                policy,
                |_, _| true,
                |pid| if pid == 1001 { 38 * GIB } else { 0 },
            )
            .expect_err(
                "second large model MUST be denied by default max_concurrent_large_models=1",
            )
            .to_string();
        assert!(
            err_cap.contains("max_concurrent_large_models=1"),
            "{err_cap}"
        );

        // 2c. A small sidecar (2 GiB < 8 GiB threshold) still coexists cleanly within budget.
        ctrl.acquire_with_probes(
            "embed-sidecar".into(),
            1004,
            Some(444),
            "qwen3-embedding-0.6b".into(),
            2 * GIB,
            0,
            2 * GIB,
            dgx_gb10_phys(48, 26),
            policy,
            |_, _| true,
            |pid| if pid == 1001 { 38 * GIB } else { 0 },
        )
        .expect("small 2 GiB sidecar must coexist alongside 1 large model");

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn concurrent_racing_loads_are_serialized_by_flock_no_toctou() {
        // Two threads simultaneously try to load 55 GiB each on a 121 GiB host (budget 96 GiB,
        // MemAvailable 95 GiB). Without atomic flock + unmaterialized lease accounting, BOTH would
        // read MemAvailable=95 GiB and crash the host. Exactly ONE must succeed and ONE must fail.
        let path = temp_ledger("concurrent-race");
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };
        let phys = dgx_gb10_phys(95, 0);
        let admitted = Arc::new(AtomicUsize::new(0));
        let denied = Arc::new(AtomicUsize::new(0));

        let mut handles = Vec::new();
        for i in 0..4u32 {
            let p = path.clone();
            let adm = admitted.clone();
            let den = denied.clone();
            handles.push(std::thread::spawn(move || {
                let ctrl = AdmissionController::with_path(p);
                let res = ctrl.acquire_with_probes(
                    format!("race-{i}"),
                    2000 + i,
                    Some(500 + i as u64),
                    format!("model-{i}"),
                    50 * GIB,
                    3 * GIB,
                    2 * GIB,
                    phys,
                    policy,
                    |_, _| true,
                    |_| 0, // Neither has materialized RSS yet!
                );
                match res {
                    Ok(_) => adm.fetch_add(1, Ordering::SeqCst),
                    Err(_) => den.fetch_add(1, Ordering::SeqCst),
                };
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(
            admitted.load(Ordering::SeqCst),
            1,
            "exactly one racer may be admitted"
        );
        assert_eq!(
            denied.load(Ordering::SeqCst),
            3,
            "other three racers must be atomically denied"
        );

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn dead_pid_lease_is_automatically_reaped_on_next_acquisition() {
        let path = temp_ledger("dead-pid-reap");
        let ctrl = AdmissionController::with_path(path.clone());
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };
        let phys = dgx_gb10_phys(95, 0);

        ctrl.acquire_with_probes(
            "crashed-holder".into(),
            99991,
            Some(42),
            "crashed-model".into(),
            60 * GIB,
            4 * GIB,
            2 * GIB,
            phys,
            policy,
            |_, _| true,
            |_| 0,
        )
        .unwrap();

        // Next acquisition sees pid=99991 is dead -> reaps stale lease and succeeds cleanly.
        let rec = ctrl
            .acquire_with_probes(
                "fresh-holder".into(),
                99992,
                Some(43),
                "fresh-model".into(),
                60 * GIB,
                4 * GIB,
                2 * GIB,
                phys,
                policy,
                |pid, _| pid != 99991,
                |_| 0,
            )
            .expect("dead lease should have been auto-reaped");
        assert_eq!(rec.pid, 99992);

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn kv_cache_growth_is_enforced_against_existing_lease() {
        let path = temp_ledger("kv-growth");
        let ctrl = AdmissionController::with_path(path.clone());
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };

        // Initial weight lease: 60 GiB weights + 0 KV + 2 GiB overhead = 62 GiB.
        ctrl.acquire_with_probes(
            "model-1".into(),
            3001,
            Some(10),
            "big-model".into(),
            60 * GIB,
            0,
            2 * GIB,
            dgx_gb10_phys(95, 0),
            policy,
            |_, _| true,
            |_| 0,
        )
        .unwrap();

        // Post-weight load: MemAvailable dropped to 33 GiB.
        // Requesting 16 GiB KV (need 16 + 24 reserve = 40 GiB > 33 GiB) MUST be denied.
        let err = ctrl
            .acquire_with_probes(
                "model-1".into(),
                3001,
                Some(10),
                "big-model".into(),
                60 * GIB,
                16 * GIB,
                2 * GIB,
                dgx_gb10_phys(33, 0),
                policy,
                |_, _| true,
                |_| 62 * GIB,
            )
            .expect_err("oversized KV growth must be denied")
            .to_string();
        assert!(err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"), "{err}");

        // Requesting 8 GiB KV (need 8 + 24 reserve = 32 GiB <= 33 GiB) succeeds and updates lease.
        let ok = ctrl
            .acquire_with_probes(
                "model-1".into(),
                3001,
                Some(10),
                "big-model".into(),
                60 * GIB,
                8 * GIB,
                2 * GIB,
                dgx_gb10_phys(33, 0),
                policy,
                |_, _| true,
                |_| 62 * GIB,
            )
            .expect("bounded KV growth must succeed");
        assert_eq!(ok.kv_bytes, 8 * GIB);
        assert_eq!(ok.total_bytes, 70 * GIB);

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn shared_ple_inode_is_deduplicated_across_co_resident_models() {
        let path = temp_ledger("shared-ple");
        let ctrl = AdmissionController::with_path(path.clone());
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 16 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 2,
        };
        let ple_inode = SharedWeightInode {
            dev: 103,
            ino: 43778830,
            bytes: 21 * GIB,
        };

        // Process 1: zen7 (21 GiB Q4_K_M + 21 GiB shared PLE + 3 GiB KV + 2 GiB overhead = 47 GiB).
        let zen7 = ctrl
            .acquire_with_probes_and_shared(
                "zen7".into(),
                4001,
                Some(10),
                "zen7".into(),
                21 * GIB,
                vec![ple_inode.clone()],
                3 * GIB,
                2 * GIB,
                dgx_gb10_phys(80, 0),
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
            )
            .expect("zen7 base must be admitted");
        assert_eq!(zen7.weights_bytes, 42 * GIB);
        assert_eq!(zen7.total_bytes, 47 * GIB);

        // Process 2: zen7-mini (12 GiB PQ2_0 + SAME 21 GiB PLE inode + 1 GiB KV + 2 GiB overhead).
        // With 37 GiB MemAvailable (e.g. evo Strix Halo), charging 33 GiB + 16 GiB reserve would
        // fail, but deduplicating the shared 21 GiB PLE inode charges only 15 GiB incremental.
        let mini = ctrl
            .acquire_with_probes_and_shared(
                "zen7-mini".into(),
                4002,
                Some(20),
                "zen7-mini".into(),
                12 * GIB,
                vec![ple_inode],
                1 * GIB,
                2 * GIB,
                dgx_gb10_phys(37, 0),
                policy,
                |_, _| true,
                |pid| if pid == 4001 { 47 * GIB } else { 0 },
                |_| Vec::new(),
            )
            .expect("zen7-mini sharing PLE inode must be admitted with 0 duplicate PLE bytes");
        assert_eq!(mini.weights_bytes, 12 * GIB);
        assert_eq!(mini.total_bytes, 15 * GIB);

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn parse_drm_fdinfo_counts_rocm_gtt_once_per_client() {
        let fd1 = "\
drm-driver:\tamdgpu
drm-client-id:\t9611
drm-resident-gtt:\t29410208 KiB
drm-resident-vram:\t23932 KiB
drm-memory-gtt:\t29410208 KiB
";
        let fd2 = fd1; // dup'd fd for same drm-client-id must not double-count
        let total = parse_drm_fdinfo_entries(&[fd1.to_string(), fd2.to_string()]);
        assert_eq!(total, (29_410_208 + 23_932) * 1024);
    }

    #[test]
    fn parse_shared_gguf_maps_extracts_inode_and_size() {
        let maps = "\
74617e600000-74668f66c000 r--s 00000000 103:05 43778830 /data/models/zen7-35b-a3b/Zen7-35B-A3B-PLE-Q8_0.gguf
7fff00000000-7fff00001000 r--p 00000000 103:05 12345 /usr/lib/libc.so.6
";
        let (inos, bytes) = parse_shared_gguf_maps(maps);
        assert_eq!(inos, vec![43778830]);
        assert_eq!(bytes, 0x74668f66c000usize - 0x74617e600000usize);
    }

    #[test]
    fn linux_proc_stat_treats_zombies_and_pid_reuse_as_dead() {
        let zombie = "193327 (hanzo-engine) Z 193233 193327 193233 0 -1 4227084 0 0 0 0 0 0 0 0 20 0 1 0 12267103 0 0";
        assert!(!is_linux_proc_stat_alive(zombie, Some(12267103)));
        assert!(!is_linux_proc_stat_alive(zombie, None));

        let dead = "193327 (hanzo (v1)) X 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 12267103 0 0";
        assert!(!is_linux_proc_stat_alive(dead, Some(12267103)));

        let live = "193327 (hanzo-engine) S 193233 193327 193233 0 -1 4227084 0 0 0 0 0 0 0 0 20 0 1 0 12267103 0 0";
        assert!(is_linux_proc_stat_alive(live, Some(12267103)));
        assert!(!is_linux_proc_stat_alive(live, Some(99999999)));
    }

    #[test]
    fn same_pid_four_model_zen7_admits_under_dgx_budget_while_blocking_rival_pid() {
        // Reproduces DGX GB10 (97.35 GiB budget, max_concurrent_large_models=1) serving all 4
        // Zen 7 models inside ONE `from-config` PID:
        //   1) zen7 base (23.4 GiB NVFP4 + 256 MiB demand-paged PLE + 4 GiB KV + 2 GiB overhead)
        //   2) zen7-coder SwitchLinear adapter (1.9 GiB, 0 KV, 0 overhead)
        //   3) zen7-cyber SwitchLinear adapter (241 MiB, 0 KV, 0 overhead)
        //   4) zen7-mini (12.3 GiB weights + SAME PLE inode deduplicated to 0 + 2 GiB KV + 2 GiB overhead)
        let path = temp_ledger("same-pid-4model-zen7");
        let ctrl = AdmissionController::with_path(path.clone());
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: (97.35 * GIB as f64) as usize,
            max_concurrent_large_models: 1,
        };
        let pid = 5500u32;
        let ple_inode = SharedWeightInode {
            dev: 103,
            ino: 77001,
            bytes: PLE_MMAP_RESIDENT_ESTIMATE_BYTES,
        };

        let zen7 = ctrl
            .acquire_with_probes_and_shared(
                "pid-5500-zen7".into(),
                pid,
                Some(100),
                "zen7".into(),
                24 * GIB,
                vec![ple_inode.clone()],
                4 * GIB,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(92, 0),
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
            )
            .expect("zen7 base must admit");

        let coder = ctrl
            .acquire_with_probes_and_shared(
                "pid-5500-coder".into(),
                pid,
                Some(100),
                "zen7-coder".into(),
                1950 * MIB,
                Vec::new(),
                0,
                0,
                dgx_gb10_phys(62, 0),
                policy,
                |_, _| true,
                |p| if p == pid { zen7.total_bytes } else { 0 },
                |_| Vec::new(),
            )
            .expect("zen7-coder SwitchLinear adapter must admit in same PID");

        let cyber = ctrl
            .acquire_with_probes_and_shared(
                "pid-5500-cyber".into(),
                pid,
                Some(100),
                "zen7-cyber".into(),
                241 * MIB,
                Vec::new(),
                0,
                0,
                dgx_gb10_phys(60, 0),
                policy,
                |_, _| true,
                |p| {
                    if p == pid {
                        zen7.total_bytes + coder.total_bytes
                    } else {
                        0
                    }
                },
                |_| Vec::new(),
            )
            .expect("zen7-cyber SwitchLinear adapter must admit in same PID");

        let mini = ctrl
            .acquire_with_probes_and_shared(
                "pid-5500-mini".into(),
                pid,
                Some(100),
                "zen7-mini".into(),
                13 * GIB,
                vec![ple_inode],
                2 * GIB,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(59, 0),
                policy,
                |_, _| true,
                |p| {
                    if p == pid {
                        zen7.total_bytes + coder.total_bytes + cyber.total_bytes
                    } else {
                        0
                    }
                },
                |_| Vec::new(),
            )
            .expect("zen7-mini must admit in same PID with shared PLE dedup");
        assert_eq!(mini.weights_bytes, 13 * GIB);

        let aggregate = zen7.total_bytes + coder.total_bytes + cyber.total_bytes + mini.total_bytes;
        assert!(
            aggregate < 55 * GIB,
            "4-model aggregate ({:.2} GiB) must stay well under 97.35 GiB budget",
            to_gib(aggregate)
        );

        // Same-PID over-budget load MUST still be denied by host_budget_bytes.
        let over_err = ctrl
            .acquire_with_probes(
                "pid-5500-huge".into(),
                pid,
                Some(100),
                "oversized-model".into(),
                60 * GIB,
                4 * GIB,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(95, 0),
                policy,
                |_, _| true,
                |p| if p == pid { aggregate } else { 0 },
            )
            .expect_err("same-PID over-budget load must still be denied")
            .to_string();
        assert!(
            over_err.contains("exceeds host physical inference budget"),
            "{over_err}"
        );

        // A rival PID trying to start a second large process MUST still be blocked by
        // max_concurrent_large_models=1.
        let rival_err = ctrl
            .acquire_with_probes(
                "pid-9999-rival".into(),
                9999,
                Some(200),
                "rival-large".into(),
                12 * GIB,
                2 * GIB,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(60, 0),
                policy,
                |_, _| true,
                |p| if p == pid { aggregate } else { 0 },
            )
            .expect_err("rival PID large model must still be blocked")
            .to_string();
        assert!(
            rival_err.contains("max_concurrent_large_models=1"),
            "{rival_err}"
        );

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[cfg(unix)]
    #[test]
    fn classify_weight_files_caps_mmap_ple_and_dedups_hardlinked_shards() {
        let dir =
            std::env::temp_dir().join(format!("hanzo-classify-weights-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let dir_a = dir.join("base");
        let dir_b = dir.join("variant");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();

        let shared_shard = dir_a.join("model-00001-of-00002.safetensors");
        let ple_shard = dir_a.join("ple-00000-of-00001.safetensors");
        let unique_shard = dir_b.join("model-00002-of-00002.safetensors");
        let linked_shard = dir_b.join("model-00001-of-00002.safetensors");

        // Sparse files avoid actual disk space while giving exact metadata lengths.
        File::create(&shared_shard)
            .unwrap()
            .set_len((10 * GIB) as u64)
            .unwrap();
        File::create(&ple_shard)
            .unwrap()
            .set_len((20 * GIB) as u64)
            .unwrap();
        File::create(&unique_shard)
            .unwrap()
            .set_len((2 * GIB) as u64)
            .unwrap();
        fs::hard_link(&shared_shard, &linked_shard).unwrap();

        let fp_a = classify_weight_files(&[shared_shard.clone(), ple_shard.clone()]);
        assert_eq!(fp_a.private_bytes, 0);
        // 10 GiB wired shard + 256 MiB capped demand-paged PLE (NOT 20 GiB!).
        assert_eq!(
            fp_a.total_bytes(),
            10 * GIB + PLE_MMAP_RESIDENT_ESTIMATE_BYTES
        );

        let path = dir.join("ledger.json");
        let ctrl = AdmissionController::with_path(path);
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 16 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };
        let rec_a = ctrl
            .acquire_with_probes_and_shared(
                "base".into(),
                7001,
                Some(1),
                "zen7".into(),
                fp_a.private_bytes,
                fp_a.shared_inodes,
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(90, 0),
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
            )
            .expect("base model must admit");
        assert_eq!(
            rec_a.weights_bytes,
            10 * GIB + PLE_MMAP_RESIDENT_ESTIMATE_BYTES
        );

        // Variant model shares hardlinked 10 GiB shard + 20 GiB PLE inode, adding only 2 GiB unique.
        let fp_b = classify_weight_files(&[linked_shard, ple_shard, unique_shard]);
        let rec_b = ctrl
            .acquire_with_probes_and_shared(
                "variant".into(),
                7001,
                Some(1),
                "zen7-variant".into(),
                fp_b.private_bytes,
                fp_b.shared_inodes,
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(78, 0),
                policy,
                |_, _| true,
                |_| rec_a.total_bytes,
                |_| Vec::new(),
            )
            .expect("variant model deduplicating hardlinked shard + PLE must admit");
        assert_eq!(
            rec_b.weights_bytes,
            2 * GIB,
            "hardlinked 10 GiB shard and shared PLE must charge 0 duplicate bytes"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fp8_ple_safetensors_shard_detected_by_header_and_capped() {
        let dir = std::env::temp_dir().join(format!(
            "hanzo_fp8_ple_header_test_{}_{}",
            std::process::id(),
            next_lease_seq()
        ));
        let _ = fs::create_dir_all(&dir);
        let shard = dir.join("model-00001-of-00011.safetensors");
        let hdr = br#"{"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"F8_E4M3","shape":[1000,128],"data_offsets":[0,128000]}}"#;
        let mut f = fs::File::create(&shard).expect("create temp safetensors");
        use std::io::Write;
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr).unwrap();
        f.set_len(2 * GIB as u64).unwrap();
        drop(f);

        assert!(
            is_shared_ple_file(&shard),
            "model-00001 with ngram_embedding header must be recognized as shared PLE"
        );
        let fp = classify_weight_files(&[shard]);
        assert_eq!(fp.shared_inodes.len(), 1);
        assert_eq!(
            fp.shared_inodes[0].bytes, PLE_MMAP_RESIDENT_ESTIMATE_BYTES,
            "FP8 PLE safetensors shard must be capped at PLE_MMAP_RESIDENT_ESTIMATE_BYTES"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    fn seed_job_lease(ledger_path: &Path, hanzod_pid: u32, job_id: &str, bytes: usize) {
        let mut ledger: AdmissionLedgerFile = fs::read_to_string(ledger_path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(AdmissionLedgerFile {
                version: 1,
                ..Default::default()
            });
        ledger.leases.push(MemoryLeaseRecord {
            lease_id: format!("job-{job_id}-{hanzod_pid}"),
            pid: hanzod_pid,
            process_start_ticks: None,
            model_id: format!("job:{job_id}"),
            weights_bytes: 0,
            kv_bytes: 0,
            overhead_bytes: bytes,
            total_bytes: bytes,
            updated_at_unix: 0,
            shared_inodes: Vec::new(),
        });
        fs::write(ledger_path, serde_json::to_vec_pretty(&ledger).unwrap()).unwrap();
    }

    #[test]
    fn own_parent_job_lease_is_not_double_counted_against_mem_available() {
        // Reproduces the exact DGX incident: hanzod (pid=2987693) reserved 24 GiB for job
        // `aa-v51-gdp-pdf-mirror-100x5-dgx-v2`, then spawned hanzo-engine inside that job with
        // MemAvailable = 42.55 GiB and infra_reserve = 24 GiB. Without self-lease exclusion,
        // subtracting the 24 GiB parent job lease leaves 18.55 GiB < 40 GiB and spuriously denies.
        let path = temp_ledger("self-job-lease-excluded");
        let hanzod_pid = 2_987_693u32;
        let job_id = "aa-v51-gdp-pdf-mirror-100x5-dgx-v2";
        seed_job_lease(&path, hanzod_pid, job_id, 24 * GIB);

        let ctrl = AdmissionController::with_path(path.clone());
        let phys = PhysicalMemory {
            total_bytes: 121 * GIB,
            available_bytes: (42.55 * GIB as f64) as usize,
            swap_used_bytes: 0,
        };
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };

        let rec = ctrl
            .acquire_with_full_probes(
                "pid-8001-model-1".into(),
                8001,
                Some(1234),
                "eval-model".into(),
                14 * GIB,
                Vec::new(),
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                phys,
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                Some(job_id),
                |cand| cand == hanzod_pid,
            )
            .expect("own parent hanzod job lease must not be double-counted against MemAvailable");
        assert_eq!(rec.total_bytes, 16 * GIB);

        // Parent job lease MUST remain intact on disk (owned by hanzod's JobReservation guard).
        let persisted: AdmissionLedgerFile =
            serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
        assert!(
            persisted
                .leases
                .iter()
                .any(|l| l.model_id == format!("job:{job_id}") && l.pid == hanzod_pid),
            "parent hanzod job lease must stay persisted in ledger"
        );

        // Infra reserve is still strictly enforced even after excluding own parent job lease:
        // needing 20 GiB + 24 GiB reserve = 44 GiB > 42.55 GiB MemAvailable MUST still fail.
        let reserve_err = ctrl
            .acquire_with_full_probes(
                "pid-8001-model-2".into(),
                8001,
                Some(1234),
                "too-large-for-reserve".into(),
                18 * GIB,
                Vec::new(),
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                phys,
                policy,
                |_, _| true,
                |p| if p == 8001 { 16 * GIB } else { 0 },
                |_| Vec::new(),
                Some(job_id),
                |cand| cand == hanzod_pid,
            )
            .expect_err("infra reserve floor must still fail closed")
            .to_string();
        assert!(
            reserve_err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"),
            "{reserve_err}"
        );

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn peer_job_lease_with_different_job_id_is_still_subtracted_fail_closed() {
        let path = temp_ledger("peer-job-lease-fail-closed");
        let hanzod_pid = 2_987_693u32;
        seed_job_lease(&path, hanzod_pid, "own-job-alpha", 12 * GIB);
        seed_job_lease(&path, hanzod_pid, "peer-job-beta", 24 * GIB);

        let ctrl = AdmissionController::with_path(path.clone());
        let phys = PhysicalMemory {
            total_bytes: 121 * GIB,
            available_bytes: (42.55 * GIB as f64) as usize,
            swap_used_bytes: 0,
        };
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };

        // Even though `hanzod_pid` is an ancestor and `own-job-alpha` is excluded, the sibling
        // `peer-job-beta` (24 GiB) MUST remain subtracted: 42.55 - 24 = 18.55 < 16 + 24 = 40 GiB.
        let err = ctrl
            .acquire_with_full_probes(
                "pid-8002-model-1".into(),
                8002,
                Some(1235),
                "eval-model".into(),
                14 * GIB,
                Vec::new(),
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                phys,
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                Some("own-job-alpha"),
                |cand| cand == hanzod_pid,
            )
            .expect_err("different peer job lease must still be subtracted fail-closed")
            .to_string();
        assert!(err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"), "{err}");
        assert!(err.contains("job:peer-job-beta"), "{err}");
        assert!(
            !err.contains("job:own-job-alpha"),
            "own job lease must not be blamed as a peer holder: {err}"
        );

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn unset_job_id_or_non_ancestor_pid_still_subtracts_all_leases_fail_closed() {
        let path = temp_ledger("unset-job-id-and-non-ancestor-fail-closed");
        let hanzod_pid = 2_987_693u32;
        let job_id = "aa-v51-gdp-pdf-mirror-100x5-dgx-v2";
        seed_job_lease(&path, hanzod_pid, job_id, 24 * GIB);

        let ctrl = AdmissionController::with_path(path.clone());
        let phys = PhysicalMemory {
            total_bytes: 121 * GIB,
            available_bytes: (42.55 * GIB as f64) as usize,
            swap_used_bytes: 0,
        };
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };

        // Case 1: Unset JOB_ID (None) -> ALL leases subtracted fail-closed even if PID is ancestor.
        let unset_err = ctrl
            .acquire_with_full_probes(
                "pid-8003-model-1".into(),
                8003,
                Some(1236),
                "eval-model".into(),
                14 * GIB,
                Vec::new(),
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                phys,
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                None,
                |cand| cand == hanzod_pid,
            )
            .expect_err("unset JOB_ID must subtract all leases fail-closed")
            .to_string();
        assert!(
            unset_err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"),
            "{unset_err}"
        );
        assert!(unset_err.contains(&format!("job:{job_id}")), "{unset_err}");

        // Case 2: Matching JOB_ID but lease PID is NOT an ancestor hanzod -> fail-closed.
        let non_ancestor_err = ctrl
            .acquire_with_full_probes(
                "pid-8004-model-1".into(),
                8004,
                Some(1237),
                "eval-model".into(),
                14 * GIB,
                Vec::new(),
                0,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                phys,
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                Some(job_id),
                |_| false,
            )
            .expect_err("non-ancestor PID with matching JOB_ID must fail closed")
            .to_string();
        assert!(
            non_ancestor_err.contains("ERR_UNIFIED_MEMORY_ADMISSION_DENIED"),
            "{non_ancestor_err}"
        );
        assert!(
            non_ancestor_err.contains(&format!("job:{job_id}")),
            "{non_ancestor_err}"
        );

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }

    #[test]
    fn proc_stat_ancestor_comm_and_job_id_env_precedence() {
        let hanzod_stat = "2987693 (hanzod) S 2962 2987693 2987693 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 1 0 12345 0 0";
        assert_eq!(
            parse_linux_proc_stat_comm_and_ppid(hanzod_stat),
            Some(("hanzod", 2962))
        );
        assert!(is_hanzod_comm("hanzod"));
        assert!(!is_hanzod_comm("bash"));
        assert!(!is_hanzod_comm("hanzo-engine"));

        let tricky_stat = "4200 (my (worker)) S 2987693 4200 4200 0 -1 0 0";
        assert_eq!(
            parse_linux_proc_stat_comm_and_ppid(tricky_stat),
            Some(("my (worker)", 2_987_693))
        );

        assert_eq!(
            resolve_job_id_from(Some("hanzo-job-1"), Some("job-2")).as_deref(),
            Some("hanzo-job-1")
        );
        assert_eq!(
            resolve_job_id_from(Some("   "), Some(" job-2 ")).as_deref(),
            Some("job-2")
        );
        assert_eq!(resolve_job_id_from(None, Some("job-2")).as_deref(), Some("job-2"));
        assert_eq!(resolve_job_id_from(None, None), None);
    }

    #[test]
    fn isq_quantization_scales_safetensors_weight_estimate_conservatively() {
        let dir = std::env::temp_dir().join(format!(
            "hanzo-isq-ratio-test-{}-{}",
            std::process::id(),
            next_lease_seq()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let bf16_shard = dir.join("model-00001-of-00001.safetensors");
        let gguf_shard = dir.join("already-quantized.gguf");
        let ple_shard = dir.join("ple-00000-of-00001.safetensors");
        File::create(&bf16_shard)
            .unwrap()
            .set_len((66 * GIB) as u64)
            .unwrap();
        File::create(&gguf_shard)
            .unwrap()
            .set_len((20 * GIB) as u64)
            .unwrap();
        File::create(&ple_shard)
            .unwrap()
            .set_len((20 * GIB) as u64)
            .unwrap();

        let unquant = classify_weight_files_with_isq(&[bf16_shard.clone()], None);
        assert_eq!(unquant.total_bytes(), 66 * GIB);

        // Q8_0 (pack_factor=2 -> ratio 0.575): 66 GiB -> ~37.95 GiB (conservative floor for norms/embeddings).
        let q8 = classify_weight_files_with_isq(&[bf16_shard.clone()], Some(hanzo_quant::IsqType::Q8_0));
        assert!(
            q8.total_bytes() >= 37 * GIB && q8.total_bytes() <= 39 * GIB,
            "Q8_0 estimate should be ~37.95 GiB, got {:.2} GiB",
            to_gib(q8.total_bytes())
        );

        // Q4K (pack_factor=4 -> ratio 0.3625): 66 GiB -> ~23.93 GiB.
        let q4 = classify_weight_files_with_isq(&[bf16_shard], Some(hanzo_quant::IsqType::Q4K));
        assert!(
            q4.total_bytes() >= 23 * GIB && q4.total_bytes() <= 25 * GIB,
            "Q4K estimate should be ~23.93 GiB, got {:.2} GiB",
            to_gib(q4.total_bytes())
        );

        // GGUF files are already quantized on disk and PLE files stay capped at 256 MiB.
        let gguf_and_ple = classify_weight_files_with_isq(
            &[gguf_shard, ple_shard],
            Some(hanzo_quant::IsqType::Q4K),
        );
        assert_eq!(
            gguf_and_ple.total_bytes(),
            20 * GIB + PLE_MMAP_RESIDENT_ESTIMATE_BYTES
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unified_memory_headroom_respects_infra_reserve_isq_peers_and_excludes_own_job_lease() {
        let path = temp_ledger("headroom-probe");
        let hanzod_pid = 2_987_693u32;
        let own_job = "own-serve-job";
        seed_job_lease(&path, hanzod_pid, own_job, 24 * GIB);

        let ctrl = AdmissionController::with_path(path.clone());
        let policy = AdmissionPolicy {
            infra_reserve_bytes: 24 * GIB,
            host_budget_bytes: 96 * GIB,
            max_concurrent_large_models: 1,
        };

        // Primary model: 20 GiB weights + 2 GiB overhead = 22 GiB.
        let primary = WeightFootprint {
            private_bytes: 20 * GIB,
            shared_inodes: Vec::new(),
        };

        // 1. Ample headroom (MemAvailable = 86 GiB): own parent job lease is excluded, leaving
        //    86 - 24 (infra_reserve) - 22 (primary) = 40 GiB available for optional DFlash.
        let ample = ctrl
            .unified_memory_headroom_with_probes(
                &primary,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(86, 0),
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                Some(own_job),
                |cand| cand == hanzod_pid,
            )
            .unwrap();
        assert_eq!(ample.peer_reserved_bytes, 0);
        assert_eq!(ample.primary_estimated_bytes, 22 * GIB);
        assert_eq!(ample.available_headroom_bytes, 40 * GIB);

        // 2. Tight headroom (MemAvailable = 49 GiB): 49 - 24 (infra) - 22 (primary) = 3 GiB
        //    (< drafter + 4 GiB margin -> auto-skip optional DFlash without crashing primary load).
        let tight = ctrl
            .unified_memory_headroom_with_probes(
                &primary,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(49, 0),
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                Some(own_job),
                |cand| cand == hanzod_pid,
            )
            .unwrap();
        assert_eq!(tight.available_headroom_bytes, 3 * GIB);

        // 3. Sibling peer job lease (different job_id) IS subtracted fail-closed.
        seed_job_lease(&path, hanzod_pid, "peer-job", 30 * GIB);
        let with_peer = ctrl
            .unified_memory_headroom_with_probes(
                &primary,
                DEFAULT_RUNTIME_OVERHEAD_BYTES,
                dgx_gb10_phys(86, 0),
                policy,
                |_, _| true,
                |_| 0,
                |_| Vec::new(),
                Some(own_job),
                |cand| cand == hanzod_pid,
            )
            .unwrap();
        assert_eq!(with_peer.peer_reserved_bytes, 30 * GIB);
        assert_eq!(with_peer.peer_unmaterialized_bytes, 30 * GIB);
        // effective_avail = 86 - 30 = 56; phys_headroom = 56 - 24 = 32; minus 22 primary = 10 GiB.
        assert_eq!(with_peer.available_headroom_bytes, 10 * GIB);

        let _ = fs::remove_dir_all(path.parent().unwrap());
    }
}
