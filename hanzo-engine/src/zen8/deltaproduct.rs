//! Native Rust **Zen 8 `DeltaProduct`** Rank-`k` Composed Householder Recurrent State Transition.
//!
//! Generalizes Zen 7's rank-1 Gated Delta Net (`GDN`) state recurrence:
//! ```text
//! S_t = alpha_t * S_{t-1} + beta_t * k_t * (v_t - alpha_t * S_{t-1}^T k_t)^T
//!     = (I - beta_t k_t k_t^T) (alpha_t S_{t-1}) + beta_t k_t v_t^T
//! ```
//! to `k` composed Householder reflections + value injections per token step (`k = 2` or `k = 4`):
//! ```text
//! S^(0) = alpha_t * S_{t-1}
//! For j = 1..k:
//!   H_j = I - beta_j * k_hat_j * k_hat_j^T          (||k_hat_j||_2 = 1, beta_j in [0, 2])
//!   S^(j) = H_j * S^(j-1) + beta_j * k_hat_j * v_j^T
//!         = S^(j-1) + beta_j * k_hat_j * (v_j - (S^(j-1))^T k_hat_j)^T
//! S_t = S^(k)
//! ```
//!
//! # Key Properties
//! - **Spectral Norm Bound `<= 1.0`**: for `||k_hat_j||_2 = 1` and `beta_j in [0, 2]`, every
//!   Householder factor `H_j = I - beta_j k_hat_j k_hat_j^T` has eigenvalues `{1, 1 - beta_j}`,
//!   so `||H_j||_2 = 1.0` and `||alpha_t * H_k ... H_1||_2 <= alpha_t <= spectral_norm_bound <= 1.0`.
//! - **Kai-Adaptive Write-Skip**: sub-writes `j >= 1` whose normalized prediction error surprise
//!   `||v_j - (S^(j-1))^T k_hat_j||_2 / sqrt(d_v)` falls below `kai_write_skip_threshold` are
//!   skipped with `0` FLOPs and `0.0` state perturbation.
//! - **GDN Prefix-Cache Walk-Back Compatible**: stores state in `[num_heads, head_k_dim, head_v_dim]`
//!   layout with `seqlen_offset`, providing bit-exact `snapshot()` / `restore()` AND zero-friction
//!   conversion to/from [`crate::kv_cache::RecurrentStateSnapshot`] for `PrefixCacheManagerV2`.

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::RecurrentStateSnapshot;

#[inline]
#[allow(clippy::cast_precision_loss)]
fn usize_to_f64(n: usize) -> f64 {
    n as f64
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_to_f32(x: f64) -> f32 {
    x as f32
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Configuration for Zen 8 Rank-`k` Householder `DeltaProduct` recurrent state transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeltaProductConfig {
    /// Number of recurrent value heads (e.g. `32` in Zen 7/8 GDN layers).
    pub num_heads: usize,
    /// Per-head key dimension `d_k` (e.g. `128`).
    pub head_k_dim: usize,
    /// Per-head value dimension `d_v` (e.g. `128`).
    pub head_v_dim: usize,
    /// Number of composed Householder reflection steps `k` per token (default `2`; common `2` or `4`).
    pub rank_k: usize,
    /// Strict spectral norm upper bound on the homogeneous transition operator `<= 1.0`.
    /// Clamps `alpha_t in [0.0, spectral_norm_bound]` and `beta_j in [0.0, 2.0]`.
    pub spectral_norm_bound: f64,
    /// Optional per-head Frobenius norm ceiling preventing unbounded additive value drift over
    /// 10M–100M streamed tokens (`0.0` disables norm projection).
    pub max_state_frob_norm: f64,
    /// Kai-adaptive write-skip threshold on sub-write RMS surprise `||e_j||_2 / sqrt(d_v)`.
    /// Sub-writes `j >= 1` with surprise `< kai_write_skip_threshold` are skipped (`0.0` disables).
    pub kai_write_skip_threshold: f64,
    /// Numerical epsilon for L2 key normalization `k_hat = k / sqrt(||k||^2 + eps^2)`.
    pub key_norm_eps: f64,
    /// Whether to initialize square head states (`d_k == d_v`) to identity (`true`) or zeros (`false`).
    pub init_identity: bool,
}

impl Default for DeltaProductConfig {
    fn default() -> Self {
        Self {
            num_heads: 8,
            head_k_dim: 64,
            head_v_dim: 64,
            rank_k: 2,
            spectral_norm_bound: 1.0,
            max_state_frob_norm: 64.0 * 8.0, // 64 * sqrt(64)
            kai_write_skip_threshold: 0.0,
            key_norm_eps: 1e-6,
            init_identity: false,
        }
    }
}

impl DeltaProductConfig {
    /// Rank-2 Householder `DeltaProduct` preset (e.g. Zen 8 fast GDN upgrade).
    pub fn rank2(num_heads: usize, head_k_dim: usize, head_v_dim: usize) -> Self {
        let frob_cap = 64.0 * usize_to_f64(head_k_dim.max(1)).sqrt();
        Self {
            num_heads,
            head_k_dim,
            head_v_dim,
            rank_k: 2,
            spectral_norm_bound: 1.0,
            max_state_frob_norm: frob_cap,
            kai_write_skip_threshold: 0.0,
            key_norm_eps: 1e-6,
            init_identity: false,
        }
    }

    /// Rank-4 Householder `DeltaProduct` preset (high-expressivity non-abelian state tracking).
    pub fn rank4(num_heads: usize, head_k_dim: usize, head_v_dim: usize) -> Self {
        let mut cfg = Self::rank2(num_heads, head_k_dim, head_v_dim);
        cfg.rank_k = 4;
        cfg
    }

    /// Zen 8 GDN production preset (`num_v_heads = 32, d_k = 128, d_v = 128, rank_k = 2`).
    pub fn zen8_gdn_35b() -> Self {
        let mut cfg = Self::rank2(32, 128, 128);
        cfg.kai_write_skip_threshold = 0.05;
        cfg
    }

    /// Validate configuration invariants.
    pub fn validate(&self) -> Result<()> {
        if self.num_heads == 0 || self.head_k_dim == 0 || self.head_v_dim == 0 {
            hanzo_ml::bail!(
                "DeltaProductConfig: num_heads ({}), head_k_dim ({}), head_v_dim ({}) must be > 0",
                self.num_heads,
                self.head_k_dim,
                self.head_v_dim
            );
        }
        if self.rank_k == 0 || self.rank_k > 16 {
            hanzo_ml::bail!(
                "DeltaProductConfig: rank_k ({}) must be in 1..=16",
                self.rank_k
            );
        }
        if !self.spectral_norm_bound.is_finite()
            || self.spectral_norm_bound <= 0.0
            || self.spectral_norm_bound > 1.0
        {
            hanzo_ml::bail!(
                "DeltaProductConfig: spectral_norm_bound ({}) must be finite in (0.0, 1.0]",
                self.spectral_norm_bound
            );
        }
        if !self.max_state_frob_norm.is_finite() || self.max_state_frob_norm < 0.0 {
            hanzo_ml::bail!(
                "DeltaProductConfig: max_state_frob_norm ({}) must be finite and >= 0.0",
                self.max_state_frob_norm
            );
        }
        if !self.kai_write_skip_threshold.is_finite() || self.kai_write_skip_threshold < 0.0 {
            hanzo_ml::bail!(
                "DeltaProductConfig: kai_write_skip_threshold ({}) must be finite and >= 0.0",
                self.kai_write_skip_threshold
            );
        }
        if !self.key_norm_eps.is_finite() || self.key_norm_eps <= 0.0 {
            hanzo_ml::bail!(
                "DeltaProductConfig: key_norm_eps ({}) must be finite and > 0.0",
                self.key_norm_eps
            );
        }
        Ok(())
    }

    #[inline]
    pub const fn head_state_elems(&self) -> usize {
        self.head_k_dim * self.head_v_dim
    }

    #[inline]
    pub const fn total_state_elems(&self) -> usize {
        self.num_heads * self.head_k_dim * self.head_v_dim
    }
}

/// One Householder sub-write `(k_j, v_j, beta_j)` for a single head in a `DeltaProduct` step.
#[derive(Debug, Clone)]
pub struct DeltaProductWrite<'a> {
    /// Key vector of length `head_k_dim` (normalized internally to unit norm).
    pub key: &'a [f64],
    /// Value vector of length `head_v_dim`.
    pub value: &'a [f64],
    /// Householder step size `beta_j`, clamped to `[0.0, 2.0]` to guarantee `||H_j||_2 <= 1.0`.
    /// `beta = 1.0` is an exact orthogonal projection overwrite; `beta = 2.0` is an exact
    /// orthogonal Householder reflection (`det(H_j) = -1`).
    pub beta: f64,
}

/// Per-step diagnostic telemetry from [`DeltaProductState::step`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaProductStepReport {
    /// Updated `seqlen_offset` after this token step.
    pub seqlen_offset: usize,
    /// Total Householder writes executed across all heads on this step.
    pub writes_executed: usize,
    /// Total sub-writes skipped by the Kai-adaptive surprise threshold.
    pub writes_skipped: usize,
    /// Maximum per-head Frobenius norm `max_h ||S_h||_F` after this step.
    pub max_head_frob_norm: f64,
    /// Effective clamped scalar decay applied on this step (`<= spectral_norm_bound`).
    pub effective_alpha: f64,
    /// Number of heads that triggered Frobenius trust-region projection on this step.
    pub norm_clamps: usize,
}

/// Bit-exact snapshot of [`DeltaProductState`], interoperable with `PrefixCacheManagerV2` and
/// [`RecurrentStateSnapshot`] walk-back from `036423ee6`.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaProductSnapshot {
    pub config: DeltaProductConfig,
    /// Flattened `[num_heads, head_k_dim, head_v_dim]` state in `f64`.
    pub state: Vec<f64>,
    /// Exact token count consumed into this recurrent state (matches `RecurrentStateSnapshot::seqlen_offset`).
    pub seqlen_offset: usize,
    pub total_writes_executed: u64,
    pub total_writes_skipped: u64,
    /// Deterministic SHA-256 hex digest over exact IEEE-754 bit patterns.
    pub sha256: String,
}

impl DeltaProductSnapshot {
    /// Convert this `DeltaProductSnapshot` into a [`RecurrentStateSnapshot`] compatible with
    /// `HybridCache::recurrent_prefix_snapshots_valid` and
    /// `PrefixCacheManagerV2::get_paged_recurrent_prefix_if_valid`.
    ///
    /// Materializes `recurrent_state` as `[1, num_heads, head_k_dim, head_v_dim]` in `F32` on `device`.
    pub fn to_recurrent_state_snapshot(
        &self,
        conv_state: Option<Tensor>,
        device: &Device,
    ) -> Result<RecurrentStateSnapshot> {
        let state_f32: Vec<f32> = self.state.iter().map(|&v| f64_to_f32(v)).collect();
        let recurrent_state = Tensor::from_vec(
            state_f32,
            (
                1,
                self.config.num_heads,
                self.config.head_k_dim,
                self.config.head_v_dim,
            ),
            &Device::Cpu,
        )?
        .to_device(device)?;
        let conv_state = match conv_state {
            Some(c) => c.to_device(device)?,
            None => Tensor::zeros((1, 1, 1), DType::F32, device)?,
        };
        Ok(RecurrentStateSnapshot {
            conv_state,
            recurrent_state,
            seqlen_offset: self.seqlen_offset,
        })
    }

    /// Reconstruct a [`DeltaProductSnapshot`] from a GDN [`RecurrentStateSnapshot`] retrieved
    /// from the prefix cache (e.g. after prefix walk-back).
    pub fn from_recurrent_state_snapshot(
        snap: &RecurrentStateSnapshot,
        config: DeltaProductConfig,
    ) -> Result<Self> {
        config.validate()?;
        let expected_elems = config.total_state_elems();
        let flat_f32 = snap
            .recurrent_state
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        if flat_f32.len() != expected_elems {
            hanzo_ml::bail!(
                "DeltaProductSnapshot::from_recurrent_state_snapshot: tensor elems ({}) != expected ({expected_elems})",
                flat_f32.len()
            );
        }
        let state: Vec<f64> = flat_f32.into_iter().map(f64::from).collect();
        let sha256 = compute_state_sha256(&state, snap.seqlen_offset, 0, 0);
        Ok(Self {
            config,
            state,
            seqlen_offset: snap.seqlen_offset,
            total_writes_executed: 0,
            total_writes_skipped: 0,
            sha256,
        })
    }
}

fn compute_state_sha256(
    state: &[f64],
    seqlen_offset: usize,
    writes_executed: u64,
    writes_skipped: u64,
) -> String {
    let mut h = Sha256::new();
    h.update((state.len() as u64).to_le_bytes());
    for &x in state {
        h.update(x.to_bits().to_le_bytes());
    }
    h.update((seqlen_offset as u64).to_le_bytes());
    h.update(writes_executed.to_le_bytes());
    h.update(writes_skipped.to_le_bytes());
    hex::encode(h.finalize())
}

/// Live recurrent state for a Zen 8 Rank-`k` Householder `DeltaProduct` layer.
#[derive(Debug, Clone)]
pub struct DeltaProductState {
    cfg: DeltaProductConfig,
    /// Flattened `[num_heads, head_k_dim, head_v_dim]` state accumulated in `f64` for
    /// long-horizon (10K–100M token) numerical stability.
    state: Vec<f64>,
    /// Number of token steps consumed into this state (aligns with GDN prefix cache `seqlen_offset`).
    seqlen_offset: usize,
    total_writes_executed: u64,
    total_writes_skipped: u64,
    /// Reusable zero-allocation per-step scratch buffers (excluded from snapshot/SHA-256).
    scratch_k_hat: Vec<f64>,
    scratch_pred_v: Vec<f64>,
    scratch_err: Vec<f64>,
}

impl DeltaProductState {
    /// Allocate a fresh [`DeltaProductState`] (zero-initialized, or identity when `init_identity`
    /// is enabled and `head_k_dim == head_v_dim`).
    pub fn new(cfg: DeltaProductConfig) -> Result<Self> {
        cfg.validate()?;
        let mut state = vec![0.0; cfg.total_state_elems()];
        if cfg.init_identity && cfg.head_k_dim == cfg.head_v_dim {
            let dk = cfg.head_k_dim;
            let stride = cfg.head_state_elems();
            for h in 0..cfg.num_heads {
                for i in 0..dk {
                    state[h * stride + i * dk + i] = 1.0;
                }
            }
        }
        let dk = cfg.head_k_dim;
        let dv = cfg.head_v_dim;
        Ok(Self {
            cfg,
            state,
            seqlen_offset: 0,
            total_writes_executed: 0,
            total_writes_skipped: 0,
            scratch_k_hat: vec![0.0; dk],
            scratch_pred_v: vec![0.0; dv],
            scratch_err: vec![0.0; dv],
        })
    }

    /// Exact logical memory footprint of the recurrent state matrix in bytes (`O(1)` in sequence length).
    #[inline]
    pub fn state_bytes(&self) -> usize {
        self.state.len() * std::mem::size_of::<f64>()
    }

    /// Exact total heap bytes allocated by this `DeltaProductState` (state + reusable scratch).
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        (self.state.capacity()
            + self.scratch_k_hat.capacity()
            + self.scratch_pred_v.capacity()
            + self.scratch_err.capacity())
            * std::mem::size_of::<f64>()
    }

    /// Load state directly from a flattened `[num_heads, head_k_dim, head_v_dim]` slice.
    pub fn load_state_from_slice(&mut self, data: &[f64], seqlen_offset: usize) -> Result<()> {
        if data.len() != self.state.len() {
            hanzo_ml::bail!(
                "DeltaProductState::load_state_from_slice: len {} != expected {}",
                data.len(),
                self.state.len()
            );
        }
        self.state.copy_from_slice(data);
        self.seqlen_offset = seqlen_offset;
        Ok(())
    }

    #[inline]
    pub fn config(&self) -> &DeltaProductConfig {
        &self.cfg
    }

    #[inline]
    pub fn seqlen_offset(&self) -> usize {
        self.seqlen_offset
    }

    #[inline]
    pub fn total_writes(&self) -> (u64, u64) {
        (self.total_writes_executed, self.total_writes_skipped)
    }

    /// Borrow the raw flattened state slice `[num_heads, head_k_dim, head_v_dim]`.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.state
    }

    /// Borrow a single head's `[head_k_dim, head_v_dim]` matrix slice.
    #[inline]
    pub fn head_slice(&self, head: usize) -> &[f64] {
        let stride = self.cfg.head_state_elems();
        &self.state[head * stride..(head + 1) * stride]
    }

    /// Reset state to initial zeros (or identity if configured) and `seqlen_offset = 0`.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        if self.cfg.init_identity && self.cfg.head_k_dim == self.cfg.head_v_dim {
            let dk = self.cfg.head_k_dim;
            let stride = self.cfg.head_state_elems();
            for h in 0..self.cfg.num_heads {
                for i in 0..dk {
                    self.state[h * stride + i * dk + i] = 1.0;
                }
            }
        }
        self.seqlen_offset = 0;
        self.total_writes_executed = 0;
        self.total_writes_skipped = 0;
    }

    /// Verify every state entry is strictly finite (zero NaN, zero +/-Inf).
    pub fn is_all_finite(&self) -> bool {
        self.state.iter().all(|x| x.is_finite())
    }

    /// Frobenius norm `||S_h||_F` of head `head`.
    pub fn head_frob_norm(&self, head: usize) -> f64 {
        let s = self.head_slice(head);
        dot_f64(s, s).sqrt()
    }

    /// Maximum Frobenius norm across all heads.
    pub fn max_head_frob_norm(&self) -> f64 {
        (0..self.cfg.num_heads)
            .map(|h| self.head_frob_norm(h))
            .fold(0.0f64, f64::max)
    }

    /// Deterministic SHA-256 fingerprint over exact IEEE-754 state bits and counters.
    pub fn sha256_fingerprint(&self) -> String {
        compute_state_sha256(
            &self.state,
            self.seqlen_offset,
            self.total_writes_executed,
            self.total_writes_skipped,
        )
    }

    /// Capture a bit-exact snapshot compatible with GDN prefix caching & walk-back.
    pub fn snapshot(&self) -> DeltaProductSnapshot {
        DeltaProductSnapshot {
            config: self.cfg.clone(),
            state: self.state.clone(),
            seqlen_offset: self.seqlen_offset,
            total_writes_executed: self.total_writes_executed,
            total_writes_skipped: self.total_writes_skipped,
            sha256: self.sha256_fingerprint(),
        }
    }

    /// Restore bit-exact state (`0.0` drift) from a previously captured [`DeltaProductSnapshot`].
    pub fn restore(&mut self, snap: &DeltaProductSnapshot) -> Result<()> {
        if snap.state.len() != self.state.len()
            || snap.config.num_heads != self.cfg.num_heads
            || snap.config.head_k_dim != self.cfg.head_k_dim
            || snap.config.head_v_dim != self.cfg.head_v_dim
        {
            hanzo_ml::bail!("DeltaProductState::restore: snapshot shape mismatch");
        }
        self.state.copy_from_slice(&snap.state);
        self.seqlen_offset = snap.seqlen_offset;
        self.total_writes_executed = snap.total_writes_executed;
        self.total_writes_skipped = snap.total_writes_skipped;
        Ok(())
    }

    /// Maximum absolute difference between live state and a snapshot (`0.0` = bit-exact).
    pub fn max_abs_diff_from_snapshot(&self, snap: &DeltaProductSnapshot) -> f64 {
        if self.state.len() != snap.state.len() || self.seqlen_offset != snap.seqlen_offset {
            return f64::INFINITY;
        }
        self.state
            .iter()
            .zip(snap.state.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    }

    /// Query readout `o_h = S_h^T q_h` for a single head `head`, returning a vector of length `head_v_dim`.
    pub fn query_head(&self, head: usize, query: &[f64]) -> Result<Vec<f64>> {
        if head >= self.cfg.num_heads {
            hanzo_ml::bail!(
                "DeltaProductState::query_head: head {head} >= num_heads {}",
                self.cfg.num_heads
            );
        }
        let dk = self.cfg.head_k_dim;
        let dv = self.cfg.head_v_dim;
        if query.len() != dk {
            hanzo_ml::bail!(
                "DeltaProductState::query_head: query len {} != head_k_dim {dk}",
                query.len()
            );
        }
        let s = self.head_slice(head);
        let mut out = vec![0.0; dv];
        for i in 0..dk {
            let qi = query[i];
            if qi == 0.0 {
                continue;
            }
            let row = &s[i * dv..(i + 1) * dv];
            for j in 0..dv {
                out[j] += qi * row[j];
            }
        }
        Ok(out)
    }

    /// Execute one rank-`k` Householder `DeltaProduct` state update step across all heads:
    ///
    /// - `alpha`: per-head decay factor (clamped to `[0.0, cfg.spectral_norm_bound]`, where
    ///   `spectral_norm_bound <= 1.0`).
    /// - `head_writes`: slice of length `num_heads`; each head supplies up to `cfg.rank_k`
    ///   Householder sub-writes `(k_j, v_j, beta_j)` applied sequentially:
    ///   `S^(j) = (I - beta_j k_hat_j k_hat_j^T) S^(j-1) + beta_j k_hat_j v_j^T`.
    /// - `queries`: optional per-head query vectors (`num_heads` slices of length `head_k_dim`)
    ///   evaluated on the updated state `S_t` (`o_h = S_t^T q_h`).
    pub fn step(
        &mut self,
        alphas: &[f64],
        head_writes: &[Vec<DeltaProductWrite<'_>>],
        queries: Option<&[&[f64]]>,
    ) -> Result<(Option<Vec<Vec<f64>>>, DeltaProductStepReport)> {
        let slices: Vec<&[DeltaProductWrite<'_>]> = head_writes.iter().map(Vec::as_slice).collect();
        self.step_slices(alphas, &slices, queries)
    }

    /// Zero-allocation slice variant of [`Self::step`] for hot streaming loops (`1M–100M` tokens)
    /// and direct `hanzo_ml::Tensor` GDN forward hooks.
    pub fn step_slices(
        &mut self,
        alphas: &[f64],
        head_writes: &[&[DeltaProductWrite<'_>]],
        queries: Option<&[&[f64]]>,
    ) -> Result<(Option<Vec<Vec<f64>>>, DeltaProductStepReport)> {
        let nh = self.cfg.num_heads;
        let dk = self.cfg.head_k_dim;
        let dv = self.cfg.head_v_dim;
        if alphas.len() != nh {
            hanzo_ml::bail!(
                "DeltaProductState::step: alphas len ({}) != num_heads ({nh})",
                alphas.len()
            );
        }
        if head_writes.len() != nh {
            hanzo_ml::bail!(
                "DeltaProductState::step: head_writes len ({}) != num_heads ({nh})",
                head_writes.len()
            );
        }
        if let Some(qs) = queries {
            if qs.len() != nh {
                hanzo_ml::bail!(
                    "DeltaProductState::step: queries len ({}) != num_heads ({nh})",
                    qs.len()
                );
            }
        }

        let eps_sq = self.cfg.key_norm_eps * self.cfg.key_norm_eps;
        let inv_sqrt_dv = 1.0 / usize_to_f64(dv).sqrt();
        let stride = self.cfg.head_state_elems();

        let mut writes_executed = 0usize;
        let mut writes_skipped = 0usize;
        let mut max_frob = 0.0f64;
        let mut max_eff_alpha = 0.0f64;
        let mut norm_clamps = 0usize;

        let k_hat = &mut self.scratch_k_hat;
        let pred_v = &mut self.scratch_pred_v;
        let err = &mut self.scratch_err;

        for h in 0..nh {
            let writes = head_writes[h];
            if writes.len() > self.cfg.rank_k {
                hanzo_ml::bail!(
                    "DeltaProductState::step: head {h} supplied {} writes > rank_k ({})",
                    writes.len(),
                    self.cfg.rank_k
                );
            }

            // 1. Decay gate clamped to [0.0, spectral_norm_bound <= 1.0]
            let raw_alpha = alphas[h];
            let alpha = if raw_alpha.is_finite() {
                raw_alpha.clamp(0.0, self.cfg.spectral_norm_bound)
            } else {
                0.0
            };
            max_eff_alpha = max_eff_alpha.max(alpha);

            let s = &mut self.state[h * stride..(h + 1) * stride];
            if alpha != 1.0 {
                for v in s.iter_mut() {
                    *v *= alpha;
                }
            }

            // 2. Sequential rank-k Householder updates:
            //    H_j = I - beta_j k_hat_j k_hat_j^T, beta_j in [0, 2] => ||H_j||_2 == 1.0
            //    S <- S + beta_j * k_hat_j * (v_j - S^T k_hat_j)^T
            for (w_idx, w) in writes.iter().enumerate() {
                if w.key.len() != dk || w.value.len() != dv {
                    hanzo_ml::bail!(
                        "DeltaProductState::step: head {h} write {w_idx} dim mismatch (k={}, v={}, expected {dk}, {dv})",
                        w.key.len(),
                        w.value.len()
                    );
                }
                if !w.beta.is_finite()
                    || !w.key.iter().all(|x| x.is_finite())
                    || !w.value.iter().all(|x| x.is_finite())
                {
                    writes_skipped += 1;
                    continue;
                }
                let beta = w.beta.clamp(0.0, 2.0);
                if beta == 0.0 {
                    writes_skipped += 1;
                    continue;
                }

                // Unit-normalize key k_hat_j
                let k_norm = (dot_f64(w.key, w.key) + eps_sq).sqrt();
                let inv_kn = 1.0 / k_norm;
                for i in 0..dk {
                    k_hat[i] = w.key[i] * inv_kn;
                }

                // Compute current memory readout pred_v = S^T k_hat_j
                pred_v.fill(0.0);
                for i in 0..dk {
                    let ki = k_hat[i];
                    if ki == 0.0 {
                        continue;
                    }
                    let row = &s[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        pred_v[j] += ki * row[j];
                    }
                }

                // Prediction error e_j = v_j - S^T k_hat_j and Kai surprise
                let mut err_sq = 0.0;
                for j in 0..dv {
                    let e = w.value[j] - pred_v[j];
                    err[j] = e;
                    err_sq += e * e;
                }
                let surprise = err_sq.sqrt() * inv_sqrt_dv;

                // Kai-adaptive write-skip for sub-writes j >= 1
                if w_idx > 0
                    && self.cfg.kai_write_skip_threshold > 0.0
                    && surprise < self.cfg.kai_write_skip_threshold
                {
                    writes_skipped += 1;
                    continue;
                }

                // Rank-1 Householder delta update: S += beta * k_hat * err^T
                for i in 0..dk {
                    let scale = beta * k_hat[i];
                    if scale == 0.0 {
                        continue;
                    }
                    let row = &mut s[i * dv..(i + 1) * dv];
                    for j in 0..dv {
                        row[j] += scale * err[j];
                    }
                }
                writes_executed += 1;
            }

            // 3. Long-horizon Frobenius norm bound + fail-closed finiteness check
            let mut frob = dot_f64(s, s).sqrt();
            if !frob.is_finite() {
                s.fill(0.0);
                frob = 0.0;
                norm_clamps += 1;
            } else if self.cfg.max_state_frob_norm > 0.0 && frob > self.cfg.max_state_frob_norm {
                let scale = self.cfg.max_state_frob_norm / frob;
                for v in s.iter_mut() {
                    *v *= scale;
                }
                frob = self.cfg.max_state_frob_norm;
                norm_clamps += 1;
            }
            max_frob = max_frob.max(frob);
        }

        self.seqlen_offset += 1;
        self.total_writes_executed += writes_executed as u64;
        self.total_writes_skipped += writes_skipped as u64;

        let outputs = match queries {
            Some(qs) => {
                let mut outs = Vec::with_capacity(nh);
                for (h, &q) in qs.iter().enumerate() {
                    outs.push(self.query_head(h, q)?);
                }
                Some(outs)
            }
            None => None,
        };

        Ok((
            outputs,
            DeltaProductStepReport {
                seqlen_offset: self.seqlen_offset,
                writes_executed,
                writes_skipped,
                max_head_frob_norm: max_frob,
                effective_alpha: max_eff_alpha,
                norm_clamps,
            },
        ))
    }

    /// Convenience single-step helper when `num_heads == 1` or uniform alpha/writes across heads.
    pub fn step_uniform_alpha(
        &mut self,
        alpha: f64,
        head_writes: &[Vec<DeltaProductWrite<'_>>],
        queries: Option<&[&[f64]]>,
    ) -> Result<(Option<Vec<Vec<f64>>>, DeltaProductStepReport)> {
        let alphas = vec![alpha; self.cfg.num_heads];
        self.step(&alphas, head_writes, queries)
    }

    /// Construct the exact `[d_k, d_k]` homogeneous transition matrix
    /// `T = alpha * H_k * ... * H_1` for a sequence of `(k_j, beta_j)` factors, useful for
    /// spectral stability diagnostics and unit verification.
    pub fn composed_householder_transition(
        alpha: f64,
        factors: &[(&[f64], f64)],
        spectral_norm_bound: f64,
        key_norm_eps: f64,
    ) -> Vec<f64> {
        let d = factors.first().map(|(k, _)| k.len()).unwrap_or(0);
        let mut t = vec![0.0; d * d];
        let eff_alpha = alpha.clamp(0.0, spectral_norm_bound.min(1.0));
        for i in 0..d {
            t[i * d + i] = eff_alpha;
        }
        let eps_sq = key_norm_eps * key_norm_eps;
        for &(k, raw_beta) in factors {
            let beta = raw_beta.clamp(0.0, 2.0);
            let inv_kn = 1.0 / (dot_f64(k, k) + eps_sq).sqrt();
            let k_hat: Vec<f64> = k.iter().map(|&x| x * inv_kn).collect();
            // Left-multiply: T <- (I - beta k_hat k_hat^T) T = T - beta k_hat (k_hat^T T)
            let mut kt_t = vec![0.0; d];
            for i in 0..d {
                let ki = k_hat[i];
                for j in 0..d {
                    kt_t[j] += ki * t[i * d + j];
                }
            }
            for i in 0..d {
                let scale = beta * k_hat[i];
                for j in 0..d {
                    t[i * d + j] -= scale * kt_t[j];
                }
            }
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestRng(u64);
    impl TestRng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        #[allow(clippy::cast_precision_loss)]
        fn next_signed(&mut self) -> f64 {
            let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            u * 2.0 - 1.0
        }
    }

    fn spectral_norm_power_iter(m: &[f64], d: usize) -> f64 {
        let mut v = vec![0.0; d];
        for i in 0..d {
            v[i] = ((i + 1) as f64).sin() + 0.5;
        }
        let mut mv = vec![0.0; d];
        let mut mtmv = vec![0.0; d];
        for _ in 0..40 {
            let nrm = dot_f64(&v, &v).sqrt().max(1e-12);
            for x in &mut v {
                *x /= nrm;
            }
            mv.fill(0.0);
            for i in 0..d {
                for j in 0..d {
                    mv[i] += m[i * d + j] * v[j];
                }
            }
            mtmv.fill(0.0);
            for i in 0..d {
                for j in 0..d {
                    mtmv[j] += m[i * d + j] * mv[i];
                }
            }
            v.copy_from_slice(&mtmv);
        }
        let nrm = dot_f64(&v, &v).sqrt().max(1e-12);
        for x in &mut v {
            *x /= nrm;
        }
        mv.fill(0.0);
        for i in 0..d {
            for j in 0..d {
                mv[i] += m[i * d + j] * v[j];
            }
        }
        dot_f64(&mv, &mv).sqrt()
    }

    #[test]
    fn deltaproduct_rank_k_10000_step_streaming_stability() -> Result<()> {
        for rank_k in [2usize, 4usize] {
            let d = 16;
            let cfg = DeltaProductConfig {
                num_heads: 2,
                head_k_dim: d,
                head_v_dim: d,
                rank_k,
                spectral_norm_bound: 1.0,
                max_state_frob_norm: 64.0,
                kai_write_skip_threshold: 0.0,
                key_norm_eps: 1e-6,
                init_identity: true,
            };
            let mut state = DeltaProductState::new(cfg.clone())?;
            let mut rng = TestRng::new(0xD317_A000 + rank_k as u64);
            let mut keys = vec![vec![0.0; d]; rank_k];
            let mut vals = vec![vec![0.0; d]; rank_k];

            for step in 0..10_000usize {
                for j in 0..rank_k {
                    for i in 0..d {
                        keys[j][i] = rng.next_signed();
                        vals[j][i] = rng.next_signed() * 0.5;
                    }
                }
                // Mix full Householder reflections (beta up to 2.0) and delta overwrites,
                // plus intentionally request alpha = 1.05 occasionally to verify <= 1.0 clamping!
                let alpha = if step % 250 == 0 { 1.05 } else { 0.995 };
                let betas: Vec<f64> = (0..rank_k)
                    .map(|j| 0.5 + 1.5 * ((step + j) % 5) as f64 / 4.0)
                    .collect();

                let mut head_writes = Vec::with_capacity(2);
                for _ in 0..2 {
                    let ws: Vec<DeltaProductWrite<'_>> = (0..rank_k)
                        .map(|j| DeltaProductWrite {
                            key: &keys[j],
                            value: &vals[j],
                            beta: betas[j],
                        })
                        .collect();
                    head_writes.push(ws);
                }

                let (_, rep) = state.step_uniform_alpha(alpha, &head_writes, None)?;
                assert!(
                    rep.effective_alpha <= 1.0,
                    "rank_k={rank_k} step={step}: effective_alpha {} > 1.0",
                    rep.effective_alpha
                );
                assert!(
                    rep.max_head_frob_norm.is_finite()
                        && rep.max_head_frob_norm <= cfg.max_state_frob_norm + 1e-9,
                    "rank_k={rank_k} step={step}: Frobenius norm {} exceeded cap {}",
                    rep.max_head_frob_norm,
                    cfg.max_state_frob_norm
                );
            }

            assert_eq!(state.seqlen_offset(), 10_000);
            assert!(
                state.is_all_finite(),
                "rank_k={rank_k}: non-finite state after 10k steps"
            );

            // Also verify composed homogeneous transition spectral norm <= 1.0
            let factors: Vec<(&[f64], f64)> = keys.iter().map(|k| (k.as_slice(), 2.0)).collect();
            let t = DeltaProductState::composed_householder_transition(1.0, &factors, 1.0, 1e-6);
            let spec = spectral_norm_power_iter(&t, d);
            assert!(
                spec <= 1.0 + 1e-6,
                "rank_k={rank_k}: composed Householder spectral norm {spec} > 1.0"
            );
        }
        Ok(())
    }

    #[test]
    fn deltaproduct_rank_k_beats_rank1_orthogonal_multi_key_recall() -> Result<()> {
        let d = 16;
        let mut rng = TestRng::new(20261222);

        for rank_k in [2usize, 4usize] {
            // Create `rank_k` mutually orthogonal unit basis keys + distinct dense value vectors
            let mut orth_keys = Vec::with_capacity(rank_k);
            let mut orth_vals = Vec::with_capacity(rank_k);
            for j in 0..rank_k {
                let mut k = vec![0.0; d];
                k[j * 3] = 1.0;
                orth_keys.push(k);
                let v: Vec<f64> = (0..d).map(|_| rng.next_signed() * 2.0).collect();
                orth_vals.push(v);
            }

            // Rank-k DeltaProduct writes all `rank_k` orthogonal (k_j, v_j) pairs in ONE step!
            let mut dp = DeltaProductState::new(DeltaProductConfig {
                num_heads: 1,
                head_k_dim: d,
                head_v_dim: d,
                rank_k,
                spectral_norm_bound: 1.0,
                max_state_frob_norm: 256.0,
                kai_write_skip_threshold: 0.0,
                key_norm_eps: 1e-12,
                init_identity: false,
            })?;
            let dp_writes = vec![(0..rank_k)
                .map(|j| DeltaProductWrite {
                    key: &orth_keys[j],
                    value: &orth_vals[j],
                    beta: 1.0,
                })
                .collect::<Vec<_>>()];
            dp.step_uniform_alpha(1.0, &dp_writes, None)?;

            // Rank-1 GDN baseline can only perform 1 rank-1 update on this step (superposing keys/values)
            let mut r1 = DeltaProductState::new(DeltaProductConfig {
                num_heads: 1,
                head_k_dim: d,
                head_v_dim: d,
                rank_k: 1,
                spectral_norm_bound: 1.0,
                max_state_frob_norm: 256.0,
                kai_write_skip_threshold: 0.0,
                key_norm_eps: 1e-12,
                init_identity: false,
            })?;
            let mut avg_k = vec![0.0; d];
            let mut avg_v = vec![0.0; d];
            for j in 0..rank_k {
                for i in 0..d {
                    avg_k[i] += orth_keys[j][i];
                    avg_v[i] += orth_vals[j][i] / usize_to_f64(rank_k);
                }
            }
            let r1_writes = vec![vec![DeltaProductWrite {
                key: &avg_k,
                value: &avg_v,
                beta: 1.0,
            }]];
            r1.step_uniform_alpha(1.0, &r1_writes, None)?;

            // Measure exact recall MSE across all `rank_k` orthogonal keys
            let mut dp_mse = 0.0;
            let mut r1_mse = 0.0;
            for j in 0..rank_k {
                let pred_dp = dp.query_head(0, &orth_keys[j])?;
                let pred_r1 = r1.query_head(0, &orth_keys[j])?;
                for i in 0..d {
                    let e_dp = pred_dp[i] - orth_vals[j][i];
                    let e_r1 = pred_r1[i] - orth_vals[j][i];
                    dp_mse += e_dp * e_dp;
                    r1_mse += e_r1 * e_r1;
                }
            }
            let denom = usize_to_f64(rank_k * d);
            dp_mse /= denom;
            r1_mse /= denom;

            assert!(
                dp_mse < 1e-12,
                "rank_k={rank_k}: expected exact orthogonal multi-key recall, got MSE={dp_mse:.3e}"
            );
            assert!(
                r1_mse > 0.25 && dp_mse < r1_mse * 1e-6,
                "rank_k={rank_k}: expected DeltaProduct ({dp_mse:.3e}) to decisively beat rank-1 ({r1_mse:.3e})"
            );
        }
        Ok(())
    }

    #[test]
    fn deltaproduct_kai_adaptive_write_skip() -> Result<()> {
        let d = 8;
        let cfg = DeltaProductConfig {
            num_heads: 1,
            head_k_dim: d,
            head_v_dim: d,
            rank_k: 3,
            spectral_norm_bound: 1.0,
            max_state_frob_norm: 128.0,
            kai_write_skip_threshold: 0.1,
            key_norm_eps: 1e-12,
            init_identity: false,
        };
        let mut dp = DeltaProductState::new(cfg)?;
        let mut k1 = vec![0.0; d];
        k1[0] = 1.0;
        let mut k2 = vec![0.0; d];
        k2[1] = 1.0;
        let v1 = vec![1.0; d];
        // Tiny value on orthogonal key k2 -> surprise = 0.01 < 0.1 => Kai skips sub-write 1!
        let v2_tiny = vec![0.01; d];
        // Large value on k2 => high surprise => Kai executes sub-write 2!
        let v2_large = vec![2.0; d];

        let (_, rep1) = dp.step_uniform_alpha(
            1.0,
            &[vec![
                DeltaProductWrite {
                    key: &k1,
                    value: &v1,
                    beta: 1.0,
                },
                DeltaProductWrite {
                    key: &k2,
                    value: &v2_tiny,
                    beta: 1.0,
                },
            ]],
            None,
        )?;
        assert_eq!(rep1.writes_executed, 1);
        assert_eq!(rep1.writes_skipped, 1);
        // k2 was skipped so query at k2 remains exact 0.0
        let q2_after_skip = dp.query_head(0, &k2)?;
        assert!(q2_after_skip.iter().all(|&x| x == 0.0));

        // Now send high-surprise write on k2 -> executed!
        let (_, rep2) = dp.step_uniform_alpha(
            1.0,
            &[vec![
                DeltaProductWrite {
                    key: &k1,
                    value: &v1,
                    beta: 1.0,
                },
                DeltaProductWrite {
                    key: &k2,
                    value: &v2_large,
                    beta: 1.0,
                },
            ]],
            None,
        )?;
        assert_eq!(rep2.writes_executed, 2);
        assert_eq!(rep2.writes_skipped, 0);
        let q2_after_write = dp.query_head(0, &k2)?;
        for &val in &q2_after_write {
            assert!((val - 2.0).abs() < 1e-9);
        }
        Ok(())
    }

    #[test]
    fn deltaproduct_snapshot_restore_and_gdn_prefix_cache_compat() -> Result<()> {
        let d = 8;
        let cfg = DeltaProductConfig::rank2(2, d, d);
        let mut dp = DeltaProductState::new(cfg.clone())?;
        let mut rng = TestRng::new(4242);

        let mut step_once = |st: &mut DeltaProductState| -> Result<()> {
            let k1: Vec<f64> = (0..d).map(|_| rng.next_signed()).collect();
            let v1: Vec<f64> = (0..d).map(|_| rng.next_signed()).collect();
            let k2: Vec<f64> = (0..d).map(|_| rng.next_signed()).collect();
            let v2: Vec<f64> = (0..d).map(|_| rng.next_signed()).collect();
            let writes = vec![
                vec![
                    DeltaProductWrite {
                        key: &k1,
                        value: &v1,
                        beta: 1.2,
                    },
                    DeltaProductWrite {
                        key: &k2,
                        value: &v2,
                        beta: 0.8,
                    },
                ];
                2
            ];
            let _ = st.step_uniform_alpha(0.98, &writes, None)?;
            Ok(())
        };

        for _ in 0..16 {
            step_once(&mut dp)?;
        }
        assert_eq!(dp.seqlen_offset(), 16);
        let snap16 = dp.snapshot();

        // Advance further to step 32
        for _ in 0..16 {
            step_once(&mut dp)?;
        }
        assert_eq!(dp.seqlen_offset(), 32);
        assert_ne!(dp.sha256_fingerprint(), snap16.sha256);

        // Restore bit-exact snapshot at prefix 16
        dp.restore(&snap16)?;
        assert_eq!(dp.seqlen_offset(), 16);
        assert_eq!(dp.max_abs_diff_from_snapshot(&snap16), 0.0);
        assert_eq!(dp.sha256_fingerprint(), snap16.sha256);

        // Verify exact interop with GDN prefix-cache RecurrentStateSnapshot (036423ee6 walk-back)
        let gdn_snap = snap16.to_recurrent_state_snapshot(None, &Device::Cpu)?;
        assert_eq!(gdn_snap.seqlen_offset, 16);
        assert_eq!(gdn_snap.recurrent_state.dims(), &[1, 2, d, d]);

        let roundtrip = DeltaProductSnapshot::from_recurrent_state_snapshot(&gdn_snap, cfg)?;
        assert_eq!(roundtrip.seqlen_offset, 16);
        // F32 tensor quantization error is < 1e-6
        let max_f32_err = roundtrip
            .state
            .iter()
            .zip(snap16.state.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_f32_err < 1e-5, "f32 roundtrip err {max_f32_err:.3e}");
        Ok(())
    }

    #[test]
    fn deltaproduct_nonabelian_householder_composition_and_repeated_key_degeneracy() {
        let d = 8;
        let k1 = [1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let k2 = [0.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];

        // 1. Distinct-key Householder reflections (beta = 2.0) are orthogonal and non-commutative.
        let t12 = DeltaProductState::composed_householder_transition(
            1.0,
            &[(&k1, 2.0), (&k2, 2.0)],
            1.0,
            1e-12,
        );
        let t21 = DeltaProductState::composed_householder_transition(
            1.0,
            &[(&k2, 2.0), (&k1, 2.0)],
            1.0,
            1e-12,
        );
        let mut noncomm_sq = 0.0;
        for (&a, &b) in t12.iter().zip(t21.iter()) {
            let diff = a - b;
            noncomm_sq += diff * diff;
        }
        assert!(
            noncomm_sq.sqrt() > 0.1,
            "expected non-abelian Householder composition, got ||H2H1 - H1H2||_F = {}",
            noncomm_sq.sqrt()
        );

        // Verify exact orthogonality ||T^T T - I||_F < 1e-11
        let mut orth_err_sq = 0.0;
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0;
                for p in 0..d {
                    acc += t12[p * d + i] * t12[p * d + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                let diff = acc - target;
                orth_err_sq += diff * diff;
            }
        }
        assert!(
            orth_err_sq.sqrt() < 1e-11,
            "expected exact orthogonality, got ||T^T T - I||_F = {:.3e}",
            orth_err_sq.sqrt()
        );

        // 2. Repeated identical key collapses algebraically to rank-1 with beta_eff = 1 - (1 - beta)^3.
        let beta: f64 = 0.5;
        let beta_eff = 1.0 - (1.0 - beta).powi(3);
        let t_rep = DeltaProductState::composed_householder_transition(
            1.0,
            &[(&k1, beta), (&k1, beta), (&k1, beta)],
            1.0,
            1e-12,
        );
        let t_r1 =
            DeltaProductState::composed_householder_transition(1.0, &[(&k1, beta_eff)], 1.0, 1e-12);
        let max_err = t_rep
            .iter()
            .zip(t_r1.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-12,
            "repeated-key degeneracy mismatch: {max_err:.3e}"
        );
    }
}
