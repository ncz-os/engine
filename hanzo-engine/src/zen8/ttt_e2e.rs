//! Native Rust **Zen 8 `TTT-E2E`** (End-to-End LM-Loss Test-Time Training) fast-weight overlay.
//!
//! Performs exact `K`-step online adaptation of a fixed-size `O(1)` 2-layer SiLU fast-weight MLP
//! `W_t = (W1, b1, W2)` directly through a **frozen** `lm_head` using exact analytic `f64`
//! cross-entropy gradients, a meta-learned per-step learning-rate schedule `eta_k`, an L2
//! trust-region ball around anchor `W_0`, an unsupervised **Kai aleatoric entropy gate**, and
//! bit-exact transactional `snapshot()` / `rollback()` (`0.0` drift).
//!
//! # Guarantees
//! - **Zero frozen-base drift**: the frozen `lm_head` is only read (`&[f64]` / `&Tensor`), never mutated.
//! - **Exact analytic gradients**: verified `< 1e-5` (typically `< 1e-8`) vs central finite differences.
//! - **Kai aleatoric rejection**: high-entropy aleatoric chunks are rejected with exact `0.0` weight delta.
//! - **Transactional MVCC**: `snapshot()` + `rollback()` restores bit-exact IEEE-754 weights,
//!   Titans momentum/RMS accumulators, key prototypes, and counters (`max_abs_diff == 0.0`).

use std::sync::Arc;

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const NORM_EPS: f64 = 1e-8;
const SILU_CLAMP: f64 = 40.0;
const RMS_BETA2: f64 = 0.99;
const RMS_EPS: f64 = 1e-6;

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
fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn silu(x: f64) -> f64 {
    let xc = x.clamp(-SILU_CLAMP, SILU_CLAMP);
    xc * sigmoid(xc)
}

#[inline]
fn silu_grad(x: f64) -> f64 {
    let xc = x.clamp(-SILU_CLAMP, SILU_CLAMP);
    let s = sigmoid(xc);
    s * (1.0 + xc * (1.0 - s))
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

fn normalize_unit(v: &[f64], eps: f64) -> Vec<f64> {
    let sq = dot_f64(v, v);
    let inv = 1.0 / (sq + eps).sqrt();
    v.iter().map(|&x| x * inv).collect()
}

/// Deterministic SplitMix64 + Box-Muller PRNG for reproducible fast-weight initialization.
struct DetRng {
    state: u64,
}

impl DetRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn next_f64_unit(&mut self) -> f64 {
        // 53-bit uniform in (0, 1)
        let bits = (self.next_u64() >> 11) | 1;
        (bits as f64) / ((1u64 << 53) as f64)
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_unit().max(1e-15);
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Exact numerically stable softmax cross-entropy loss, Shannon entropy (nats), and `dlogits`.
fn softmax_ce_entropy_and_grad(logits: &[f64], target: usize) -> (f64, f64, Vec<f64>) {
    let vocab = logits.len();
    debug_assert!(vocab > 0 && target < vocab);
    let max_l = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut exps = vec![0.0; vocab];
    let mut sum_exp = 0.0;
    for i in 0..vocab {
        let e = (logits[i] - max_l).exp();
        exps[i] = e;
        sum_exp += e;
    }
    let inv_sum = 1.0 / sum_exp.max(1e-300);
    let log_z = max_l + sum_exp.max(1e-300).ln();
    let nll = -(logits[target] - log_z);

    let mut entropy = 0.0;
    let mut dlogits = vec![0.0; vocab];
    for i in 0..vocab {
        let p = exps[i] * inv_sum;
        if p > 1e-300 {
            entropy -= p * p.ln();
        }
        dlogits[i] = p;
    }
    dlogits[target] -= 1.0;
    (nll, entropy, dlogits)
}

/// Configuration for Zen 8 End-to-End LM-Loss Test-Time Training (`TTT-E2E`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TttE2eConfig {
    /// Model hidden dimension (`d_model`).
    pub d_model: usize,
    /// Bottleneck hidden dimension of the 2-layer SiLU fast-weight MLP (`d_hidden`).
    pub d_hidden: usize,
    /// Number of inner `TTT-E2E` gradient steps `K` per accepted chunk.
    pub inner_steps: usize,
    /// Meta-learned per-step inner learning rates `eta_k` (`k = 0..K`).
    /// If shorter than `inner_steps`, the final entry is reused; if empty, `default_eta` is used.
    pub eta_schedule: Vec<f64>,
    /// Fallback inner learning rate when `eta_schedule` is empty.
    pub default_eta: f64,
    /// Residual output scaling `gamma_ttt` in `h_eff = h + gamma_ttt * g_q * MLP(q)`.
    pub gamma_ttt: f64,
    /// RMS-preconditioned Titans momentum coefficient (`0.0` disables momentum -> pure RMS/SGD).
    pub titans_momentum: f64,
    /// L2 anchor regularization toward initial fast weights `W_0`: `0.5 * l2_anchor * ||W - W_0||^2`.
    pub l2_anchor: f64,
    /// Hard L2 trust-region radius bound: `||W_t - W_0||_2 <= trust_region_norm` (`0.0` disables).
    pub trust_region_norm: f64,
    /// Global gradient L2 clip norm (`0.0` disables clipping).
    pub grad_clip_norm: f64,
    /// Whether to L2-normalize MLP query inputs `q_hat = q / sqrt(||q||^2 + eps)`.
    pub normalize_inputs: bool,
    /// **Kai aleatoric entropy gate** threshold on normalized predictive Shannon entropy
    /// `H(p) / ln(V) in [0.0, 1.0]`. Chunks whose mean normalized base entropy exceeds this
    /// threshold are rejected as aleatoric noise with exact `0.0` parameter delta.
    pub kai_entropy_threshold: f64,
    /// Optional raw Shannon entropy ceiling in nats (in addition to `kai_entropy_threshold`).
    pub kai_entropy_nats_max: Option<f64>,
    /// Low-NLL short-circuit floor: chunks already predicted below this mean NLL skip adaptation
    /// with exact `0.0` parameter delta.
    pub kai_low_nll_floor: f64,
    /// Optional unsupervised cross-half generalization probe for chunks of length `>= 4`.
    pub kai_cross_half_probe: bool,
    /// Minimum relative Half-2 NLL reduction `Delta_gen` required when `kai_cross_half_probe` is true.
    pub kai_gen_gain_threshold: f64,
    /// Number of virtual probe steps on Half 1 during cross-half Kai validation.
    pub kai_probe_steps: usize,
    /// Maximum number of normalized query resonance prototypes retained (`0` disables query gating,
    /// keeping `g_q = 1.0`).
    pub n_key_protos: usize,
    /// Query resonance cosine threshold `tau` when `n_key_protos > 0`.
    pub query_gate_tau: f64,
    /// Query resonance sigmoid sharpness `beta` when `n_key_protos > 0`.
    pub query_gate_beta: f64,
    /// Deterministic PRNG seed for initializing `W_0`.
    pub seed: u64,
}

impl Default for TttE2eConfig {
    fn default() -> Self {
        Self {
            d_model: 128,
            d_hidden: 64,
            inner_steps: 16,
            eta_schedule: vec![
                0.18, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06, 0.055, 0.05, 0.045, 0.04,
                0.035, 0.03, 0.025,
            ],
            default_eta: 0.08,
            gamma_ttt: 1.0,
            titans_momentum: 0.65,
            l2_anchor: 1e-4,
            trust_region_norm: 64.0,
            grad_clip_norm: 30.0,
            normalize_inputs: true,
            kai_entropy_threshold: 0.85,
            kai_entropy_nats_max: None,
            kai_low_nll_floor: 0.05,
            kai_cross_half_probe: false,
            kai_gen_gain_threshold: 0.35,
            kai_probe_steps: 4,
            n_key_protos: 0,
            query_gate_tau: 0.45,
            query_gate_beta: 20.0,
            seed: 0x5A65_6E38_777E_2E01,
        }
    }
}

impl TttE2eConfig {
    /// Production Zen 8 35B preset (`d_model = 2048, d_hidden = 256, K = 16`).
    pub fn zen8_35b() -> Self {
        Self {
            d_model: 2048,
            d_hidden: 256,
            inner_steps: 16,
            eta_schedule: vec![
                0.06, 0.055, 0.05, 0.045, 0.04, 0.035, 0.03, 0.028, 0.025, 0.022, 0.02, 0.018,
                0.016, 0.014, 0.012, 0.01,
            ],
            default_eta: 0.03,
            gamma_ttt: 1.0,
            titans_momentum: 0.65,
            l2_anchor: 1e-4,
            trust_region_norm: 160.0,
            grad_clip_norm: 30.0,
            normalize_inputs: true,
            kai_entropy_threshold: 0.85,
            kai_entropy_nats_max: None,
            kai_low_nll_floor: 0.10,
            kai_cross_half_probe: true,
            kai_gen_gain_threshold: 0.35,
            kai_probe_steps: 6,
            n_key_protos: 16,
            query_gate_tau: 0.45,
            query_gate_beta: 22.0,
            seed: 0x5A65_6E38_35B0_0001,
        }
    }

    /// Return the meta-learned learning rate `eta_k` for inner step `step`.
    #[inline]
    pub fn eta_for_step(&self, step: usize) -> f64 {
        if self.eta_schedule.is_empty() {
            self.default_eta
        } else if step < self.eta_schedule.len() {
            self.eta_schedule[step]
        } else {
            *self.eta_schedule.last().unwrap_or(&self.default_eta)
        }
    }

    /// Validate all configuration invariants before allocation.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.d_hidden == 0 {
            hanzo_ml::bail!(
                "TttE2eConfig: d_model ({}) and d_hidden ({}) must be > 0",
                self.d_model,
                self.d_hidden
            );
        }
        if !self.default_eta.is_finite() || self.default_eta <= 0.0 {
            hanzo_ml::bail!(
                "TttE2eConfig: default_eta ({}) must be finite and > 0.0",
                self.default_eta
            );
        }
        for (idx, &eta) in self.eta_schedule.iter().enumerate() {
            if !eta.is_finite() || eta <= 0.0 {
                hanzo_ml::bail!(
                    "TttE2eConfig: eta_schedule[{idx}] ({eta}) must be finite and > 0.0"
                );
            }
        }
        if !self.gamma_ttt.is_finite() || self.gamma_ttt < 0.0 {
            hanzo_ml::bail!(
                "TttE2eConfig: gamma_ttt ({}) must be finite and >= 0.0",
                self.gamma_ttt
            );
        }
        if !self.titans_momentum.is_finite()
            || self.titans_momentum < 0.0
            || self.titans_momentum >= 1.0
        {
            hanzo_ml::bail!(
                "TttE2eConfig: titans_momentum ({}) must be in [0.0, 1.0)",
                self.titans_momentum
            );
        }
        if !self.l2_anchor.is_finite() || self.l2_anchor < 0.0 {
            hanzo_ml::bail!(
                "TttE2eConfig: l2_anchor ({}) must be finite and >= 0.0",
                self.l2_anchor
            );
        }
        if !self.trust_region_norm.is_finite() || self.trust_region_norm < 0.0 {
            hanzo_ml::bail!(
                "TttE2eConfig: trust_region_norm ({}) must be finite and >= 0.0",
                self.trust_region_norm
            );
        }
        if !self.grad_clip_norm.is_finite() || self.grad_clip_norm < 0.0 {
            hanzo_ml::bail!(
                "TttE2eConfig: grad_clip_norm ({}) must be finite and >= 0.0",
                self.grad_clip_norm
            );
        }
        if !self.kai_entropy_threshold.is_finite()
            || self.kai_entropy_threshold <= 0.0
            || self.kai_entropy_threshold > 1.0
        {
            hanzo_ml::bail!(
                "TttE2eConfig: kai_entropy_threshold ({}) must be finite in (0.0, 1.0]",
                self.kai_entropy_threshold
            );
        }
        if let Some(nats_max) = self.kai_entropy_nats_max {
            if !nats_max.is_finite() || nats_max <= 0.0 {
                hanzo_ml::bail!(
                    "TttE2eConfig: kai_entropy_nats_max ({nats_max}) must be finite and > 0.0"
                );
            }
        }
        if !self.kai_low_nll_floor.is_finite() || self.kai_low_nll_floor < 0.0 {
            hanzo_ml::bail!(
                "TttE2eConfig: kai_low_nll_floor ({}) must be finite and >= 0.0",
                self.kai_low_nll_floor
            );
        }
        Ok(())
    }
}

/// Immutable anchor `W_0` shared across snapshots (`O(1)` Arc clone).
#[derive(Debug, Clone, PartialEq)]
struct FastWeightAnchor {
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
}

/// Exact analytic gradients of the `TTT-E2E` objective with respect to `(W1, b1, W2)`.
#[derive(Debug, Clone)]
pub struct TttE2eGradients {
    /// Total objective value (`ce_loss + l2_anchor_loss`).
    pub total_loss: f64,
    /// Pure next-token cross-entropy loss through frozen `lm_head`.
    pub ce_loss: f64,
    /// L2 anchor penalty `0.5 * l2_anchor * ||W_t - W_0||_2^2`.
    pub reg_loss: f64,
    /// Mean predictive Shannon entropy in nats across the chunk.
    pub mean_entropy_nats: f64,
    /// Mean normalized Shannon entropy `H(p) / ln(V)` in `[0.0, 1.0]`.
    pub mean_normalized_entropy: f64,
    /// Gradient w.r.t. `w1` (`[d_model, d_hidden]`, row-major).
    pub grad_w1: Vec<f64>,
    /// Gradient w.r.t. `b1` (`[d_hidden]`).
    pub grad_b1: Vec<f64>,
    /// Gradient w.r.t. `w2` (`[d_hidden, d_model]`, row-major).
    pub grad_w2: Vec<f64>,
}

/// Decision emitted by the unsupervised **Kai aleatoric entropy gate**.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KaiEntropyGateDecision {
    /// Whether the chunk passed the Kai gate and triggered `TTT-E2E` adaptation.
    pub accepted: bool,
    /// Mean base predictive cross-entropy NLL before adaptation.
    pub pre_nll: f64,
    /// Mean base predictive Shannon entropy in nats.
    pub mean_entropy_nats: f64,
    /// Mean base normalized predictive Shannon entropy `H(p) / ln(V)`.
    pub mean_normalized_entropy: f64,
    /// Relative Half-2 NLL reduction when cross-half probing is enabled (`None` otherwise).
    pub cross_half_gen_gain: Option<f64>,
    /// Reason for rejection if `!accepted`.
    pub rejection_reason: Option<String>,
}

/// Summary telemetry returned by [`TttE2eFastWeights::adapt_chunk`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TttE2eAdaptReport {
    /// Unsupervised Kai aleatoric gate outcome.
    pub kai_gate: KaiEntropyGateDecision,
    /// Mean cross-entropy NLL before inner adaptation.
    pub initial_nll: f64,
    /// Mean cross-entropy NLL after inner adaptation (equals `initial_nll` if rejected).
    pub final_nll: f64,
    /// Number of inner gradient steps executed (`0` if Kai gate rejected the chunk).
    pub steps_executed: usize,
    /// L2 parameter delta `||W_after - W_before||_2` (`0.0` exact if rejected).
    pub param_delta_l2: f64,
    /// L2 distance from anchor `||W_after - W_0||_2` after trust-region projection.
    pub anchor_delta_l2: f64,
    /// Number of tokens in the chunk.
    pub chunk_tokens: usize,
}

/// Bit-exact transactional snapshot handle for [`TttE2eFastWeights::rollback`].
#[derive(Debug, Clone, PartialEq)]
pub struct TttE2eSnapshot {
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    m_w1: Vec<f64>,
    m_b1: Vec<f64>,
    m_w2: Vec<f64>,
    v_w1: Vec<f64>,
    v_b1: Vec<f64>,
    v_w2: Vec<f64>,
    opt_step: u32,
    key_protos: Vec<Vec<f64>>,
    has_memory: bool,
    steps_taken: usize,
    tokens_adapted: usize,
    chunks_accepted: usize,
    chunks_rejected_kai: usize,
    /// Deterministic SHA-256 hex digest over exact IEEE-754 bit patterns.
    pub sha256: String,
}

/// Native Zen 8 `TTT-E2E` fast-weight overlay (`W_t`) with exact frozen-`lm_head` analytic
/// gradients, Titans RMS-preconditioned momentum, L2 trust-region projection, Kai aleatoric
/// entropy gate, and bit-exact transactional `snapshot()` / `rollback()`.
#[derive(Debug, Clone)]
pub struct TttE2eFastWeights {
    cfg: TttE2eConfig,
    anchor: Arc<FastWeightAnchor>,
    /// Input projection `[d_model, d_hidden]`, row-major.
    w1: Vec<f64>,
    /// Hidden bias `[d_hidden]`.
    b1: Vec<f64>,
    /// Output projection `[d_hidden, d_model]`, row-major (zero output bias -> exact 0 when inactive).
    w2: Vec<f64>,
    // Titans RMS-preconditioned momentum accumulators
    m_w1: Vec<f64>,
    m_b1: Vec<f64>,
    m_w2: Vec<f64>,
    v_w1: Vec<f64>,
    v_b1: Vec<f64>,
    v_w2: Vec<f64>,
    opt_step: u32,
    /// Optional fixed-size normalized key resonance prototypes `[<= n_key_protos][d_model]`.
    key_protos: Vec<Vec<f64>>,
    has_memory: bool,
    steps_taken: usize,
    tokens_adapted: usize,
    chunks_accepted: usize,
    chunks_rejected_kai: usize,
}

impl TttE2eFastWeights {
    /// Allocate and initialize `TttE2eFastWeights` with deterministic Kaiming-scaled `W_1` and
    /// zero-initialized `W_2` (exact identity step-0 residual `0.0` before any adaptation!).
    pub fn new(cfg: TttE2eConfig) -> Result<Self> {
        cfg.validate()?;
        let mut rng = DetRng::new(cfg.seed);
        let d_m = cfg.d_model;
        let d_h = cfg.d_hidden;
        let std1 = (1.0 / usize_to_f64(d_m)).sqrt() * 0.85;

        let mut w1 = vec![0.0; d_m * d_h];
        for v in &mut w1 {
            *v = rng.next_normal() * std1;
        }
        let b1 = vec![0.0; d_h];
        // Zero-init W2 guarantees exact 0.0 residual before any online TTT-E2E update,
        // preserving bit-exact Zen 7 base model outputs at step 0.
        let w2 = vec![0.0; d_h * d_m];

        let anchor = Arc::new(FastWeightAnchor {
            w1: w1.clone(),
            b1: b1.clone(),
            w2: w2.clone(),
        });

        Ok(Self {
            m_w1: vec![0.0; d_m * d_h],
            m_b1: vec![0.0; d_h],
            m_w2: vec![0.0; d_h * d_m],
            v_w1: vec![0.0; d_m * d_h],
            v_b1: vec![0.0; d_h],
            v_w2: vec![0.0; d_h * d_m],
            opt_step: 0,
            key_protos: Vec::new(),
            has_memory: false,
            steps_taken: 0,
            tokens_adapted: 0,
            chunks_accepted: 0,
            chunks_rejected_kai: 0,
            cfg,
            anchor,
            w1,
            b1,
            w2,
        })
    }

    /// Read-only access to the active [`TttE2eConfig`].
    #[inline]
    pub fn config(&self) -> &TttE2eConfig {
        &self.cfg
    }

    /// Total number of fast-weight parameters (`W1 + b1 + W2`).
    #[inline]
    pub fn param_count(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len()
    }

    /// Exact logical memory footprint in bytes of all fast weights, Titans optimizer
    /// accumulators, immutable anchor `W_0`, and bounded key prototypes (`O(1)` in sequence length).
    #[inline]
    pub fn state_bytes(&self) -> usize {
        let param_elems = self.w1.len() + self.b1.len() + self.w2.len();
        let proto_elems: usize = self.key_protos.iter().map(Vec::len).sum();
        // Live weights + anchor + m + v = 4x param_elems plus key prototypes
        (param_elems * 4 + proto_elems) * std::mem::size_of::<f64>()
    }

    /// Total inner steps executed so far.
    #[inline]
    pub fn steps_taken(&self) -> usize {
        self.steps_taken
    }

    /// Total tokens adapted so far.
    #[inline]
    pub fn tokens_adapted(&self) -> usize {
        self.tokens_adapted
    }

    /// Total chunks accepted / rejected by the Kai gate.
    #[inline]
    pub fn kai_stats(&self) -> (usize, usize) {
        (self.chunks_accepted, self.chunks_rejected_kai)
    }

    /// Read-only slices for inspection/testing (`w1`, `b1`, `w2`).
    #[inline]
    pub fn weights(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.w1, &self.b1, &self.w2)
    }

    /// Mutable slices for low-level verification (e.g. finite-difference gradient checks).
    #[cfg(test)]
    pub(crate) fn weights_mut(&mut self) -> (&mut [f64], &mut [f64], &mut [f64]) {
        (&mut self.w1, &mut self.b1, &mut self.w2)
    }

    /// Reset fast weights and optimizer state back to exact initial anchor `W_0`.
    pub fn reset_to_anchor(&mut self) {
        self.w1.copy_from_slice(&self.anchor.w1);
        self.b1.copy_from_slice(&self.anchor.b1);
        self.w2.copy_from_slice(&self.anchor.w2);
        self.m_w1.fill(0.0);
        self.m_b1.fill(0.0);
        self.m_w2.fill(0.0);
        self.v_w1.fill(0.0);
        self.v_b1.fill(0.0);
        self.v_w2.fill(0.0);
        self.opt_step = 0;
        self.key_protos.clear();
        self.has_memory = false;
        self.steps_taken = 0;
        self.tokens_adapted = 0;
        self.chunks_accepted = 0;
        self.chunks_rejected_kai = 0;
    }

    /// Compute deterministic SHA-256 hex digest over exact IEEE-754 little-endian bit patterns of
    /// all fast weights, Titans optimizer state, key prototypes, and counters.
    pub fn sha256_fingerprint(&self) -> String {
        let mut h = Sha256::new();
        for slice in [
            self.w1.as_slice(),
            self.b1.as_slice(),
            self.w2.as_slice(),
            self.m_w1.as_slice(),
            self.m_b1.as_slice(),
            self.m_w2.as_slice(),
            self.v_w1.as_slice(),
            self.v_b1.as_slice(),
            self.v_w2.as_slice(),
        ] {
            h.update((slice.len() as u64).to_le_bytes());
            for &x in slice {
                h.update(x.to_bits().to_le_bytes());
            }
        }
        h.update((self.key_protos.len() as u64).to_le_bytes());
        for p in &self.key_protos {
            h.update((p.len() as u64).to_le_bytes());
            for &x in p {
                h.update(x.to_bits().to_le_bytes());
            }
        }
        h.update([u8::from(self.has_memory)]);
        h.update(self.opt_step.to_le_bytes());
        h.update((self.steps_taken as u64).to_le_bytes());
        h.update((self.tokens_adapted as u64).to_le_bytes());
        h.update((self.chunks_accepted as u64).to_le_bytes());
        h.update((self.chunks_rejected_kai as u64).to_le_bytes());
        hex::encode(h.finalize())
    }

    /// Capture a bit-exact transactional snapshot for [`Self::rollback`].
    pub fn snapshot(&self) -> TttE2eSnapshot {
        TttE2eSnapshot {
            w1: self.w1.clone(),
            b1: self.b1.clone(),
            w2: self.w2.clone(),
            m_w1: self.m_w1.clone(),
            m_b1: self.m_b1.clone(),
            m_w2: self.m_w2.clone(),
            v_w1: self.v_w1.clone(),
            v_b1: self.v_b1.clone(),
            v_w2: self.v_w2.clone(),
            opt_step: self.opt_step,
            key_protos: self.key_protos.clone(),
            has_memory: self.has_memory,
            steps_taken: self.steps_taken,
            tokens_adapted: self.tokens_adapted,
            chunks_accepted: self.chunks_accepted,
            chunks_rejected_kai: self.chunks_rejected_kai,
            sha256: self.sha256_fingerprint(),
        }
    }

    /// Restore bit-exact state from a previously captured [`TttE2eSnapshot`] (`0.0` drift).
    pub fn rollback(&mut self, snap: &TttE2eSnapshot) -> Result<()> {
        if snap.w1.len() != self.w1.len()
            || snap.b1.len() != self.b1.len()
            || snap.w2.len() != self.w2.len()
        {
            hanzo_ml::bail!("TttE2eFastWeights::rollback: snapshot dimensions mismatch");
        }
        self.w1.copy_from_slice(&snap.w1);
        self.b1.copy_from_slice(&snap.b1);
        self.w2.copy_from_slice(&snap.w2);
        self.m_w1.copy_from_slice(&snap.m_w1);
        self.m_b1.copy_from_slice(&snap.m_b1);
        self.m_w2.copy_from_slice(&snap.m_w2);
        self.v_w1.copy_from_slice(&snap.v_w1);
        self.v_b1.copy_from_slice(&snap.v_b1);
        self.v_w2.copy_from_slice(&snap.v_w2);
        self.opt_step = snap.opt_step;
        self.key_protos = snap.key_protos.clone();
        self.has_memory = snap.has_memory;
        self.steps_taken = snap.steps_taken;
        self.tokens_adapted = snap.tokens_adapted;
        self.chunks_accepted = snap.chunks_accepted;
        self.chunks_rejected_kai = snap.chunks_rejected_kai;
        Ok(())
    }

    /// Exact maximum absolute difference across all weights, optimizer state, and prototypes vs a
    /// snapshot (`0.0` indicates bit-exact identity).
    pub fn max_abs_diff_from_snapshot(&self, snap: &TttE2eSnapshot) -> f64 {
        if self.has_memory != snap.has_memory
            || self.opt_step != snap.opt_step
            || self.steps_taken != snap.steps_taken
            || self.tokens_adapted != snap.tokens_adapted
            || self.chunks_accepted != snap.chunks_accepted
            || self.chunks_rejected_kai != snap.chunks_rejected_kai
            || self.key_protos.len() != snap.key_protos.len()
        {
            return f64::INFINITY;
        }
        let mut max_d = 0.0f64;
        for (a, b) in [
            (self.w1.as_slice(), snap.w1.as_slice()),
            (self.b1.as_slice(), snap.b1.as_slice()),
            (self.w2.as_slice(), snap.w2.as_slice()),
            (self.m_w1.as_slice(), snap.m_w1.as_slice()),
            (self.m_b1.as_slice(), snap.m_b1.as_slice()),
            (self.m_w2.as_slice(), snap.m_w2.as_slice()),
            (self.v_w1.as_slice(), snap.v_w1.as_slice()),
            (self.v_b1.as_slice(), snap.v_b1.as_slice()),
            (self.v_w2.as_slice(), snap.v_w2.as_slice()),
        ] {
            for (&x, &y) in a.iter().zip(b.iter()) {
                max_d = max_d.max((x - y).abs());
            }
        }
        for (pa, pb) in self.key_protos.iter().zip(snap.key_protos.iter()) {
            if pa.len() != pb.len() {
                return f64::INFINITY;
            }
            for (&x, &y) in pa.iter().zip(pb.iter()) {
                max_d = max_d.max((x - y).abs());
            }
        }
        max_d
    }

    /// L2 parameter distance `||W_t - W_0||_2` from the immutable initial anchor `W_0`.
    pub fn delta_l2_from_anchor(&self) -> f64 {
        Self::l2_dist_triplets(
            &self.w1,
            &self.b1,
            &self.w2,
            &self.anchor.w1,
            &self.anchor.b1,
            &self.anchor.w2,
        )
    }

    /// L2 parameter distance `||W_t - snap||_2` from a captured snapshot.
    pub fn delta_l2_from_snapshot(&self, snap: &TttE2eSnapshot) -> f64 {
        Self::l2_dist_triplets(&self.w1, &self.b1, &self.w2, &snap.w1, &snap.b1, &snap.w2)
    }

    fn l2_dist_triplets(
        w1_a: &[f64],
        b1_a: &[f64],
        w2_a: &[f64],
        w1_b: &[f64],
        b1_b: &[f64],
        w2_b: &[f64],
    ) -> f64 {
        let mut sq = 0.0;
        for (&a, &b) in w1_a.iter().zip(w1_b.iter()) {
            let d = a - b;
            sq += d * d;
        }
        for (&a, &b) in b1_a.iter().zip(b1_b.iter()) {
            let d = a - b;
            sq += d * d;
        }
        for (&a, &b) in w2_a.iter().zip(w2_b.iter()) {
            let d = a - b;
            sq += d * d;
        }
        sq.sqrt()
    }

    /// Verify all weights and optimizer buffers are finite (no NaN/Inf).
    pub fn is_all_finite(&self) -> bool {
        self.w1.iter().all(|x| x.is_finite())
            && self.b1.iter().all(|x| x.is_finite())
            && self.w2.iter().all(|x| x.is_finite())
            && self.m_w1.iter().all(|x| x.is_finite())
            && self.m_b1.iter().all(|x| x.is_finite())
            && self.m_w2.iter().all(|x| x.is_finite())
            && self.v_w1.iter().all(|x| x.is_finite())
            && self.v_b1.iter().all(|x| x.is_finite())
            && self.v_w2.iter().all(|x| x.is_finite())
    }

    #[inline]
    fn prepare_query(&self, q: &[f64]) -> Vec<f64> {
        if self.cfg.normalize_inputs {
            normalize_unit(q, NORM_EPS)
        } else {
            q.to_vec()
        }
    }

    #[inline]
    fn query_gate(&self, q_unit: &[f64]) -> f64 {
        if self.cfg.n_key_protos == 0 {
            return 1.0;
        }
        if !self.has_memory || self.key_protos.is_empty() {
            return 0.0;
        }
        let max_sim = self
            .key_protos
            .iter()
            .map(|p| dot_f64(q_unit, p))
            .fold(f64::NEG_INFINITY, f64::max);
        sigmoid(self.cfg.query_gate_beta * (max_sim - self.cfg.query_gate_tau))
    }

    /// Update fixed-size normalized key resonance prototypes via deterministic farthest-first
    /// seeding (bounded by `cfg.n_key_protos`).
    fn refresh_key_prototypes(&mut self, hidden_states: &[Vec<f64>]) {
        if self.cfg.n_key_protos == 0 || hidden_states.is_empty() {
            return;
        }
        let units: Vec<Vec<f64>> = hidden_states
            .iter()
            .map(|h| normalize_unit(h, NORM_EPS))
            .collect();
        let target_m = self.cfg.n_key_protos.min(units.len());
        let mut protos = Vec::with_capacity(target_m);
        protos.push(units[0].clone());
        while protos.len() < target_m {
            let mut best_idx = 0usize;
            let mut lowest_sim = f64::INFINITY;
            for (idx, u) in units.iter().enumerate() {
                let s = protos
                    .iter()
                    .map(|p| dot_f64(u, p))
                    .fold(f64::NEG_INFINITY, f64::max);
                if s < lowest_sim {
                    lowest_sim = s;
                    best_idx = idx;
                }
            }
            protos.push(units[best_idx].clone());
        }
        self.key_protos = protos;
    }

    /// Forward pass through the 2-layer SiLU fast-weight MLP returning `(z, a, raw_out)`.
    fn mlp_forward_raw(&self, q_in: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let d_m = self.cfg.d_model;
        let d_h = self.cfg.d_hidden;
        debug_assert_eq!(q_in.len(), d_m);

        let mut z = self.b1.clone();
        for (i, &qi) in q_in.iter().enumerate() {
            if qi == 0.0 {
                continue;
            }
            let row = &self.w1[i * d_h..(i + 1) * d_h];
            for j in 0..d_h {
                z[j] += qi * row[j];
            }
        }
        let mut a = vec![0.0; d_h];
        for j in 0..d_h {
            a[j] = silu(z[j]);
        }
        let mut out = vec![0.0; d_m];
        for (j, &aj) in a.iter().enumerate() {
            if aj == 0.0 {
                continue;
            }
            let row = &self.w2[j * d_m..(j + 1) * d_m];
            for o in 0..d_m {
                out[o] += aj * row[o];
            }
        }
        (z, a, out)
    }

    /// Compute the fast-weight residual `delta_h = gamma_ttt * g_q * MLP(q_hat)` for a hidden vector.
    pub fn forward_residual(&self, hidden: &[f64]) -> Result<Vec<f64>> {
        if hidden.len() != self.cfg.d_model {
            hanzo_ml::bail!(
                "TttE2eFastWeights::forward_residual: expected hidden len {}, got {}",
                self.cfg.d_model,
                hidden.len()
            );
        }
        let q_in = self.prepare_query(hidden);
        let q_unit = if self.cfg.normalize_inputs {
            &q_in
        } else {
            &normalize_unit(hidden, NORM_EPS)
        };
        let g_q = self.query_gate(q_unit);
        let scale = self.cfg.gamma_ttt * g_q;
        if scale == 0.0 {
            return Ok(vec![0.0; self.cfg.d_model]);
        }
        let (_, _, mut raw) = self.mlp_forward_raw(&q_in);
        for v in &mut raw {
            *v *= scale;
        }
        Ok(raw)
    }

    /// Compute the adapted hidden state `h_eff = h + forward_residual(h)`.
    pub fn apply_residual(&self, hidden: &[f64]) -> Result<Vec<f64>> {
        let mut out = self.forward_residual(hidden)?;
        for (o, &h) in out.iter_mut().zip(hidden.iter()) {
            *o += h;
        }
        Ok(out)
    }

    /// Apply fast-weight residual to a `hanzo_ml::Tensor` of shape `[..., d_model]`, preserving
    /// the caller's device and dtype.
    pub fn forward_residual_tensor(&self, hidden: &Tensor) -> Result<Tensor> {
        let orig_device = hidden.device().clone();
        let orig_dtype = hidden.dtype();
        let dims = hidden.dims().to_vec();
        let d_m = *dims.last().unwrap_or(&0);
        if d_m != self.cfg.d_model {
            hanzo_ml::bail!(
                "TttE2eFastWeights::forward_residual_tensor: last dim {d_m} != d_model {}",
                self.cfg.d_model
            );
        }
        let rows = hidden.elem_count() / d_m;
        let flat = hidden
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .reshape((rows, d_m))?
            .to_vec2::<f32>()?;
        let mut out_f32 = Vec::with_capacity(rows * d_m);
        for row in &flat {
            let row_f64: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
            let res = self.forward_residual(&row_f64)?;
            for v in res {
                out_f32.push(f64_to_f32(v));
            }
        }
        Tensor::from_vec(out_f32, dims, &Device::Cpu)?
            .to_dtype(orig_dtype)?
            .to_device(&orig_device)
    }

    /// Compute exact analytic `TTT-E2E` loss and gradients `(grad_w1, grad_b1, grad_w2)` through
    /// a **frozen** `lm_head` (`lm_head_weight` row-major `[vocab_size, d_model]`, optional
    /// `lm_head_bias` `[vocab_size]`).
    pub fn compute_e2e_loss_and_grad(
        &self,
        hidden_states: &[Vec<f64>],
        targets: &[usize],
        lm_head_weight: &[f64],
        lm_head_bias: Option<&[f64]>,
        vocab_size: usize,
    ) -> Result<TttE2eGradients> {
        let d_m = self.cfg.d_model;
        let d_h = self.cfg.d_hidden;
        if hidden_states.is_empty() || hidden_states.len() != targets.len() {
            hanzo_ml::bail!(
                "TttE2eFastWeights::compute_e2e_loss_and_grad: hidden_states ({}) and targets ({}) must be non-empty and equal length",
                hidden_states.len(),
                targets.len()
            );
        }
        if vocab_size == 0 || lm_head_weight.len() != vocab_size * d_m {
            hanzo_ml::bail!(
                "TttE2eFastWeights::compute_e2e_loss_and_grad: lm_head_weight len ({}) != vocab_size ({vocab_size}) * d_model ({d_m})",
                lm_head_weight.len()
            );
        }
        if let Some(bias) = lm_head_bias {
            if bias.len() != vocab_size {
                hanzo_ml::bail!(
                    "TttE2eFastWeights::compute_e2e_loss_and_grad: lm_head_bias len ({}) != vocab_size ({vocab_size})",
                    bias.len()
                );
            }
        }

        let n = hidden_states.len();
        let inv_n = 1.0 / usize_to_f64(n);
        let log_v = usize_to_f64(vocab_size).ln().max(1e-12);

        let mut grad_w1 = vec![0.0; d_m * d_h];
        let mut grad_b1 = vec![0.0; d_h];
        let mut grad_w2 = vec![0.0; d_h * d_m];
        let mut ce_loss = 0.0;
        let mut entropy_sum = 0.0;

        let mut logits = vec![0.0; vocab_size];
        let mut dh_eff = vec![0.0; d_m];
        let mut d_delta = vec![0.0; d_m];
        let mut da = vec![0.0; d_h];
        let mut dz = vec![0.0; d_h];

        for (idx, (h, &tgt)) in hidden_states.iter().zip(targets.iter()).enumerate() {
            if h.len() != d_m {
                hanzo_ml::bail!(
                    "TttE2eFastWeights::compute_e2e_loss_and_grad: hidden_states[{idx}] len {} != d_model {d_m}",
                    h.len()
                );
            }
            if tgt >= vocab_size {
                hanzo_ml::bail!(
                    "TttE2eFastWeights::compute_e2e_loss_and_grad: target[{idx}] ({tgt}) >= vocab_size ({vocab_size})"
                );
            }

            let q_in = self.prepare_query(h);
            let q_unit = if self.cfg.normalize_inputs {
                q_in.as_slice()
            } else {
                // Only needed if key prototypes are active
                q_in.as_slice()
            };
            let g_q = if self.cfg.n_key_protos > 0 && !self.cfg.normalize_inputs {
                let u = normalize_unit(h, NORM_EPS);
                self.query_gate(&u)
            } else {
                self.query_gate(q_unit)
            };
            let scale = self.cfg.gamma_ttt * g_q;
            let (z, a, raw_delta) = self.mlp_forward_raw(&q_in);

            let mut h_eff = h.clone();
            if scale != 0.0 {
                for o in 0..d_m {
                    h_eff[o] += scale * raw_delta[o];
                }
            }

            // Forward through FROZEN lm_head: logits = W_lm @ h_eff + b_lm
            for v in 0..vocab_size {
                let row = &lm_head_weight[v * d_m..(v + 1) * d_m];
                let mut acc = dot_f64(row, &h_eff);
                if let Some(b) = lm_head_bias {
                    acc += b[v];
                }
                logits[v] = acc;
            }

            let (loss_t, ent_t, dlogits) = softmax_ce_entropy_and_grad(&logits, tgt);
            ce_loss += loss_t * inv_n;
            entropy_sum += ent_t * inv_n;

            if scale == 0.0 {
                continue;
            }

            // Backprop strictly through FROZEN lm_head: dh_eff = W_lm^T @ (dlogits / N)
            dh_eff.fill(0.0);
            for v in 0..vocab_size {
                let dl = dlogits[v] * inv_n;
                if dl == 0.0 {
                    continue;
                }
                let row = &lm_head_weight[v * d_m..(v + 1) * d_m];
                for o in 0..d_m {
                    dh_eff[o] += dl * row[o];
                }
            }

            for o in 0..d_m {
                d_delta[o] = dh_eff[o] * scale;
            }

            // Backprop through raw_delta = a @ W2:
            //   grad_w2[j, o] += a[j] * d_delta[o]
            //   da[j] = sum_o W2[j, o] * d_delta[o]
            for j in 0..d_h {
                let aj = a[j];
                let w2_row = &self.w2[j * d_m..(j + 1) * d_m];
                let gw2_row = &mut grad_w2[j * d_m..(j + 1) * d_m];
                let mut acc_da = 0.0;
                for o in 0..d_m {
                    gw2_row[o] += aj * d_delta[o];
                    acc_da += w2_row[o] * d_delta[o];
                }
                da[j] = acc_da;
            }

            // Backprop through a = silu(z), z = q_in @ W1 + b1
            for j in 0..d_h {
                let dz_j = da[j] * silu_grad(z[j]);
                dz[j] = dz_j;
                grad_b1[j] += dz_j;
            }
            for i in 0..d_m {
                let qi = q_in[i];
                if qi == 0.0 {
                    continue;
                }
                let gw1_row = &mut grad_w1[i * d_h..(i + 1) * d_h];
                for j in 0..d_h {
                    gw1_row[j] += qi * dz[j];
                }
            }
        }

        // L2 anchor regularization toward W_0
        let l2 = self.cfg.l2_anchor;
        let mut reg_loss = 0.0;
        if l2 > 0.0 {
            for i in 0..self.w1.len() {
                let diff = self.w1[i] - self.anchor.w1[i];
                reg_loss += 0.5 * l2 * diff * diff;
                grad_w1[i] += l2 * diff;
            }
            for i in 0..self.b1.len() {
                let diff = self.b1[i] - self.anchor.b1[i];
                reg_loss += 0.5 * l2 * diff * diff;
                grad_b1[i] += l2 * diff;
            }
            for i in 0..self.w2.len() {
                let diff = self.w2[i] - self.anchor.w2[i];
                reg_loss += 0.5 * l2 * diff * diff;
                grad_w2[i] += l2 * diff;
            }
        }

        Ok(TttE2eGradients {
            total_loss: ce_loss + reg_loss,
            ce_loss,
            reg_loss,
            mean_entropy_nats: entropy_sum,
            mean_normalized_entropy: (entropy_sum / log_v).clamp(0.0, 1.0),
            grad_w1,
            grad_b1,
            grad_w2,
        })
    }

    /// Evaluate pure mean next-token cross-entropy NLL and mean predictive Shannon entropy on a
    /// chunk without mutating fast weights.
    pub fn evaluate_chunk_nll_and_entropy(
        &self,
        hidden_states: &[Vec<f64>],
        targets: &[usize],
        lm_head_weight: &[f64],
        lm_head_bias: Option<&[f64]>,
        vocab_size: usize,
    ) -> Result<(f64, f64, f64)> {
        let d_m = self.cfg.d_model;
        if hidden_states.is_empty() || hidden_states.len() != targets.len() {
            hanzo_ml::bail!(
                "TttE2eFastWeights::evaluate_chunk_nll_and_entropy: non-empty equal lengths required"
            );
        }
        if vocab_size == 0 || lm_head_weight.len() != vocab_size * d_m {
            hanzo_ml::bail!(
                "TttE2eFastWeights::evaluate_chunk_nll_and_entropy: invalid lm_head_weight dimensions"
            );
        }

        let inv_n = 1.0 / usize_to_f64(hidden_states.len());
        let log_v = usize_to_f64(vocab_size).ln().max(1e-12);
        let mut nll_sum = 0.0;
        let mut ent_sum = 0.0;
        let mut logits = vec![0.0; vocab_size];

        for (h, &tgt) in hidden_states.iter().zip(targets.iter()) {
            let h_eff = self.apply_residual(h)?;
            for v in 0..vocab_size {
                let row = &lm_head_weight[v * d_m..(v + 1) * d_m];
                let mut acc = dot_f64(row, &h_eff);
                if let Some(b) = lm_head_bias {
                    acc += b[v];
                }
                logits[v] = acc;
            }
            let (loss_t, ent_t, _) = softmax_ce_entropy_and_grad(&logits, tgt);
            nll_sum += loss_t * inv_n;
            ent_sum += ent_t * inv_n;
        }
        Ok((nll_sum, ent_sum, (ent_sum / log_v).clamp(0.0, 1.0)))
    }

    /// Apply one Titans RMS-preconditioned momentum step (or plain RMS/SGD when `titans_momentum == 0`)
    /// with global gradient clipping and L2 trust-region projection around `W_0`.
    fn apply_inner_step(&mut self, grads: &TttE2eGradients, lr: f64) {
        let gnorm_sq = dot_f64(&grads.grad_w1, &grads.grad_w1)
            + dot_f64(&grads.grad_b1, &grads.grad_b1)
            + dot_f64(&grads.grad_w2, &grads.grad_w2);
        let gnorm = gnorm_sq.sqrt();
        if !gnorm.is_finite() {
            return;
        }
        let clip = if self.cfg.grad_clip_norm > 0.0 && gnorm > self.cfg.grad_clip_norm {
            self.cfg.grad_clip_norm / gnorm
        } else {
            1.0
        };

        self.opt_step = self.opt_step.saturating_add(1);
        let step_i32 = i32::try_from(self.opt_step).unwrap_or(i32::MAX);
        let b1 = self.cfg.titans_momentum;
        let bc1 = if b1 > 0.0 {
            1.0 - b1.powi(step_i32)
        } else {
            1.0
        };
        let bc2 = 1.0 - RMS_BETA2.powi(step_i32);

        for i in 0..self.w1.len() {
            let g = grads.grad_w1[i] * clip;
            self.m_w1[i] = b1 * self.m_w1[i] + (1.0 - b1) * g;
            self.v_w1[i] = RMS_BETA2 * self.v_w1[i] + (1.0 - RMS_BETA2) * g * g;
            let mh = self.m_w1[i] / bc1;
            let vh = self.v_w1[i] / bc2;
            self.w1[i] -= lr * mh / (vh.sqrt() + RMS_EPS);
        }
        for i in 0..self.b1.len() {
            let g = grads.grad_b1[i] * clip;
            self.m_b1[i] = b1 * self.m_b1[i] + (1.0 - b1) * g;
            self.v_b1[i] = RMS_BETA2 * self.v_b1[i] + (1.0 - RMS_BETA2) * g * g;
            let mh = self.m_b1[i] / bc1;
            let vh = self.v_b1[i] / bc2;
            self.b1[i] -= lr * mh / (vh.sqrt() + RMS_EPS);
        }
        for i in 0..self.w2.len() {
            let g = grads.grad_w2[i] * clip;
            self.m_w2[i] = b1 * self.m_w2[i] + (1.0 - b1) * g;
            self.v_w2[i] = RMS_BETA2 * self.v_w2[i] + (1.0 - RMS_BETA2) * g * g;
            let mh = self.m_w2[i] / bc1;
            let vh = self.v_w2[i] / bc2;
            self.w2[i] -= lr * mh / (vh.sqrt() + RMS_EPS);
        }

        // L2 trust-region norm bound around anchor W_0
        let cap = self.cfg.trust_region_norm;
        if cap > 0.0 {
            let dist = self.delta_l2_from_anchor();
            if dist > cap && dist.is_finite() {
                let s = cap / dist;
                for i in 0..self.w1.len() {
                    self.w1[i] = self.anchor.w1[i] + (self.w1[i] - self.anchor.w1[i]) * s;
                }
                for i in 0..self.b1.len() {
                    self.b1[i] = self.anchor.b1[i] + (self.b1[i] - self.anchor.b1[i]) * s;
                }
                for i in 0..self.w2.len() {
                    self.w2[i] = self.anchor.w2[i] + (self.w2[i] - self.anchor.w2[i]) * s;
                }
            }
        }
        self.steps_taken += 1;
    }

    fn run_inner_loop(
        &mut self,
        hidden_states: &[Vec<f64>],
        targets: &[usize],
        lm_head_weight: &[f64],
        lm_head_bias: Option<&[f64]>,
        vocab_size: usize,
        steps: usize,
    ) -> Result<(f64, f64)> {
        self.refresh_key_prototypes(hidden_states);
        self.has_memory = true;
        // Reset per-chunk optimizer momentum/RMS accumulators for clean K-step adaptation.
        self.m_w1.fill(0.0);
        self.m_b1.fill(0.0);
        self.m_w2.fill(0.0);
        self.v_w1.fill(0.0);
        self.v_b1.fill(0.0);
        self.v_w2.fill(0.0);
        self.opt_step = 0;

        let mut initial_nll = 0.0;
        for step in 0..steps {
            let grads = self.compute_e2e_loss_and_grad(
                hidden_states,
                targets,
                lm_head_weight,
                lm_head_bias,
                vocab_size,
            )?;
            if step == 0 {
                initial_nll = grads.ce_loss;
            }
            let lr = self.cfg.eta_for_step(step);
            self.apply_inner_step(&grads, lr);
        }
        let (final_nll, _, _) = self.evaluate_chunk_nll_and_entropy(
            hidden_states,
            targets,
            lm_head_weight,
            lm_head_bias,
            vocab_size,
        )?;
        Ok((initial_nll, final_nll))
    }

    /// Adapt fast weights `W_t` online on a chunk of `(hidden_states, targets)` through a frozen
    /// `lm_head`, guarded by the unsupervised **Kai aleatoric entropy gate**.
    ///
    /// If the Kai gate rejects the chunk (high aleatoric entropy, already-low NLL, or failed
    /// cross-half generalization probe), fast weights are guaranteed untouched / bit-exact
    /// rolled back with `param_delta_l2 == 0.0`.
    pub fn adapt_chunk(
        &mut self,
        hidden_states: &[Vec<f64>],
        targets: &[usize],
        lm_head_weight: &[f64],
        lm_head_bias: Option<&[f64]>,
        vocab_size: usize,
    ) -> Result<TttE2eAdaptReport> {
        let pre_snap = self.snapshot();
        let (pre_nll, mean_ent_nats, mean_norm_ent) = self.evaluate_chunk_nll_and_entropy(
            hidden_states,
            targets,
            lm_head_weight,
            lm_head_bias,
            vocab_size,
        )?;

        // Stage 1a: Low-NLL short-circuit (already known -> 0.0 delta)
        if pre_nll < self.cfg.kai_low_nll_floor {
            self.chunks_rejected_kai += 1;
            return Ok(TttE2eAdaptReport {
                kai_gate: KaiEntropyGateDecision {
                    accepted: false,
                    pre_nll,
                    mean_entropy_nats: mean_ent_nats,
                    mean_normalized_entropy: mean_norm_ent,
                    cross_half_gen_gain: None,
                    rejection_reason: Some("kai_low_nll_short_circuit".to_string()),
                },
                initial_nll: pre_nll,
                final_nll: pre_nll,
                steps_executed: 0,
                param_delta_l2: 0.0,
                anchor_delta_l2: self.delta_l2_from_anchor(),
                chunk_tokens: hidden_states.len(),
            });
        }

        // Stage 1b: Kai aleatoric entropy ceiling (normalized & optional nats ceiling)
        let nats_exceeded = self
            .cfg
            .kai_entropy_nats_max
            .is_some_and(|max_nats| mean_ent_nats > max_nats);
        if mean_norm_ent > self.cfg.kai_entropy_threshold || nats_exceeded {
            self.chunks_rejected_kai += 1;
            return Ok(TttE2eAdaptReport {
                kai_gate: KaiEntropyGateDecision {
                    accepted: false,
                    pre_nll,
                    mean_entropy_nats: mean_ent_nats,
                    mean_normalized_entropy: mean_norm_ent,
                    cross_half_gen_gain: None,
                    rejection_reason: Some("kai_aleatoric_entropy_rejected".to_string()),
                },
                initial_nll: pre_nll,
                final_nll: pre_nll,
                steps_executed: 0,
                param_delta_l2: 0.0,
                anchor_delta_l2: self.delta_l2_from_anchor(),
                chunk_tokens: hidden_states.len(),
            });
        }

        // Stage 2 (optional): Unsupervised transactional cross-half generalization probe
        let mut cross_half_gain = None;
        if self.cfg.kai_cross_half_probe && hidden_states.len() >= 4 {
            let mid = hidden_states.len() / 2;
            let (h1, h2) = hidden_states.split_at(mid);
            let (t1, t2) = targets.split_at(mid);
            let (h2_nll_before, _, _) = self.evaluate_chunk_nll_and_entropy(
                h2,
                t2,
                lm_head_weight,
                lm_head_bias,
                vocab_size,
            )?;
            let probe_steps = self.cfg.kai_probe_steps.max(1);
            let _ = self.run_inner_loop(
                h1,
                t1,
                lm_head_weight,
                lm_head_bias,
                vocab_size,
                probe_steps,
            )?;
            let (h2_nll_after, _, _) = self.evaluate_chunk_nll_and_entropy(
                h2,
                t2,
                lm_head_weight,
                lm_head_bias,
                vocab_size,
            )?;
            // Transactional rollback restores bit-exact pre-probe weights regardless of verdict.
            self.rollback(&pre_snap)?;
            let gain = (h2_nll_before - h2_nll_after) / (h2_nll_before + 1e-6);
            cross_half_gain = Some(gain);
            if gain < self.cfg.kai_gen_gain_threshold {
                self.chunks_rejected_kai += 1;
                return Ok(TttE2eAdaptReport {
                    kai_gate: KaiEntropyGateDecision {
                        accepted: false,
                        pre_nll,
                        mean_entropy_nats: mean_ent_nats,
                        mean_normalized_entropy: mean_norm_ent,
                        cross_half_gen_gain: cross_half_gain,
                        rejection_reason: Some("kai_cross_half_probe_rejected".to_string()),
                    },
                    initial_nll: pre_nll,
                    final_nll: pre_nll,
                    steps_executed: 0,
                    param_delta_l2: 0.0,
                    anchor_delta_l2: self.delta_l2_from_anchor(),
                    chunk_tokens: hidden_states.len(),
                });
            }
        }

        // Accepted! Run full K-step TTT-E2E inner loop through frozen lm_head.
        let steps = self.cfg.inner_steps;
        let (initial_nll, final_nll) = self.run_inner_loop(
            hidden_states,
            targets,
            lm_head_weight,
            lm_head_bias,
            vocab_size,
            steps,
        )?;
        // Fail-closed NaN/Inf guard: rollback bit-exact if any weight became non-finite.
        if !self.is_all_finite() {
            self.rollback(&pre_snap)?;
            self.chunks_rejected_kai += 1;
            return Ok(TttE2eAdaptReport {
                kai_gate: KaiEntropyGateDecision {
                    accepted: false,
                    pre_nll,
                    mean_entropy_nats: mean_ent_nats,
                    mean_normalized_entropy: mean_norm_ent,
                    cross_half_gen_gain: cross_half_gain,
                    rejection_reason: Some("non_finite_guard_rollback".to_string()),
                },
                initial_nll: pre_nll,
                final_nll: pre_nll,
                steps_executed: 0,
                param_delta_l2: 0.0,
                anchor_delta_l2: self.delta_l2_from_anchor(),
                chunk_tokens: hidden_states.len(),
            });
        }

        self.tokens_adapted += hidden_states.len();
        self.chunks_accepted += 1;
        let param_delta_l2 = self.delta_l2_from_snapshot(&pre_snap);

        Ok(TttE2eAdaptReport {
            kai_gate: KaiEntropyGateDecision {
                accepted: true,
                pre_nll,
                mean_entropy_nats: mean_ent_nats,
                mean_normalized_entropy: mean_norm_ent,
                cross_half_gen_gain: cross_half_gain,
                rejection_reason: None,
            },
            initial_nll,
            final_nll,
            steps_executed: steps,
            param_delta_l2,
            anchor_delta_l2: self.delta_l2_from_anchor(),
            chunk_tokens: hidden_states.len(),
        })
    }

    /// Convenience `hanzo_ml::Tensor` adapter for [`Self::adapt_chunk`].
    /// `hidden_states`: `[N, d_model]`, `lm_head_weight`: `[V, d_model]` (frozen).
    pub fn adapt_chunk_tensors(
        &mut self,
        hidden_states: &Tensor,
        targets: &[usize],
        lm_head_weight: &Tensor,
        lm_head_bias: Option<&Tensor>,
    ) -> Result<TttE2eAdaptReport> {
        let (n, d_m) = hidden_states.dims2()?;
        let (vocab_size, lm_d) = lm_head_weight.dims2()?;
        if d_m != self.cfg.d_model || lm_d != self.cfg.d_model {
            hanzo_ml::bail!(
                "TttE2eFastWeights::adapt_chunk_tensors: dim mismatch (hidden {d_m}, lm_head {lm_d}, cfg {})",
                self.cfg.d_model
            );
        }
        if n != targets.len() {
            hanzo_ml::bail!(
                "TttE2eFastWeights::adapt_chunk_tensors: hidden rows ({n}) != targets ({})",
                targets.len()
            );
        }
        let h_rows = hidden_states
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;
        let h_f64: Vec<Vec<f64>> = h_rows
            .into_iter()
            .map(|r| r.into_iter().map(f64::from).collect())
            .collect();
        let w_flat: Vec<f64> = lm_head_weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect();
        let b_flat: Option<Vec<f64>> = match lm_head_bias {
            Some(b) => Some(
                b.to_device(&Device::Cpu)?
                    .to_dtype(DType::F32)?
                    .flatten_all()?
                    .to_vec1::<f32>()?
                    .into_iter()
                    .map(f64::from)
                    .collect(),
            ),
            None => None,
        };
        self.adapt_chunk(&h_f64, targets, &w_flat, b_flat.as_deref(), vocab_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sha256_f64_slice(data: &[f64]) -> String {
        let mut h = Sha256::new();
        for &x in data {
            h.update(x.to_bits().to_le_bytes());
        }
        hex::encode(h.finalize())
    }

    fn make_frozen_lm_head(vocab: usize, d_model: usize, seed: u64) -> Vec<f64> {
        let mut rng = DetRng::new(seed);
        let scale = (1.0 / usize_to_f64(d_model)).sqrt() * 1.25;
        let mut w = vec![0.0; vocab * d_model];
        for v in &mut w {
            *v = rng.next_normal() * scale;
        }
        w
    }

    fn argmax(slice: &[f64]) -> usize {
        slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    #[test]
    fn ttt_e2e_analytic_vs_finite_difference_gradients_under_1e_5() -> Result<()> {
        let d_model = 12;
        let d_hidden = 8;
        let vocab = 16;
        let cfg = TttE2eConfig {
            d_model,
            d_hidden,
            gamma_ttt: 1.35,
            l2_anchor: 2.5e-2,
            normalize_inputs: true,
            n_key_protos: 0,
            seed: 42,
            ..TttE2eConfig::default()
        };
        let mut fw = TttE2eFastWeights::new(cfg)?;
        // Perturb W1, b1, W2 away from W_0 so both CE and L2 anchor gradients are non-trivial.
        let mut rng = DetRng::new(1337);
        {
            let (w1, b1, w2) = fw.weights_mut();
            for v in w1.iter_mut() {
                *v += rng.next_normal() * 0.2;
            }
            for v in b1.iter_mut() {
                *v += rng.next_normal() * 0.25;
            }
            for v in w2.iter_mut() {
                *v += rng.next_normal() * 0.2;
            }
        }

        let lm_w = make_frozen_lm_head(vocab, d_model, 99);
        let lm_b: Vec<f64> = (0..vocab).map(|_| rng.next_normal() * 0.3).collect();
        let hidden_states: Vec<Vec<f64>> = (0..4)
            .map(|_| (0..d_model).map(|_| rng.next_normal()).collect())
            .collect();
        let targets = vec![2usize, 7, 13, 5];

        let analytic =
            fw.compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?;

        let eps = 1e-6;
        let mut max_abs_err = 0.0f64;

        // Check every single entry of W1, b1, and W2 against central finite differences!
        for i in 0..fw.w1.len() {
            let orig = fw.w1[i];
            fw.w1[i] = orig + eps;
            let lp = fw
                .compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?
                .total_loss;
            fw.w1[i] = orig - eps;
            let lm = fw
                .compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?
                .total_loss;
            fw.w1[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            max_abs_err = max_abs_err.max((fd - analytic.grad_w1[i]).abs());
        }

        for i in 0..fw.b1.len() {
            let orig = fw.b1[i];
            fw.b1[i] = orig + eps;
            let lp = fw
                .compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?
                .total_loss;
            fw.b1[i] = orig - eps;
            let lm = fw
                .compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?
                .total_loss;
            fw.b1[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            max_abs_err = max_abs_err.max((fd - analytic.grad_b1[i]).abs());
        }

        for i in 0..fw.w2.len() {
            let orig = fw.w2[i];
            fw.w2[i] = orig + eps;
            let lp = fw
                .compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?
                .total_loss;
            fw.w2[i] = orig - eps;
            let lm = fw
                .compute_e2e_loss_and_grad(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?
                .total_loss;
            fw.w2[i] = orig;
            let fd = (lp - lm) / (2.0 * eps);
            max_abs_err = max_abs_err.max((fd - analytic.grad_w2[i]).abs());
        }

        assert!(
            max_abs_err < 1e-5,
            "analytic vs finite-difference max abs error {max_abs_err:.3e} >= 1e-5"
        );
        Ok(())
    }

    #[test]
    fn ttt_e2e_verbatim_recall_nll_collapse_zero_base_drift() -> Result<()> {
        let d_model = 32;
        let d_hidden = 32;
        let vocab = 64;
        let cfg = TttE2eConfig {
            d_model,
            d_hidden,
            inner_steps: 20,
            eta_schedule: vec![
                0.25, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05,
                0.045, 0.04, 0.035, 0.03, 0.025, 0.02, 0.015,
            ],
            gamma_ttt: 1.5,
            titans_momentum: 0.65,
            l2_anchor: 1e-4,
            trust_region_norm: 80.0,
            kai_entropy_threshold: 0.85,
            kai_low_nll_floor: 0.05,
            kai_cross_half_probe: false,
            n_key_protos: 0,
            seed: 2026,
            ..TttE2eConfig::default()
        };
        let mut fw = TttE2eFastWeights::new(cfg)?;
        let lm_w = make_frozen_lm_head(vocab, d_model, 777);
        // Frozen base prior strongly favors token 0 ("UNKNOWN") -> low base entropy, high NLL
        // on unseen structured facts!
        let mut lm_b = vec![0.0; vocab];
        lm_b[0] = 6.0;
        let lm_w_sha_before = sha256_f64_slice(&lm_w);
        let lm_b_sha_before = sha256_f64_slice(&lm_b);

        // 6 distinct unseen key-value facts with orthogonal unit hidden keys
        let n_facts = 6;
        let mut hidden_states = Vec::with_capacity(n_facts);
        let targets = vec![11usize, 19, 27, 35, 43, 59];
        for k in 0..n_facts {
            let mut h = vec![0.0; d_model];
            h[k * 4] = 1.0;
            h[k * 4 + 1] = 0.5;
            hidden_states.push(normalize_unit(&h, NORM_EPS));
        }

        // Verify step-0 identity residual == exact 0.0
        for h in &hidden_states {
            let res = fw.forward_residual(h)?;
            assert!(res.iter().all(|&x| x == 0.0));
        }

        let report = fw.adapt_chunk(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?;
        assert!(
            report.kai_gate.accepted,
            "unseen facts should pass Kai gate"
        );
        assert_eq!(report.steps_executed, 20);
        assert!(
            report.initial_nll > 4.0,
            "expected high initial NLL, got {}",
            report.initial_nll
        );
        let reduction = (report.initial_nll - report.final_nll) / report.initial_nll;
        assert!(
            reduction > 0.90,
            "expected > 90% NLL collapse, got {:.2}% ({:.4} -> {:.4})",
            reduction * 100.0,
            report.initial_nll,
            report.final_nll
        );
        assert!(report.anchor_delta_l2 <= 80.0 + 1e-9);

        // Verify 100% exact argmax verbatim recall across all 6 unseen facts
        for (h, &tgt) in hidden_states.iter().zip(targets.iter()) {
            let h_eff = fw.apply_residual(h)?;
            let mut logits = vec![0.0; vocab];
            for v in 0..vocab {
                logits[v] = dot_f64(&lm_w[v * d_model..(v + 1) * d_model], &h_eff) + lm_b[v];
            }
            assert_eq!(argmax(&logits), tgt, "exact verbatim recall mismatch");
        }

        // Verify exact 0.0 frozen-base drift
        assert_eq!(sha256_f64_slice(&lm_w), lm_w_sha_before);
        assert_eq!(sha256_f64_slice(&lm_b), lm_b_sha_before);
        Ok(())
    }

    #[test]
    fn ttt_e2e_kai_aleatoric_entropy_gate_rejects_noise_zero_delta() -> Result<()> {
        let d_model = 24;
        let d_hidden = 16;
        let vocab = 64;
        let cfg = TttE2eConfig {
            d_model,
            d_hidden,
            inner_steps: 12,
            kai_entropy_threshold: 0.85,
            kai_low_nll_floor: 0.05,
            seed: 101,
            ..TttE2eConfig::default()
        };
        let mut fw = TttE2eFastWeights::new(cfg)?;
        let pre_snap = fw.snapshot();

        // Near-zero lm_head produces near-uniform flat distribution => high aleatoric entropy (~1.0)
        let lm_w: Vec<f64> = make_frozen_lm_head(vocab, d_model, 555)
            .into_iter()
            .map(|v| v * 0.02)
            .collect();
        let mut rng = DetRng::new(909);
        let hidden_states: Vec<Vec<f64>> = (0..6)
            .map(|_| (0..d_model).map(|_| rng.next_normal()).collect())
            .collect();
        let targets = vec![3usize, 17, 29, 41, 53, 61];

        let report = fw.adapt_chunk(&hidden_states, &targets, &lm_w, None, vocab)?;
        assert!(
            !report.kai_gate.accepted,
            "high-entropy aleatoric noise must be rejected (norm_ent={:.4})",
            report.kai_gate.mean_normalized_entropy
        );
        assert!(report.kai_gate.mean_normalized_entropy > 0.85);
        assert_eq!(report.steps_executed, 0);
        assert_eq!(report.param_delta_l2, 0.0);
        assert_eq!(
            fw.max_abs_diff_from_snapshot(&pre_snap),
            f64::INFINITY, // counters incremented chunks_rejected_kai
        );
        // Weight delta itself must be exact 0.0!
        assert_eq!(fw.delta_l2_from_snapshot(&pre_snap), 0.0);
        assert_eq!(fw.weights().0, pre_snap.w1.as_slice());
        assert_eq!(fw.weights().1, pre_snap.b1.as_slice());
        assert_eq!(fw.weights().2, pre_snap.w2.as_slice());
        Ok(())
    }

    #[test]
    fn ttt_e2e_snapshot_rollback_bit_exact_zero_drift() -> Result<()> {
        let d_model = 16;
        let d_hidden = 16;
        let vocab = 32;
        let cfg = TttE2eConfig {
            d_model,
            d_hidden,
            inner_steps: 8,
            kai_entropy_threshold: 0.90,
            seed: 7,
            ..TttE2eConfig::default()
        };
        let mut fw = TttE2eFastWeights::new(cfg)?;
        let lm_w = make_frozen_lm_head(vocab, d_model, 321);
        let mut lm_b = vec![0.0; vocab];
        lm_b[0] = 5.0;

        let mut h1 = vec![0.0; d_model];
        h1[0] = 1.0;
        let mut h2 = vec![0.0; d_model];
        h2[4] = 1.0;

        let snap0 = fw.snapshot();
        let res0_before = fw.forward_residual(&h1)?;

        let r1 = fw.adapt_chunk(&[h1.clone()], &[9], &lm_w, Some(&lm_b), vocab)?;
        assert!(r1.kai_gate.accepted);
        assert!(r1.param_delta_l2 > 0.0);
        let snap1 = fw.snapshot();
        assert_ne!(snap1.sha256, snap0.sha256);
        let res1_before = fw.forward_residual(&h1)?;

        let r2 = fw.adapt_chunk(&[h2.clone()], &[15], &lm_w, Some(&lm_b), vocab)?;
        assert!(r2.kai_gate.accepted);
        assert_ne!(fw.sha256_fingerprint(), snap1.sha256);

        // Rollback to snap1 -> bit-exact 0.0 drift
        fw.rollback(&snap1)?;
        assert_eq!(fw.max_abs_diff_from_snapshot(&snap1), 0.0);
        assert_eq!(fw.sha256_fingerprint(), snap1.sha256);
        assert_eq!(fw.forward_residual(&h1)?, res1_before);

        // Rollback to snap0 -> bit-exact 0.0 drift
        fw.rollback(&snap0)?;
        assert_eq!(fw.max_abs_diff_from_snapshot(&snap0), 0.0);
        assert_eq!(fw.sha256_fingerprint(), snap0.sha256);
        assert_eq!(fw.forward_residual(&h1)?, res0_before);
        Ok(())
    }

    #[test]
    fn ttt_e2e_trust_region_bound_and_tensor_bridge() -> Result<()> {
        let d_model = 16;
        let d_hidden = 12;
        let vocab = 24;
        let trust_cap = 0.75;
        let cfg = TttE2eConfig {
            d_model,
            d_hidden,
            inner_steps: 10,
            eta_schedule: vec![0.8; 10],
            trust_region_norm: trust_cap,
            kai_entropy_threshold: 0.90,
            seed: 19,
            ..TttE2eConfig::default()
        };
        let mut fw = TttE2eFastWeights::new(cfg)?;
        let lm_w_vec = make_frozen_lm_head(vocab, d_model, 888);
        let mut lm_b_vec = vec![0.0; vocab];
        lm_b_vec[0] = 5.5;

        let h_tensor = Tensor::from_vec(
            (0..2 * d_model)
                .map(|i| {
                    if i % d_model == (i / d_model) * 3 {
                        1.0f32
                    } else {
                        0.0f32
                    }
                })
                .collect::<Vec<_>>(),
            (2, d_model),
            &Device::Cpu,
        )?;
        let lm_w_tensor = Tensor::from_vec(
            lm_w_vec.iter().map(|&v| f64_to_f32(v)).collect(),
            (vocab, d_model),
            &Device::Cpu,
        )?;
        let lm_b_tensor = Tensor::from_vec(
            lm_b_vec.iter().map(|&v| f64_to_f32(v)).collect(),
            (vocab,),
            &Device::Cpu,
        )?;

        let report =
            fw.adapt_chunk_tensors(&h_tensor, &[5, 11], &lm_w_tensor, Some(&lm_b_tensor))?;
        assert!(report.kai_gate.accepted);
        assert!(
            fw.delta_l2_from_anchor() <= trust_cap + 1e-9,
            "trust region violated: {} > {trust_cap}",
            fw.delta_l2_from_anchor()
        );
        let res_tensor = fw.forward_residual_tensor(&h_tensor)?;
        assert_eq!(res_tensor.dims(), &[2, d_model]);
        Ok(())
    }

    #[test]
    fn ttt_e2e_kai_cross_half_probe_rejects_unstructured_noise_zero_delta() -> Result<()> {
        let d_model = 16;
        let d_hidden = 16;
        let vocab = 32;
        let cfg = TttE2eConfig {
            d_model,
            d_hidden,
            inner_steps: 10,
            kai_entropy_threshold: 0.95,
            kai_cross_half_probe: true,
            kai_gen_gain_threshold: 0.35,
            kai_probe_steps: 4,
            seed: 314,
            ..TttE2eConfig::default()
        };
        let mut fw = TttE2eFastWeights::new(cfg)?;
        let pre_snap = fw.snapshot();
        let lm_w = make_frozen_lm_head(vocab, d_model, 616);
        let mut lm_b = vec![0.0; vocab];
        lm_b[0] = 5.0;

        // Disjoint orthogonal halves with unrelated random targets -> Half 1 adaptation
        // cannot generalize to Half 2, so Kai cross-half probe must reject with 0.0 weight delta!
        let mut hidden_states = Vec::with_capacity(4);
        for k in 0..4 {
            let mut h = vec![0.0; d_model];
            h[k * 4] = 1.0;
            hidden_states.push(h);
        }
        let targets = vec![5usize, 12, 21, 29];

        let report = fw.adapt_chunk(&hidden_states, &targets, &lm_w, Some(&lm_b), vocab)?;
        assert!(
            !report.kai_gate.accepted,
            "unstructured cross-half noise must be rejected (gain={:?})",
            report.kai_gate.cross_half_gen_gain
        );
        assert_eq!(report.steps_executed, 0);
        assert_eq!(report.param_delta_l2, 0.0);
        assert_eq!(fw.delta_l2_from_snapshot(&pre_snap), 0.0);
        assert_eq!(fw.weights().0, pre_snap.w1.as_slice());
        assert_eq!(fw.weights().1, pre_snap.b1.as_slice());
        assert_eq!(fw.weights().2, pre_snap.w2.as_slice());
        Ok(())
    }
}
