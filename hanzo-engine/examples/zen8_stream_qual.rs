//! Production Pure-Rust **Zen 8 `1M -> 100M` Bounded-Memory Streaming Qualification Harness**.
//!
//! Uses the real `hanzo_engine::zen8::{DeltaProductState, DeltaProductConfig, TttE2eFastWeights,
//! TttE2eConfig}` production types directly on CPU with **zero GPU/LLM calls** and **O(1) bounded
//! state memory**, producing a deterministic cryptographic SHA-256 JSON receipt measuring:
//!
//! 1. **Honest Multi-Needle Capacity Curve (`1, 4, 8, 16, 32` needles)**:
//!    Measures associative recall accuracy and cosine similarity vs needle density inside a fixed
//!    rank-`d_k` `DeltaProductState`, explicitly exposing the bounded-memory capacity bottleneck
//!    and information loss past `N > d_k` compared to lossless `O(T)` KV caches.
//! 2. **Long-Horizon Bounded-Memory Streaming (`1M -> 10M -> 100M` configurable via `--steps`)**:
//!    Streams `--steps` tokens continuously through `DeltaProductState::step_slices` with periodic
//!    `TttE2eFastWeights::adapt_chunk` checkpoints (epistemic accept + Kai aleatoric noise reject +
//!    bit-exact transactional rollback verification), recording throughput (`tokens/s`, `us/step`,
//!    `p50_us`, `p99_us`), live OS Peak RSS, constant `O(1)` state bytes, and spectral stability
//!    (`max_head_frob_norm`, `0` NaN/Inf).
//! 3. **Cryptographic SHA-256 Receipt**:
//!    Emits canonical JSON with `receipt_sha256`, `final_deltaproduct_sha256`, and
//!    `final_ttt_e2e_sha256` to stdout and optional `--out-json`.

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::Parser;
use hanzo_engine::zen8::{
    DeltaProductConfig, DeltaProductState, DeltaProductWrite, TttE2eConfig, TttE2eFastWeights,
};
use serde::Serialize;
use sha2::{Digest, Sha256};

#[derive(Debug, Parser)]
#[command(
    name = "zen8_stream_qual",
    about = "Pure-Rust Zen 8 1M -> 100M bounded-memory streaming qualification harness"
)]
struct Args {
    /// Total streamed token steps (e.g. 1000000, 10000000, 100000000).
    #[arg(long, default_value_t = 1_000_000)]
    steps: usize,

    /// Number of GDN DeltaProduct recurrent value heads.
    #[arg(long, default_value_t = 2)]
    heads: usize,

    /// Per-head key dimension d_k (defines orthogonal associative capacity per head).
    #[arg(long, default_value_t = 16)]
    dk: usize,

    /// Per-head value dimension d_v.
    #[arg(long, default_value_t = 16)]
    dv: usize,

    /// DeltaProduct Householder composition rank k (default 2).
    #[arg(long, default_value_t = 2)]
    rank_k: usize,

    /// Per-step scalar decay alpha in (0, 1.0] for the streaming pass.
    #[arg(long, default_value_t = 0.9995)]
    alpha: f64,

    /// Distractor horizon length per density point in the multi-needle capacity sweep.
    #[arg(long, default_value_t = 4_096)]
    needle_horizon: usize,

    /// TTT-E2E fast-weight d_model used at periodic online adaptation checkpoints.
    #[arg(long, default_value_t = 32)]
    ttt_d_model: usize,

    /// TTT-E2E fast-weight bottleneck d_hidden.
    #[arg(long, default_value_t = 16)]
    ttt_d_hidden: usize,

    /// Number of periodic TTT-E2E + transactional rollback checkpoints during the stream.
    #[arg(long, default_value_t = 10)]
    ttt_checkpoints: usize,

    /// Deterministic PRNG seed.
    #[arg(long, default_value_t = 0x5A65_6E38_0000_0001)]
    seed: u64,

    /// Optional output file path for the signed SHA-256 JSON receipt.
    #[arg(long)]
    out_json: Option<PathBuf>,
}

/// Deterministic SplitMix64 PRNG (zero external RNG state variance across platforms).
struct DetRng(u64);

impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn next_signed(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    }

    fn unit_vec(&mut self, dim: usize) -> Vec<f64> {
        let mut v = vec![0.0; dim];
        let mut sq = 0.0;
        for x in &mut v {
            let r = self.next_signed();
            *x = r;
            sq += r * r;
        }
        let inv = 1.0 / sq.sqrt().max(1e-12);
        for x in &mut v {
            *x *= inv;
        }
        v
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

#[inline]
fn cosine_sim(a: &[f64], b: &[f64]) -> f64 {
    let na = dot(a, a).sqrt();
    let nb = dot(b, b).sqrt();
    if na <= 1e-12 || nb <= 1e-12 {
        return 0.0;
    }
    dot(a, b) / (na * nb)
}

/// Query OS Peak Resident Set Size (RSS) in bytes via `libc::getrusage(RUSAGE_SELF)`.
/// On macOS/BSD `ru_maxrss` is reported in bytes; on Linux it is reported in KiB.
fn process_peak_rss_bytes() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            let raw = usage.ru_maxrss.max(0) as u64;
            #[cfg(target_os = "macos")]
            {
                raw
            }
            #[cfg(not(target_os = "macos"))]
            {
                raw.saturating_mul(1024)
            }
        } else {
            0
        }
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let idx = ((sorted.len() - 1) as f64 * p.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Build `count` deterministic keys in `R^{dim}`:
/// - Indices `0..dim` use exact orthonormal Hadamard/basis-rotated axes so up to `dim` needles
///   span `R^{dim}` orthogonally.
/// - Indices `>= dim` are random unit vectors that necessarily alias the `dim`-dimensional state,
///   honestly measuring rank-`d_k` bounded-memory capacity saturation!
fn build_needle_keys(count: usize, dim: usize, rng: &mut DetRng) -> Vec<Vec<f64>> {
    // Generate a deterministic orthogonal basis of R^{dim} via Modified Gram-Schmidt
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(dim);
    for axis in 0..dim {
        let mut v = rng.unit_vec(dim);
        for prev in &basis {
            let proj = dot(&v, prev);
            for i in 0..dim {
                v[i] -= proj * prev[i];
            }
        }
        let n = dot(&v, &v).sqrt();
        if n > 1e-6 {
            for x in &mut v {
                *x /= n;
            }
            basis.push(v);
        } else {
            let mut e = vec![0.0; dim];
            e[axis] = 1.0;
            basis.push(e);
        }
    }

    let mut keys = Vec::with_capacity(count);
    for i in 0..count {
        if i < basis.len() {
            keys.push(basis[i].clone());
        } else {
            // Over-capacity keys inevitably interfere inside rank-d_k linear state
            keys.push(rng.unit_vec(dim));
        }
    }
    keys
}

#[derive(Debug, Serialize)]
struct NeedleDensityPoint {
    needle_count: usize,
    state_rank_capacity_dk: usize,
    over_capacity: bool,
    horizon_tokens: usize,
    recalled_top1: usize,
    recall_accuracy: f64,
    mean_cosine_similarity: f64,
    zen8_state_bytes: usize,
    lossless_kv_fp16_bytes: usize,
    compression_ratio_vs_kv: f64,
    capacity_note: String,
}

#[derive(Debug, Serialize)]
struct StreamMilestone {
    step: usize,
    elapsed_secs: f64,
    cumulative_tokens_per_sec: f64,
    mean_us_per_step: f64,
    sampled_p50_us: f64,
    sampled_p99_us: f64,
    max_head_frob_norm: f64,
    cumulative_norm_clamps: u64,
    nan_or_inf_count: u64,
    deltaproduct_state_bytes: usize,
    ttt_e2e_state_bytes: usize,
    total_zen8_state_bytes: usize,
    process_peak_rss_bytes: u64,
}

#[derive(Debug, Serialize)]
struct TttCheckpointSummary {
    checkpoints_run: usize,
    epistemic_chunks_accepted: usize,
    aleatoric_chunks_rejected: usize,
    aleatoric_max_param_delta_l2: f64,
    mean_epistemic_initial_nll: f64,
    mean_epistemic_final_nll: f64,
    transactional_rollback_max_drift: f64,
    all_weights_finite: bool,
}

#[derive(Debug, Serialize)]
struct LongHorizonRetention {
    early_needle_step: usize,
    early_needle_age_tokens: usize,
    early_needle_cosine: f64,
    early_needle_top1_hit: bool,
    recent_needle_step: usize,
    recent_needle_age_tokens: usize,
    recent_needle_cosine: f64,
    recent_needle_top1_hit: bool,
    honesty_statement: String,
}

#[derive(Debug, Serialize)]
struct QualificationReceiptBody {
    schema_version: String,
    harness: String,
    seed: u64,
    config: ReceiptConfig,
    multi_needle_capacity_curve: Vec<NeedleDensityPoint>,
    stream_summary: StreamSummary,
    milestones: Vec<StreamMilestone>,
    ttt_e2e_checkpoints: TttCheckpointSummary,
    long_horizon_retention: LongHorizonRetention,
    final_deltaproduct_sha256: String,
    final_ttt_e2e_sha256: String,
    bounded_memory_contract_verified: bool,
}

#[derive(Debug, Serialize)]
struct ReceiptConfig {
    steps: usize,
    num_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    rank_k: usize,
    alpha: f64,
    spectral_norm_bound: f64,
    max_state_frob_norm: f64,
    needle_horizon: usize,
    ttt_d_model: usize,
    ttt_d_hidden: usize,
    ttt_checkpoints: usize,
}

#[derive(Debug, Serialize)]
struct StreamSummary {
    total_steps: usize,
    elapsed_secs: f64,
    tokens_per_sec: f64,
    mean_us_per_step: f64,
    p50_us: f64,
    p99_us: f64,
    max_head_frob_norm: f64,
    max_effective_alpha: f64,
    total_writes_executed: u64,
    total_writes_skipped: u64,
    total_norm_clamps: u64,
    nan_or_inf_count: u64,
    deltaproduct_state_bytes: usize,
    ttt_e2e_state_bytes: usize,
    total_zen8_state_bytes: usize,
    initial_peak_rss_bytes: u64,
    final_peak_rss_bytes: u64,
    lossless_kv_fp16_bytes_at_steps: u64,
}

#[derive(Debug, Serialize)]
struct SignedQualificationReceipt {
    #[serde(flatten)]
    body: QualificationReceiptBody,
    receipt_sha256: String,
}

fn run_multi_needle_capacity_sweep(args: &Args) -> Result<Vec<NeedleDensityPoint>> {
    const DENSITIES: [usize; 5] = [1, 4, 8, 16, 32];
    const CODEBOOK_SIZE: usize = 32;
    let horizon = args.needle_horizon.max(64);
    let mut results = Vec::with_capacity(DENSITIES.len());

    // Build deterministic value codebook of 32 distinct unit vectors in R^{dv}
    let mut cb_rng = DetRng::new(args.seed ^ 0xC0DE_B00C);
    let codebook: Vec<Vec<f64>> = (0..CODEBOOK_SIZE)
        .map(|_| cb_rng.unit_vec(args.dv))
        .collect();

    let mut dp_cfg = DeltaProductConfig::rank2(args.heads, args.dk, args.dv);
    dp_cfg.rank_k = args.rank_k;
    dp_cfg.spectral_norm_bound = 1.0;

    for &needle_count in &DENSITIES {
        let mut rng = DetRng::new(args.seed ^ (needle_count as u64).wrapping_mul(0x9E37_79B9));
        let mut dp = DeltaProductState::new(dp_cfg.clone())?;

        let needle_keys = build_needle_keys(needle_count, args.dk, &mut rng);
        let needle_targets: Vec<usize> = (0..needle_count).map(|i| i % CODEBOOK_SIZE).collect();

        // Spread needles across the horizon with distractor tokens in between
        let stride = (horizon / needle_count.max(1)).max(1);
        let mut next_needle = 0usize;

        let alphas = vec![0.9999; args.heads];
        let mut bg_k = vec![0.0; args.dk];
        let mut bg_v = vec![0.0; args.dv];
        let mut aux_keys: Vec<Vec<f64>> = (1..args.rank_k).map(|_| vec![0.0; args.dk]).collect();

        for t in 0..horizon {
            let is_needle = next_needle < needle_count && t == next_needle * stride;
            if is_needle {
                let ni = next_needle;
                next_needle += 1;
                let nk = &needle_keys[ni];
                let nv = &codebook[needle_targets[ni]];
                for (slot, aux_k) in aux_keys.iter_mut().enumerate() {
                    let j = slot + 1;
                    for d in 0..args.dk {
                        aux_k[d] = nk[(d + j) % args.dk] * if (d & 1) == 0 { 1.0 } else { -1.0 };
                    }
                }
                // Construct rank-k sub-writes: primary exact overwrite (beta=1.0) on write 0
                let mut writes_h0 = Vec::with_capacity(args.rank_k);
                writes_h0.push(DeltaProductWrite {
                    key: nk,
                    value: nv,
                    beta: 1.0,
                });
                for aux_k in &aux_keys {
                    writes_h0.push(DeltaProductWrite {
                        key: aux_k,
                        value: nv,
                        beta: 0.0, // preserve exact needle projection on write 0
                    });
                }
                let head_slices: Vec<&[DeltaProductWrite<'_>]> =
                    (0..args.heads).map(|_| writes_h0.as_slice()).collect();
                dp.step_slices(&alphas, &head_slices, None)?;
            } else {
                // Low-amplitude background distractor token (realistic bounded interference)
                let mut k_sq = 0.0;
                for d in 0..args.dk {
                    let x = rng.next_signed();
                    bg_k[d] = x;
                    k_sq += x * x;
                }
                let inv_k = 1.0 / k_sq.sqrt().max(1e-12);
                for x in &mut bg_k {
                    *x *= inv_k;
                }
                for d in 0..args.dv {
                    bg_v[d] = rng.next_signed() * 0.05;
                }
                let w_bg = [DeltaProductWrite {
                    key: &bg_k,
                    value: &bg_v,
                    beta: 0.01,
                }];
                let head_slices: Vec<&[DeltaProductWrite<'_>]> =
                    (0..args.heads).map(|_| w_bg.as_slice()).collect();
                dp.step_slices(&alphas, &head_slices, None)?;
            }
        }

        // Evaluate top-1 codebook recall and mean cosine similarity across all planted needles
        let mut recalled = 0usize;
        let mut cos_sum = 0.0;
        for ni in 0..needle_count {
            let out = dp.query_head(0, &needle_keys[ni])?;
            let tgt = needle_targets[ni];
            let true_cos = cosine_sim(&out, &codebook[tgt]);
            cos_sum += true_cos;

            let mut best_c = 0usize;
            let mut best_sim = f64::NEG_INFINITY;
            for (c, cv) in codebook.iter().enumerate() {
                let s = cosine_sim(&out, cv);
                if s > best_sim {
                    best_sim = s;
                    best_c = c;
                }
            }
            if best_c == tgt {
                recalled += 1;
            }
        }

        #[allow(clippy::cast_precision_loss)]
        let recall_accuracy = (recalled as f64) / (needle_count as f64);
        #[allow(clippy::cast_precision_loss)]
        let mean_cosine_similarity = cos_sum / (needle_count as f64);
        let zen8_state_bytes = dp.state_bytes();
        // Equivalent FP16 KV cache (K + V per token per head)
        let lossless_kv_fp16_bytes = horizon * args.heads * (args.dk + args.dv) * 2;
        #[allow(clippy::cast_precision_loss)]
        let compression_ratio_vs_kv =
            (lossless_kv_fp16_bytes as f64) / (zen8_state_bytes.max(1) as f64);
        let over_capacity = needle_count > args.dk;
        let capacity_note = if over_capacity {
            format!(
                "OVER-CAPACITY ({needle_count} > d_k={}): fixed rank-{} state experiences unavoidable subspace aliasing / information loss vs lossless O(T) KV",
                args.dk, args.dk
            )
        } else {
            format!(
                "WITHIN-RANK ({needle_count} <= d_k={}): orthogonal associative capacity holds under gentle decay with O(1) state memory",
                args.dk
            )
        };

        results.push(NeedleDensityPoint {
            needle_count,
            state_rank_capacity_dk: args.dk,
            over_capacity,
            horizon_tokens: horizon,
            recalled_top1: recalled,
            recall_accuracy,
            mean_cosine_similarity,
            zen8_state_bytes,
            lossless_kv_fp16_bytes,
            compression_ratio_vs_kv,
            capacity_note,
        });
    }

    Ok(results)
}

fn make_frozen_lm_head(vocab: usize, d_model: usize, seed: u64) -> Vec<f64> {
    let mut rng = DetRng::new(seed);
    // Logit std ~ 2.6 for unit-norm hidden states -> realistic sharp non-uniform base softmax
    // entropy (~0.45-0.65 * ln(V)) so Kai accepts structured epistemic chunks while rejecting
    // uniform-entropy aleatoric noise chunks (~1.0 * ln(V)).
    let scale = 4.5;
    let mut w = vec![0.0; vocab * d_model];
    for x in &mut w {
        *x = rng.next_signed() * scale;
    }
    w
}

fn run_ttt_checkpoint(
    ttt: &mut TttE2eFastWeights,
    dp: &mut DeltaProductState,
    lm_head: &[f64],
    vocab: usize,
    checkpoint_idx: usize,
    seed: u64,
) -> Result<(bool, bool, f64, f64, f64, f64)> {
    let d_model = ttt.config().d_model;
    let mut rng = DetRng::new(seed ^ (checkpoint_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03));

    // 1. Structured epistemic chunk (low-entropy learnable repeating motif)
    let base_h: Vec<Vec<f64>> = (0..4).map(|_| rng.unit_vec(d_model)).collect();
    let targets: Vec<usize> = (0..4).map(|i| (checkpoint_idx * 3 + i) % vocab).collect();
    let mut hidden_epistemic = Vec::with_capacity(8);
    let mut targets_epistemic = Vec::with_capacity(8);
    for rep in 0..2 {
        for i in 0..4 {
            let mut h = base_h[i].clone();
            if rep == 1 {
                for x in &mut h {
                    *x += rng.next_signed() * 0.01;
                }
            }
            hidden_epistemic.push(h);
            targets_epistemic.push(targets[i]);
        }
    }

    // Capture atomic transactional snapshots of BOTH DeltaProduct and TTT-E2E before probe
    let dp_snap = dp.snapshot();
    let ttt_snap = ttt.snapshot();

    let ep_rep = ttt.adapt_chunk(&hidden_epistemic, &targets_epistemic, lm_head, None, vocab)?;
    let ep_accepted = ep_rep.kai_gate.accepted;

    // 2. Aleatoric uniform-entropy noise chunk -> must be rejected by Kai gate with 0.0 delta!
    // Use near-zero hidden vectors so frozen lm_head yields uniform softmax entropy H(p)/ln(V) ~= 1.0
    let hidden_noise = vec![vec![0.0; d_model]; 6];
    let targets_noise: Vec<usize> = (0..6).map(|i| (i * 5 + 1) % vocab).collect();
    let alea_rep = ttt.adapt_chunk(&hidden_noise, &targets_noise, lm_head, None, vocab)?;
    let alea_rejected = !alea_rep.kai_gate.accepted;
    let alea_delta = alea_rep.param_delta_l2;

    // 3. Verify transactional rollback restores bit-exact 0.0 drift on BOTH components
    let post_adapt_snap = ttt.snapshot();
    ttt.rollback(&ttt_snap)?;
    let ttt_drift = ttt.max_abs_diff_from_snapshot(&ttt_snap);
    dp.restore(&dp_snap)?;
    let dp_drift = dp.max_abs_diff_from_snapshot(&dp_snap);
    let max_drift = ttt_drift.max(dp_drift);
    // Restore post-adaptation fast weights so the live session retains adapted state
    ttt.rollback(&post_adapt_snap)?;

    Ok((
        ep_accepted,
        alea_rejected,
        alea_delta,
        ep_rep.initial_nll,
        ep_rep.final_nll,
        max_drift,
    ))
}

fn milestone_schedule(total_steps: usize) -> Vec<usize> {
    let candidates = [
        10_000usize,
        100_000,
        250_000,
        500_000,
        1_000_000,
        2_500_000,
        5_000_000,
        10_000_000,
        25_000_000,
        50_000_000,
        100_000_000,
    ];
    let mut out: Vec<usize> = candidates
        .into_iter()
        .filter(|&m| m > 0 && m < total_steps)
        .collect();
    out.push(total_steps);
    out
}

fn main() -> Result<()> {
    let args = Args::parse();
    anyhow::ensure!(args.steps >= 1_000, "--steps must be >= 1000");
    anyhow::ensure!(
        (1..=16).contains(&args.rank_k),
        "--rank-k must be in 1..=16"
    );

    let initial_peak_rss = process_peak_rss_bytes();
    eprintln!(
        "[zen8_stream_qual] starting pure-Rust CPU qualification: steps={}, heads={}, dk={}, dv={}, rank_k={}, alpha={}",
        args.steps, args.heads, args.dk, args.dv, args.rank_k, args.alpha
    );

    // 1. Honest Multi-Needle Capacity Sweep (1, 4, 8, 16, 32 needles)
    let capacity_curve = run_multi_needle_capacity_sweep(&args)?;
    for pt in &capacity_curve {
        eprintln!(
            "  [capacity] needles={:>2} (d_k={:>2}, over_cap={:<5}) | recall={:.1}% ({}/{}) | mean_cos={:.4} | state={} B vs KV={} B ({:.1}x)",
            pt.needle_count,
            pt.state_rank_capacity_dk,
            pt.over_capacity,
            pt.recall_accuracy * 100.0,
            pt.recalled_top1,
            pt.needle_count,
            pt.mean_cosine_similarity,
            pt.zen8_state_bytes,
            pt.lossless_kv_fp16_bytes,
            pt.compression_ratio_vs_kv
        );
    }

    // 2. Long-Horizon Bounded-Memory Streaming Pass (1M -> 10M -> 100M)
    let mut dp_cfg = DeltaProductConfig::rank2(args.heads, args.dk, args.dv);
    dp_cfg.rank_k = args.rank_k;
    dp_cfg.spectral_norm_bound = 1.0;
    let mut dp = DeltaProductState::new(dp_cfg.clone())?;

    let ttt_cfg = TttE2eConfig {
        d_model: args.ttt_d_model,
        d_hidden: args.ttt_d_hidden,
        inner_steps: 10,
        kai_entropy_threshold: 0.90,
        kai_low_nll_floor: 0.01,
        kai_cross_half_probe: false,
        n_key_protos: 8,
        seed: args.seed ^ 0x777E_2E00,
        ..TttE2eConfig::default()
    };
    let mut ttt = TttE2eFastWeights::new(ttt_cfg)?;
    let ttt_vocab = 24usize;
    let frozen_lm_head = make_frozen_lm_head(ttt_vocab, args.ttt_d_model, args.seed ^ 0x1A2B_3C4D);

    // Pre-build a small cyclic pool of deterministic unit keys & values so per-step overhead is
    // strictly O(1) memory and measures real DeltaProductState::step_slices compute.
    const POOL_SIZE: usize = 256;
    let mut stream_rng = DetRng::new(args.seed ^ 0x51A0_0001);
    let key_pool: Vec<Vec<f64>> = (0..POOL_SIZE)
        .map(|_| stream_rng.unit_vec(args.dk))
        .collect();
    let val_pool: Vec<Vec<f64>> = (0..POOL_SIZE)
        .map(|_| {
            stream_rng
                .unit_vec(args.dv)
                .into_iter()
                .map(|x| x * 0.25)
                .collect()
        })
        .collect();

    // Long-horizon retention needles (early needle at step 100 + recent needle at steps - 256)
    let mut probe_rng = DetRng::new(args.seed ^ 0xBEEF_CAFE);
    let probe_codebook: Vec<Vec<f64>> = (0..16).map(|_| probe_rng.unit_vec(args.dv)).collect();
    let early_needle_step = 100usize.min(args.steps / 4);
    let recent_needle_step = args.steps.saturating_sub(256).max(early_needle_step + 1);
    let early_key = probe_rng.unit_vec(args.dk);
    let recent_key = probe_rng.unit_vec(args.dk);
    let early_target = 3usize;
    let recent_target = 11usize;

    let alphas = vec![args.alpha; args.heads];
    let milestones_sched = milestone_schedule(args.steps);
    let mut next_milestone_idx = 0usize;
    let mut milestones = Vec::with_capacity(milestones_sched.len());

    let ttt_interval = if args.ttt_checkpoints > 0 {
        (args.steps / args.ttt_checkpoints).max(1)
    } else {
        usize::MAX
    };

    // Fixed-size O(1) latency sample ring (4,096 timings evenly sampled across the run)
    const LAT_CAP: usize = 4_096;
    let lat_stride = (args.steps / LAT_CAP).max(1);
    let mut lat_samples_us: Vec<f64> = Vec::with_capacity(LAT_CAP);

    let mut max_head_frob_norm = 0.0f64;
    let mut max_effective_alpha = 0.0f64;
    let mut total_norm_clamps = 0u64;
    let mut nan_or_inf_count = 0u64;

    let mut ttt_ckpts_run = 0usize;
    let mut ttt_ep_accepted = 0usize;
    let mut ttt_alea_rejected = 0usize;
    let mut ttt_alea_max_delta = 0.0f64;
    let mut ttt_init_nll_sum = 0.0f64;
    let mut ttt_final_nll_sum = 0.0f64;
    let mut rollback_max_drift = 0.0f64;

    // Reusable per-step write containers (O(1) memory, zero inner heap allocations per step)
    let mut writes_buf: Vec<Vec<DeltaProductWrite<'_>>> = (0..args.heads)
        .map(|_| Vec::with_capacity(args.rank_k))
        .collect();

    let t_stream_start = Instant::now();
    for step in 1..=args.steps {
        let measure_lat = (step - 1) % lat_stride == 0 && lat_samples_us.len() < LAT_CAP;
        let t_step = if measure_lat {
            Some(Instant::now())
        } else {
            None
        };

        if step == early_needle_step {
            for hw in &mut writes_buf {
                hw.clear();
                hw.push(DeltaProductWrite {
                    key: &early_key,
                    value: &probe_codebook[early_target],
                    beta: 1.0,
                });
            }
        } else if step == recent_needle_step {
            for hw in &mut writes_buf {
                hw.clear();
                hw.push(DeltaProductWrite {
                    key: &recent_key,
                    value: &probe_codebook[recent_target],
                    beta: 1.0,
                });
            }
        } else {
            for (h, hw) in writes_buf.iter_mut().enumerate() {
                hw.clear();
                for j in 0..args.rank_k {
                    let idx = (step
                        .wrapping_mul(17)
                        .wrapping_add(h * 31)
                        .wrapping_add(j * 67))
                        & (POOL_SIZE - 1);
                    let beta = if j == 0 { 0.04 } else { 0.02 };
                    hw.push(DeltaProductWrite {
                        key: &key_pool[idx],
                        value: &val_pool[idx],
                        beta,
                    });
                }
            }
        }

        let (_, rep) = if args.heads <= 16 {
            let mut slice_arr: [&[DeltaProductWrite<'_>]; 16] = [&[]; 16];
            for (h, hw) in writes_buf.iter().enumerate() {
                slice_arr[h] = hw.as_slice();
            }
            dp.step_slices(&alphas, &slice_arr[..args.heads], None)?
        } else {
            let head_slices: Vec<&[DeltaProductWrite<'_>]> =
                writes_buf.iter().map(Vec::as_slice).collect();
            dp.step_slices(&alphas, &head_slices, None)?
        };

        if let Some(t0) = t_step {
            lat_samples_us.push(t0.elapsed().as_secs_f64() * 1e6);
        }

        if !rep.max_head_frob_norm.is_finite() {
            nan_or_inf_count += 1;
        } else {
            max_head_frob_norm = max_head_frob_norm.max(rep.max_head_frob_norm);
        }
        max_effective_alpha = max_effective_alpha.max(rep.effective_alpha);
        total_norm_clamps += rep.norm_clamps as u64;

        // Periodic TTT-E2E + Kai gate + transactional rollback checkpoint
        if ttt_ckpts_run < args.ttt_checkpoints && step % ttt_interval == 0 {
            let (ep_ok, alea_rej, alea_d, init_nll, fin_nll, rb_drift) = run_ttt_checkpoint(
                &mut ttt,
                &mut dp,
                &frozen_lm_head,
                ttt_vocab,
                ttt_ckpts_run,
                args.seed,
            )?;
            ttt_ckpts_run += 1;
            if ep_ok {
                ttt_ep_accepted += 1;
            }
            if alea_rej {
                ttt_alea_rejected += 1;
            }
            ttt_alea_max_delta = ttt_alea_max_delta.max(alea_d);
            ttt_init_nll_sum += init_nll;
            ttt_final_nll_sum += fin_nll;
            rollback_max_drift = rollback_max_drift.max(rb_drift);
        }

        if next_milestone_idx < milestones_sched.len()
            && step == milestones_sched[next_milestone_idx]
        {
            next_milestone_idx += 1;
            let elapsed = t_stream_start.elapsed().as_secs_f64().max(1e-9);
            #[allow(clippy::cast_precision_loss)]
            let tps = (step as f64) / elapsed;
            #[allow(clippy::cast_precision_loss)]
            let mean_us = (elapsed * 1e6) / (step as f64);
            let mut sorted = lat_samples_us.clone();
            sorted.sort_by(|a, b| a.total_cmp(b));
            let p50 = percentile_sorted(&sorted, 0.50);
            let p99 = percentile_sorted(&sorted, 0.99);
            if !dp.is_all_finite() || !ttt.is_all_finite() {
                nan_or_inf_count += 1;
            }
            let dp_bytes = dp.state_bytes();
            let ttt_bytes = ttt.state_bytes();
            let rss = process_peak_rss_bytes();
            eprintln!(
                "  [stream] step={:>10} | {:.0} tok/s ({:.2} us/step, p50={:.2}us, p99={:.2}us) | max_frob={:.3} | state={} B | peak_rss={:.2} MiB",
                step,
                tps,
                mean_us,
                p50,
                p99,
                max_head_frob_norm,
                dp_bytes + ttt_bytes,
                (rss as f64) / (1024.0 * 1024.0)
            );
            milestones.push(StreamMilestone {
                step,
                elapsed_secs: elapsed,
                cumulative_tokens_per_sec: tps,
                mean_us_per_step: mean_us,
                sampled_p50_us: p50,
                sampled_p99_us: p99,
                max_head_frob_norm,
                cumulative_norm_clamps: total_norm_clamps,
                nan_or_inf_count,
                deltaproduct_state_bytes: dp_bytes,
                ttt_e2e_state_bytes: ttt_bytes,
                total_zen8_state_bytes: dp_bytes + ttt_bytes,
                process_peak_rss_bytes: rss,
            });
        }
    }

    let total_elapsed = t_stream_start.elapsed().as_secs_f64().max(1e-9);
    let final_peak_rss = process_peak_rss_bytes();
    lat_samples_us.sort_by(|a, b| a.total_cmp(b));
    let final_p50 = percentile_sorted(&lat_samples_us, 0.50);
    let final_p99 = percentile_sorted(&lat_samples_us, 0.99);

    if !dp.is_all_finite() || !ttt.is_all_finite() {
        nan_or_inf_count += 1;
    }

    // Long-horizon needle retention check (honestly reporting decay attenuation over 1M+ steps!)
    let eval_probe = |key: &[f64], tgt: usize| -> Result<(f64, bool)> {
        let out = dp.query_head(0, key)?;
        let cos = cosine_sim(&out, &probe_codebook[tgt]);
        let mut best_c = 0usize;
        let mut best_sim = f64::NEG_INFINITY;
        for (c, cv) in probe_codebook.iter().enumerate() {
            let s = cosine_sim(&out, cv);
            if s > best_sim {
                best_sim = s;
                best_c = c;
            }
        }
        Ok((cos, best_c == tgt))
    };
    let (early_cos, early_hit) = eval_probe(&early_key, early_target)?;
    let (recent_cos, recent_hit) = eval_probe(&recent_key, recent_target)?;

    let (writes_exec, writes_skip) = dp.total_writes();
    let dp_bytes = dp.state_bytes();
    let ttt_bytes = ttt.state_bytes();
    let total_state_bytes = dp_bytes + ttt_bytes;
    let lossless_kv_fp16_bytes_at_steps =
        (args.steps as u64) * (args.heads as u64) * ((args.dk + args.dv) as u64) * 2;

    let constant_state_bytes_ok = milestones
        .iter()
        .all(|m| m.deltaproduct_state_bytes == dp_bytes && m.nan_or_inf_count == 0);
    let bounded_memory_contract_verified = constant_state_bytes_ok
        && nan_or_inf_count == 0
        && max_effective_alpha <= dp_cfg.spectral_norm_bound
        && rollback_max_drift == 0.0
        && ttt_alea_max_delta == 0.0;

    #[allow(clippy::cast_precision_loss)]
    let denom_ckpts = ttt_ckpts_run.max(1) as f64;
    let body = QualificationReceiptBody {
        schema_version: "zen8.stream_qual.v1".to_string(),
        harness: "hanzo-engine::examples::zen8_stream_qual".to_string(),
        seed: args.seed,
        config: ReceiptConfig {
            steps: args.steps,
            num_heads: args.heads,
            head_k_dim: args.dk,
            head_v_dim: args.dv,
            rank_k: args.rank_k,
            alpha: args.alpha,
            spectral_norm_bound: dp_cfg.spectral_norm_bound,
            max_state_frob_norm: dp_cfg.max_state_frob_norm,
            needle_horizon: args.needle_horizon,
            ttt_d_model: args.ttt_d_model,
            ttt_d_hidden: args.ttt_d_hidden,
            ttt_checkpoints: args.ttt_checkpoints,
        },
        multi_needle_capacity_curve: capacity_curve,
        stream_summary: StreamSummary {
            total_steps: args.steps,
            elapsed_secs: total_elapsed,
            #[allow(clippy::cast_precision_loss)]
            tokens_per_sec: (args.steps as f64) / total_elapsed,
            #[allow(clippy::cast_precision_loss)]
            mean_us_per_step: (total_elapsed * 1e6) / (args.steps as f64),
            p50_us: final_p50,
            p99_us: final_p99,
            max_head_frob_norm,
            max_effective_alpha,
            total_writes_executed: writes_exec,
            total_writes_skipped: writes_skip,
            total_norm_clamps,
            nan_or_inf_count,
            deltaproduct_state_bytes: dp_bytes,
            ttt_e2e_state_bytes: ttt_bytes,
            total_zen8_state_bytes: total_state_bytes,
            initial_peak_rss_bytes: initial_peak_rss,
            final_peak_rss_bytes: final_peak_rss,
            lossless_kv_fp16_bytes_at_steps,
        },
        milestones,
        ttt_e2e_checkpoints: TttCheckpointSummary {
            checkpoints_run: ttt_ckpts_run,
            epistemic_chunks_accepted: ttt_ep_accepted,
            aleatoric_chunks_rejected: ttt_alea_rejected,
            aleatoric_max_param_delta_l2: ttt_alea_max_delta,
            mean_epistemic_initial_nll: ttt_init_nll_sum / denom_ckpts,
            mean_epistemic_final_nll: ttt_final_nll_sum / denom_ckpts,
            transactional_rollback_max_drift: rollback_max_drift,
            all_weights_finite: ttt.is_all_finite(),
        },
        long_horizon_retention: LongHorizonRetention {
            early_needle_step,
            early_needle_age_tokens: args.steps.saturating_sub(early_needle_step),
            early_needle_cosine: early_cos,
            early_needle_top1_hit: early_hit,
            recent_needle_step,
            recent_needle_age_tokens: args.steps.saturating_sub(recent_needle_step),
            recent_needle_cosine: recent_cos,
            recent_needle_top1_hit: recent_hit,
            honesty_statement: format!(
                "O(1) bounded recurrent state ({} B) is lossy under alpha={} decay: early needle ({} tokens old) attenuates by alpha^age while recent needle ({} tokens old) remains active. Pair with hierarchical tiered memory or full-attention KV for verbatim unbounded retention.",
                dp_bytes,
                args.alpha,
                args.steps.saturating_sub(early_needle_step),
                args.steps.saturating_sub(recent_needle_step)
            ),
        },
        final_deltaproduct_sha256: dp.sha256_fingerprint(),
        final_ttt_e2e_sha256: ttt.sha256_fingerprint(),
        bounded_memory_contract_verified,
    };

    let canonical_body = serde_json::to_string(&body)?;
    let mut hasher = Sha256::new();
    hasher.update(canonical_body.as_bytes());
    let receipt_sha256 = hex::encode(hasher.finalize());

    let signed = SignedQualificationReceipt {
        body,
        receipt_sha256,
    };
    let pretty_json = serde_json::to_string_pretty(&signed)?;

    if let Some(ref path) = args.out_json {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        std::fs::write(path, &pretty_json)?;
        eprintln!("[zen8_stream_qual] wrote receipt to {}", path.display());
    }

    println!("{pretty_json}");
    anyhow::ensure!(
        signed.body.bounded_memory_contract_verified,
        "Zen 8 bounded-memory qualification contract failed!"
    );
    Ok(())
}
