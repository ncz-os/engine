//! Real `qwen3_next` / Gated Delta Net (`GDN`) Forward Integration Hook for **Zen 8**.
//!
//! Connects [`DeltaProductState`] (rank-`k` Householder recurrent state transition) and
//! [`TttE2eFastWeights`] (`forward_residual_tensor` / `adapt_chunk_tensors`) directly to the real
//! `hanzo_ml::Tensor` engine path in [`crate::models::gdn::GatedDeltaNet`] and
//! [`crate::models::qwen3_next::Model`].
//!
//! # Zero-Overhead Baseline Guarantee
//! - When `Zen8RuntimeConfig::enabled == false` (default), [`Zen8GdnForwardHook::from_active_runtime_for_model`]
//!   returns `Ok(None)` and allocates **zero** buffers.
//! - Even if a disabled [`Zen8GdnForwardHook`] is explicitly passed to `recurrence_tensor` or
//!   `apply_pre_lm_head_residual_tensor`, it delegates directly to baseline
//!   [`crate::models::gdn::gated_delta_rule_recurrence`] / returns `hidden.clone()`, guaranteeing
//!   **exact `0.0` numerical diff** vs baseline Zen 7 inference.

use hanzo_ml::{DType, Device, Result, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::RecurrentStateSnapshot;
use crate::models::gdn::gated_delta_rule_recurrence;

use super::{
    active_zen8_runtime_config, DeltaProductState, DeltaProductWrite, TttE2eAdaptReport,
    Zen8RuntimeConfig, Zen8SessionRuntime, Zen8SessionSnapshot,
};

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
    let mut acc = 0.0;
    for i in 0..a.len() {
        acc += a[i] * b[i];
    }
    acc
}

/// Synthesize a deterministic unit-norm Householder refinement key `k_j` (`j >= 1`) that is
/// Gram-Schmidt orthogonalized against all prior keys `prior_keys`, ensuring `||H_j||_2 == 1.0`
/// and non-collinear rank-`k` composition even when upgrading a rank-1 GDN checkpoint.
fn synthesize_orthogonal_householder_key(
    primary_key: &[f64],
    prior_keys: &[Vec<f64>],
    sub_idx: usize,
    eps: f64,
) -> Vec<f64> {
    let dk = primary_key.len();
    let mut cand = vec![0.0; dk];
    let shift = sub_idx % dk.max(1);
    for i in 0..dk {
        let sign = if ((i + sub_idx) & 1) == 0 { 1.0 } else { -1.0 };
        cand[i] = sign * primary_key[(i + shift) % dk];
    }
    // Modified Gram-Schmidt against prior keys
    for prev in prior_keys {
        let p_sq = dot_f64(prev, prev);
        if p_sq > eps * eps {
            let proj = dot_f64(&cand, prev) / p_sq;
            for i in 0..dk {
                cand[i] -= proj * prev[i];
            }
        }
    }
    let norm = dot_f64(&cand, &cand).sqrt();
    if norm > 1e-6 && norm.is_finite() {
        let inv = 1.0 / norm;
        for v in &mut cand {
            *v *= inv;
        }
        return cand;
    }
    // Fallback: pick canonical basis vector most orthogonal to prior_keys
    for basis in 0..dk {
        let axis = (basis + sub_idx) % dk;
        cand.fill(0.0);
        cand[axis] = 1.0;
        for prev in prior_keys {
            let p_sq = dot_f64(prev, prev);
            if p_sq > eps * eps {
                let proj = dot_f64(&cand, prev) / p_sq;
                for i in 0..dk {
                    cand[i] -= proj * prev[i];
                }
            }
        }
        let n = dot_f64(&cand, &cand).sqrt();
        if n > 1e-6 && n.is_finite() {
            let inv = 1.0 / n;
            for v in &mut cand {
                *v *= inv;
            }
            return cand;
        }
    }
    // Last-resort unit vector along primary key
    let pn = (dot_f64(primary_key, primary_key) + eps * eps).sqrt();
    primary_key.iter().map(|&x| x / pn).collect()
}

/// Per-layer telemetry captured during a Zen 8 GDN `DeltaProduct` forward invocation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Zen8GdnLayerReport {
    pub recurrent_layer_idx: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub rank_k_applied: usize,
    pub total_writes_executed: usize,
    pub total_writes_skipped: usize,
    pub max_head_frob_norm: f64,
    pub max_effective_alpha: f64,
    pub norm_clamps: usize,
}

/// Transactional snapshot handle for [`Zen8GdnForwardHook`], capturing both `TTT-E2E` fast weights
/// and all per-layer `DeltaProduct` recurrent states with a cryptographic SHA-256 fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct Zen8GdnHookSnapshot {
    pub session: Zen8SessionSnapshot,
    pub sha256: String,
}

fn compute_hook_snapshot_sha256(session: &Zen8SessionSnapshot) -> String {
    let mut h = Sha256::new();
    match &session.ttt_e2e {
        Some(t) => {
            h.update([1u8]);
            h.update(t.sha256.as_bytes());
        }
        None => h.update([0u8]),
    }
    h.update((session.deltaproduct_layers.len() as u64).to_le_bytes());
    for layer in &session.deltaproduct_layers {
        h.update(layer.sha256.as_bytes());
    }
    hex::encode(h.finalize())
}

/// Real `qwen3_next` / `GatedDeltaNet` forward integration hook wiring rank-`k`
/// [`DeltaProductState`] and [`super::TttE2eFastWeights`] directly onto `hanzo_ml::Tensor`.
#[derive(Debug, Clone)]
pub struct Zen8GdnForwardHook {
    session: Zen8SessionRuntime,
    last_layer_reports: Vec<Option<Zen8GdnLayerReport>>,
}

impl Zen8GdnForwardHook {
    /// Instantiate a forward integration hook from `cfg`.
    /// When `cfg.enabled == false`, allocates zero fast-weight or recurrent buffers.
    pub fn new(cfg: Zen8RuntimeConfig) -> Result<Self> {
        let session = Zen8SessionRuntime::new(cfg)?;
        let n_layers = session.deltaproduct_layers.len();
        Ok(Self {
            session,
            last_layer_reports: vec![None; n_layers],
        })
    }

    /// Build an opt-in hook from the process-wide [`active_zen8_runtime_config`], sized to the
    /// loaded `qwen3_next` / GDN model geometry.
    ///
    /// Returns `Ok(None)` immediately (zero allocations, zero overhead) when
    /// `Zen8RuntimeConfig::enabled == false`.
    pub fn from_active_runtime_for_model(
        num_recurrent_layers: usize,
        hidden_size: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> Result<Option<Self>> {
        let mut cfg = active_zen8_runtime_config();
        if !cfg.enabled {
            return Ok(None);
        }
        if let Some(ref mut dp) = cfg.deltaproduct {
            dp.num_heads = num_v_heads;
            dp.head_k_dim = head_k_dim;
            dp.head_v_dim = head_v_dim;
            if dp.max_state_frob_norm > 0.0 {
                dp.max_state_frob_norm = 64.0 * usize_to_f64(head_k_dim.max(1)).sqrt();
            }
        }
        if let Some(ref mut ttt) = cfg.ttt_e2e {
            ttt.d_model = hidden_size;
            if ttt.d_hidden > hidden_size {
                ttt.d_hidden = hidden_size;
            }
        }
        cfg.num_recurrent_layers = num_recurrent_layers.max(1);
        Ok(Some(Self::new(cfg)?))
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.session.is_enabled()
    }

    #[inline]
    pub fn config(&self) -> &Zen8RuntimeConfig {
        self.session.config()
    }

    #[inline]
    pub fn session(&self) -> &Zen8SessionRuntime {
        &self.session
    }

    #[inline]
    pub fn session_mut(&mut self) -> &mut Zen8SessionRuntime {
        &mut self.session
    }

    #[inline]
    pub fn last_layer_report(&self, recurrent_layer_idx: usize) -> Option<&Zen8GdnLayerReport> {
        self.last_layer_reports
            .get(recurrent_layer_idx)
            .and_then(Option::as_ref)
    }

    /// Capture an atomic bit-exact snapshot across `TTT-E2E` fast weights and all
    /// `DeltaProduct` recurrent layers.
    pub fn snapshot(&self) -> Zen8GdnHookSnapshot {
        let session = self.session.snapshot();
        let sha256 = compute_hook_snapshot_sha256(&session);
        Zen8GdnHookSnapshot { session, sha256 }
    }

    /// Atomically roll back both `TTT-E2E` fast weights and all `DeltaProduct` recurrent layers
    /// to a captured [`Zen8GdnHookSnapshot`] with exact `0.0` drift.
    pub fn rollback(&mut self, snap: &Zen8GdnHookSnapshot) -> Result<()> {
        self.session.rollback(&snap.session)
    }

    /// Export all `DeltaProduct` layer states as GDN prefix-cache [`RecurrentStateSnapshot`]s.
    pub fn export_gdn_prefix_snapshots(
        &self,
        device: &Device,
    ) -> Result<Vec<RecurrentStateSnapshot>> {
        self.session.export_gdn_prefix_snapshots(device)
    }

    /// Execute GDN recurrence on real engine `hanzo_ml::Tensor`s:
    /// - `q, k`: `[B, S, H, K]`
    /// - `v`: `[B, S, H, V]`
    /// - `g, beta`: `[B, S, H]`
    /// - `state`: `[B, H, K, V]` (updated in place)
    ///
    /// **Zero-overhead contract**: when `!self.is_enabled()` or `deltaproduct` is inactive,
    /// calls baseline [`gated_delta_rule_recurrence`] directly with exact `0.0` diff.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrence_tensor(
        &mut self,
        recurrent_layer_idx: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        state: &mut Tensor,
    ) -> Result<Tensor> {
        self.recurrence_tensor_with_extra_writes(recurrent_layer_idx, q, k, v, g, beta, state, None)
    }

    /// Extended rank-`k` tensor recurrence allowing checkpoints with explicit multi-write heads
    /// `(k_j, v_j, beta_j)` for `j = 1..rank_k`. When `extra_writes` is `None` and `rank_k > 1`,
    /// deterministic Gram-Schmidt orthogonalized Householder refinement sub-writes are synthesized
    /// so any Zen 7 GDN layer can run in rank-`k` `DeltaProduct` mode with `||H_j||_2 == 1.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrence_tensor_with_extra_writes(
        &mut self,
        recurrent_layer_idx: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        state: &mut Tensor,
        extra_writes: Option<&[(&Tensor, &Tensor, &Tensor)]>,
    ) -> Result<Tensor> {
        if !self.session.is_enabled() || !self.session.config().deltaproduct_active() {
            return gated_delta_rule_recurrence(q, k, v, g, beta, state);
        }

        let (batch_size, seq_len, num_heads, head_k_dim) = q.dims4()?;
        let (vb, vs, vh, head_v_dim) = v.dims4()?;
        let (sb, sh, sk, sv) = state.dims4()?;
        if vb != batch_size
            || vs != seq_len
            || vh != num_heads
            || sb != batch_size
            || sh != num_heads
            || sk != head_k_dim
            || sv != head_v_dim
        {
            hanzo_ml::bail!(
                "Zen8GdnForwardHook::recurrence_tensor: shape mismatch q={:?} v={:?} state={:?}",
                q.dims(),
                v.dims(),
                state.dims()
            );
        }

        if recurrent_layer_idx >= self.session.deltaproduct_layers.len() {
            hanzo_ml::bail!(
                "Zen8GdnForwardHook::recurrence_tensor: recurrent_layer_idx {recurrent_layer_idx} >= managed layers {}",
                self.session.deltaproduct_layers.len()
            );
        }

        let dp_cfg = self.session.deltaproduct_layers[recurrent_layer_idx]
            .config()
            .clone();
        if dp_cfg.num_heads != num_heads
            || dp_cfg.head_k_dim != head_k_dim
            || dp_cfg.head_v_dim != head_v_dim
        {
            hanzo_ml::bail!(
                "Zen8GdnForwardHook::recurrence_tensor: tensor head dims ({num_heads}, {head_k_dim}, {head_v_dim}) != DeltaProductConfig ({}, {}, {})",
                dp_cfg.num_heads,
                dp_cfg.head_k_dim,
                dp_cfg.head_v_dim
            );
        }

        let orig_device = q.device().clone();
        let orig_dtype = q.dtype();
        let state_device = state.device().clone();
        let state_dtype = state.dtype();

        let to_flat_f64 = |t: &Tensor| -> Result<Vec<f64>> {
            Ok(t.to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?
                .contiguous()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .map(f64::from)
                .collect())
        };

        let q_flat = to_flat_f64(q)?;
        let k_flat = to_flat_f64(k)?;
        let v_flat = to_flat_f64(v)?;
        let g_flat = to_flat_f64(g)?;
        let beta_flat = to_flat_f64(beta)?;
        let state_flat = to_flat_f64(state)?;

        let mut extra_flat: Vec<(Vec<f64>, Vec<f64>, Vec<f64>)> = Vec::new();
        if let Some(extras) = extra_writes {
            for &(ek, ev, eb) in extras {
                extra_flat.push((to_flat_f64(ek)?, to_flat_f64(ev)?, to_flat_f64(eb)?));
            }
        }

        let q_scale = 1.0 / usize_to_f64(head_k_dim).sqrt();
        let rank_k = dp_cfg.rank_k;
        let eps = dp_cfg.key_norm_eps;
        let state_per_batch = dp_cfg.total_state_elems();

        let mut out_f32 = vec![0.0f32; batch_size * seq_len * num_heads * head_v_dim];
        let mut next_state_f32 = vec![0.0f32; batch_size * state_per_batch];

        let mut total_writes_executed = 0usize;
        let mut total_writes_skipped = 0usize;
        let mut max_head_frob_norm = 0.0f64;
        let mut max_effective_alpha = 0.0f64;
        let mut norm_clamps = 0usize;

        for b in 0..batch_size {
            let state_slice_b = &state_flat[b * state_per_batch..(b + 1) * state_per_batch];
            let mut isolated_dp;
            let dp: &mut DeltaProductState = if batch_size == 1 {
                let live = &mut self.session.deltaproduct_layers[recurrent_layer_idx];
                // If the live DeltaProduct state is at offset 0 and the caller supplied a
                // pre-seeded recurrent_state tensor, synchronize from the tensor first.
                if live.seqlen_offset() == 0 && state_slice_b.iter().any(|&x| x != 0.0) {
                    live.load_state_from_slice(state_slice_b, 0)?;
                }
                live
            } else {
                isolated_dp = DeltaProductState::new(dp_cfg.clone())?;
                isolated_dp.load_state_from_slice(state_slice_b, 0)?;
                &mut isolated_dp
            };

            let mut alphas = vec![0.0; num_heads];
            let mut scaled_queries: Vec<Vec<f64>> = vec![vec![0.0; head_k_dim]; num_heads];

            for t in 0..seq_len {
                // Storage for keys/values/betas per head across up to rank_k sub-writes.
                let mut head_keys: Vec<Vec<Vec<f64>>> = Vec::with_capacity(num_heads);
                let mut head_vals: Vec<Vec<Vec<f64>>> = Vec::with_capacity(num_heads);
                let mut head_betas: Vec<Vec<f64>> = Vec::with_capacity(num_heads);

                for h in 0..num_heads {
                    let bsh = (b * seq_len + t) * num_heads + h;
                    let k_off = bsh * head_k_dim;
                    let v_off = bsh * head_v_dim;

                    let raw_g = g_flat[bsh];
                    alphas[h] = if raw_g.is_finite() {
                        raw_g.exp().clamp(0.0, dp_cfg.spectral_norm_bound)
                    } else {
                        0.0
                    };

                    for i in 0..head_k_dim {
                        scaled_queries[h][i] = q_flat[k_off + i] * q_scale;
                    }

                    let k0 = k_flat[k_off..k_off + head_k_dim].to_vec();
                    let v0 = v_flat[v_off..v_off + head_v_dim].to_vec();
                    let beta0 = beta_flat[bsh];

                    let mut keys_h = Vec::with_capacity(rank_k);
                    let mut vals_h = Vec::with_capacity(rank_k);
                    let mut betas_h = Vec::with_capacity(rank_k);

                    keys_h.push(k0);
                    vals_h.push(v0);
                    betas_h.push(beta0);

                    if rank_k > 1 {
                        for j in 1..rank_k {
                            if let Some((ek, ev, eb)) = extra_flat.get(j - 1) {
                                keys_h.push(ek[k_off..k_off + head_k_dim].to_vec());
                                vals_h.push(ev[v_off..v_off + head_v_dim].to_vec());
                                betas_h.push(eb[bsh]);
                            } else {
                                let synth_k = synthesize_orthogonal_householder_key(
                                    &keys_h[0], &keys_h, j, eps,
                                );
                                let synth_v = vals_h[0].clone();
                                let synth_beta = (beta0
                                    * 0.5_f64.powi(i32::try_from(j).unwrap_or(1)))
                                .clamp(0.0, 2.0);
                                keys_h.push(synth_k);
                                vals_h.push(synth_v);
                                betas_h.push(synth_beta);
                            }
                        }
                    }

                    head_keys.push(keys_h);
                    head_vals.push(vals_h);
                    head_betas.push(betas_h);
                }

                let mut head_writes_owned: Vec<Vec<DeltaProductWrite<'_>>> =
                    Vec::with_capacity(num_heads);
                for h in 0..num_heads {
                    let mut hw = Vec::with_capacity(head_keys[h].len());
                    for j in 0..head_keys[h].len() {
                        hw.push(DeltaProductWrite {
                            key: &head_keys[h][j],
                            value: &head_vals[h][j],
                            beta: head_betas[h][j],
                        });
                    }
                    head_writes_owned.push(hw);
                }
                let head_write_slices: Vec<&[DeltaProductWrite<'_>]> =
                    head_writes_owned.iter().map(Vec::as_slice).collect();
                let query_refs: Vec<&[f64]> = scaled_queries.iter().map(Vec::as_slice).collect();

                let (maybe_outs, report) =
                    dp.step_slices(&alphas, &head_write_slices, Some(&query_refs))?;

                total_writes_executed += report.writes_executed;
                total_writes_skipped += report.writes_skipped;
                max_head_frob_norm = max_head_frob_norm.max(report.max_head_frob_norm);
                max_effective_alpha = max_effective_alpha.max(report.effective_alpha);
                norm_clamps += report.norm_clamps;

                if let Some(outs) = maybe_outs {
                    for (h, y_h) in outs.iter().enumerate() {
                        let bsh = (b * seq_len + t) * num_heads + h;
                        let out_off = bsh * head_v_dim;
                        for j in 0..head_v_dim {
                            out_f32[out_off + j] = f64_to_f32(y_h[j]);
                        }
                    }
                }
            }

            let dst = &mut next_state_f32[b * state_per_batch..(b + 1) * state_per_batch];
            for (d, &s_val) in dst.iter_mut().zip(dp.as_slice().iter()) {
                *d = f64_to_f32(s_val);
            }
        }

        *state = Tensor::from_vec(
            next_state_f32,
            (batch_size, num_heads, head_k_dim, head_v_dim),
            &Device::Cpu,
        )?
        .to_dtype(state_dtype)?
        .to_device(&state_device)?;

        let out = Tensor::from_vec(
            out_f32,
            (batch_size, seq_len, num_heads, head_v_dim),
            &Device::Cpu,
        )?
        .to_dtype(orig_dtype)?
        .to_device(&orig_device)?;

        if recurrent_layer_idx < self.last_layer_reports.len() {
            self.last_layer_reports[recurrent_layer_idx] = Some(Zen8GdnLayerReport {
                recurrent_layer_idx,
                batch_size,
                seq_len,
                rank_k_applied: rank_k,
                total_writes_executed,
                total_writes_skipped,
                max_head_frob_norm,
                max_effective_alpha,
                norm_clamps,
            });
        }

        Ok(out)
    }

    /// Apply the `TTT-E2E` fast-weight residual `h_eff = h + forward_residual_tensor(h)` directly
    /// onto a pre-`lm_head` hidden tensor (`[B, S, d_model]` or `[N, d_model]`).
    ///
    /// **Zero-overhead contract**: returns `Ok(hidden.clone())` (exact `0.0` diff) when disabled.
    pub fn apply_pre_lm_head_residual_tensor(&self, hidden: &Tensor) -> Result<Tensor> {
        if !self.session.is_enabled() {
            return Ok(hidden.clone());
        }
        let Some(ref fw) = self.session.ttt_e2e else {
            return Ok(hidden.clone());
        };
        let delta = fw.forward_residual_tensor(hidden)?;
        hidden + delta
    }

    /// Run online `TTT-E2E` fast-weight adaptation directly on `hanzo_ml::Tensor` hidden states
    /// (`[N, d_model]`) through a frozen `lm_head_weight` (`[V, d_model]`).
    ///
    /// Returns `Ok(None)` when disabled (`0.0` parameter delta).
    pub fn adapt_pre_lm_head_chunk_tensors(
        &mut self,
        hidden_states: &Tensor,
        targets: &[usize],
        lm_head_weight: &Tensor,
        lm_head_bias: Option<&Tensor>,
    ) -> Result<Option<TttE2eAdaptReport>> {
        if !self.session.is_enabled() {
            return Ok(None);
        }
        let Some(ref mut fw) = self.session.ttt_e2e else {
            return Ok(None);
        };
        let report =
            fw.adapt_chunk_tensors(hidden_states, targets, lm_head_weight, lm_head_bias)?;
        Ok(Some(report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gdn::{GatedDeltaNet, GdnInProj, GdnLayerCache, RmsNormGated};
    use crate::zen8::{DeltaProductConfig, TttE2eConfig};
    use hanzo_nn::Linear;
    use hanzo_quant::{QuantMethod, QuantMethodConfig, UnquantLinear};
    use std::sync::Arc;

    fn det_tensor(len: usize, seed: u64, scale: f32) -> Result<Tensor> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut data = Vec::with_capacity(len);
        for _ in 0..len {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            let u = (((z ^ (z >> 31)) >> 11) as f64) / ((1u64 << 53) as f64);
            #[allow(clippy::cast_possible_truncation)]
            data.push(((u * 2.0 - 1.0) as f32) * scale);
        }
        Tensor::from_vec(data, len, &Device::Cpu)
    }

    fn max_abs_diff_tensor(a: &Tensor, b: &Tensor) -> Result<f32> {
        let av = a.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        let bv = b.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        assert_eq!(av.len(), bv.len());
        Ok(av
            .iter()
            .zip(bv.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max))
    }

    fn build_synthetic_gdn_layer(
        hidden: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
        conv_kernel_size: usize,
    ) -> Result<(GatedDeltaNet, usize)> {
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;

        let qkvz_w = det_tensor((key_dim * 2 + value_dim * 2) * hidden, 101, 0.25)?
            .reshape((key_dim * 2 + value_dim * 2, hidden))?;
        let ba_w =
            det_tensor(num_v_heads * 2 * hidden, 102, 0.25)?.reshape((num_v_heads * 2, hidden))?;
        let conv1d_weight = det_tensor(conv_dim * conv_kernel_size, 103, 0.25)?.reshape((
            conv_dim,
            1,
            conv_kernel_size,
        ))?;
        let dt_bias = det_tensor(num_v_heads, 104, 0.2)?;
        let a_log = det_tensor(num_v_heads, 105, 0.2)?;
        let norm_weight = det_tensor(head_v_dim, 106, 0.5)?;
        let out_w = det_tensor(hidden * value_dim, 107, 0.25)?.reshape((hidden, value_dim))?;

        let dt_bias_f32 = dt_bias.to_dtype(DType::F32)?.contiguous()?;
        let neg_exp_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;
        let out_proj: Arc<dyn hanzo_quant::QuantMethod> = Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(out_w, None)),
        )?);

        Ok((
            GatedDeltaNet {
                in_proj: GdnInProj::Merged {
                    qkvz: Linear::new(qkvz_w, None),
                    ba: Linear::new(ba_w, None),
                },
                conv1d_weight,
                dt_bias,
                dt_bias_f32,
                a_log,
                neg_exp_a,
                norm: RmsNormGated::from_weight(norm_weight, 1e-6),
                out_proj,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel_size,
                key_dim,
                value_dim,
            },
            conv_dim,
        ))
    }

    fn fresh_gdn_cache(
        conv_dim: usize,
        conv_kernel: usize,
        num_v_heads: usize,
        head_k_dim: usize,
        head_v_dim: usize,
    ) -> Result<GdnLayerCache> {
        Ok(GdnLayerCache {
            conv_state: Tensor::zeros((1, conv_dim, conv_kernel), DType::F32, &Device::Cpu)?,
            recurrent_state: Tensor::zeros(
                (1, num_v_heads, head_k_dim, head_v_dim),
                DType::F32,
                &Device::Cpu,
            )?,
            seqlen_offset: 0,
            trail: None,
        })
    }

    #[test]
    fn zen8_gdn_hook_disabled_is_bit_exact_zero_diff() -> Result<()> {
        let hidden = 16;
        let num_k_heads = 2;
        let num_v_heads = 2;
        let head_k_dim = 8;
        let head_v_dim = 8;
        let conv_kernel = 4;
        let vocab = 24;

        let (gdn, conv_dim) = build_synthetic_gdn_layer(
            hidden,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
        )?;
        let mut cache_base =
            fresh_gdn_cache(conv_dim, conv_kernel, num_v_heads, head_k_dim, head_v_dim)?;
        let mut cache_hook =
            fresh_gdn_cache(conv_dim, conv_kernel, num_v_heads, head_k_dim, head_v_dim)?;

        let mut disabled_hook = Zen8GdnForwardHook::new(Zen8RuntimeConfig::disabled())?;
        assert!(!disabled_hook.is_enabled());

        let x_prefill = det_tensor(4 * hidden, 201, 0.5)?.reshape((1, 4, hidden))?;
        let x_decode = det_tensor(hidden, 202, 0.5)?.reshape((1, 1, hidden))?;
        let lm_head_w = det_tensor(vocab * hidden, 203, 0.4)?.reshape((vocab, hidden))?;

        // Prefill
        let y_base_pre = gdn.forward(&x_prefill, &mut cache_base)?;
        let y_hook_pre =
            gdn.forward_with_zen8_hook(&x_prefill, &mut cache_hook, Some((&mut disabled_hook, 0)))?;
        assert_eq!(max_abs_diff_tensor(&y_base_pre, &y_hook_pre)?, 0.0);
        assert_eq!(
            max_abs_diff_tensor(&cache_base.recurrent_state, &cache_hook.recurrent_state)?,
            0.0
        );
        assert_eq!(
            max_abs_diff_tensor(&cache_base.conv_state, &cache_hook.conv_state)?,
            0.0
        );

        // Decode
        let y_base_dec = gdn.forward(&x_decode, &mut cache_base)?;
        let y_hook_dec =
            gdn.forward_with_zen8_hook(&x_decode, &mut cache_hook, Some((&mut disabled_hook, 0)))?;
        assert_eq!(max_abs_diff_tensor(&y_base_dec, &y_hook_dec)?, 0.0);
        assert_eq!(
            max_abs_diff_tensor(&cache_base.recurrent_state, &cache_hook.recurrent_state)?,
            0.0
        );

        // Pre-lm_head residual & adapt chunk must be exact no-ops
        let h_eff = disabled_hook.apply_pre_lm_head_residual_tensor(&y_hook_dec)?;
        assert_eq!(max_abs_diff_tensor(&y_base_dec, &h_eff)?, 0.0);

        let h_2d = y_hook_pre.reshape((4, hidden))?;
        let adapt = disabled_hook.adapt_pre_lm_head_chunk_tensors(
            &h_2d,
            &[1, 3, 5, 7],
            &lm_head_w,
            None,
        )?;
        assert!(adapt.is_none());

        let logits_base = y_base_dec.reshape((1, hidden))?.matmul(&lm_head_w.t()?)?;
        let logits_hook = h_eff.reshape((1, hidden))?.matmul(&lm_head_w.t()?)?;
        assert_eq!(max_abs_diff_tensor(&logits_base, &logits_hook)?, 0.0);
        Ok(())
    }

    #[test]
    fn zen8_gdn_hook_enabled_deltaproduct_and_ttt_e2e_executes_and_rolls_back_zero_drift(
    ) -> Result<()> {
        let hidden = 16;
        let num_k_heads = 2;
        let num_v_heads = 2;
        let head_k_dim = 8;
        let head_v_dim = 8;
        let conv_kernel = 4;
        let vocab = 16;

        let (gdn, conv_dim) = build_synthetic_gdn_layer(
            hidden,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel,
        )?;
        let mut cache =
            fresh_gdn_cache(conv_dim, conv_kernel, num_v_heads, head_k_dim, head_v_dim)?;

        let cfg = Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: Some(TttE2eConfig {
                d_model: hidden,
                d_hidden: 16,
                inner_steps: 12,
                kai_entropy_threshold: 0.85,
                kai_low_nll_floor: 0.01,
                kai_cross_half_probe: false,
                ..TttE2eConfig::default()
            }),
            deltaproduct: Some(DeltaProductConfig::rank2(
                num_v_heads,
                head_k_dim,
                head_v_dim,
            )),
            num_recurrent_layers: 1,
        };
        let mut hook = Zen8GdnForwardHook::new(cfg)?;
        let snap0 = hook.snapshot();

        let x_prefill = det_tensor(4 * hidden, 301, 0.6)?.reshape((1, 4, hidden))?;
        let x_decode = det_tensor(hidden, 302, 0.6)?.reshape((1, 1, hidden))?;
        let lm_head_w = det_tensor(vocab * hidden, 303, 1.5)?.reshape((vocab, hidden))?;
        let lm_head_before = lm_head_w.copy()?;

        // 1. Live rank-2 DeltaProduct execution through real GatedDeltaNet tensor path
        let y_pre = gdn.forward_with_zen8_hook(&x_prefill, &mut cache, Some((&mut hook, 0)))?;
        let y_dec = gdn.forward_with_zen8_hook(&x_decode, &mut cache, Some((&mut hook, 0)))?;
        assert_eq!(y_pre.dims(), &[1, 4, hidden]);
        assert_eq!(y_dec.dims(), &[1, 1, hidden]);
        assert_eq!(hook.session().deltaproduct_layers[0].seqlen_offset(), 5);
        assert!(hook.session().deltaproduct_layers[0].is_all_finite());

        let rep = hook
            .last_layer_report(0)
            .expect("layer 0 report should be recorded");
        assert_eq!(rep.rank_k_applied, 2);
        assert!(rep.total_writes_executed >= 2);
        assert!(rep.max_effective_alpha <= 1.0);

        // 2. Live TTT-E2E fast-weight adaptation + residual on real hanzo_ml::Tensor
        // Normalize hidden state to unit-RMS (matching qwen3_next final GemmaRmsNorm before lm_head)
        let rms_scale = usize_to_f64(hidden).sqrt();
        let h_chunk =
            (crate::models::gdn::l2_norm(&y_pre.reshape((4, hidden))?, 1e-6)? * rms_scale)?;
        let y_dec_normed = (crate::models::gdn::l2_norm(&y_dec, 1e-6)? * rms_scale)?;
        let targets = [2usize, 5, 9, 13];
        let adapt_rep = hook
            .adapt_pre_lm_head_chunk_tensors(&h_chunk, &targets, &lm_head_w, None)?
            .expect("TTT-E2E should return a report when enabled");
        assert!(
            adapt_rep.kai_gate.accepted,
            "structured chunk should pass Kai gate: {:?}",
            adapt_rep.kai_gate
        );
        assert!(
            adapt_rep.final_nll < adapt_rep.initial_nll,
            "TTT-E2E must reduce NLL: {} -> {}",
            adapt_rep.initial_nll,
            adapt_rep.final_nll
        );
        assert!(adapt_rep.param_delta_l2 > 0.0);

        // Frozen lm_head must be bit-exact untouched
        assert_eq!(max_abs_diff_tensor(&lm_head_before, &lm_head_w)?, 0.0);

        // Adapted pre-lm_head residual must modify hidden state cleanly
        let h_adapted = hook.apply_pre_lm_head_residual_tensor(&y_dec_normed)?;
        assert_eq!(h_adapted.dims(), y_dec_normed.dims());
        assert!(max_abs_diff_tensor(&y_dec_normed, &h_adapted)? > 1e-6);

        // Prefix-cache GDN snapshot export works on live DeltaProduct state
        let gdn_snaps = hook.export_gdn_prefix_snapshots(&Device::Cpu)?;
        assert_eq!(gdn_snaps.len(), 1);
        assert_eq!(gdn_snaps[0].seqlen_offset, 5);

        // 3. Atomic transactional rollback -> exact 0.0 drift across BOTH subsystems!
        hook.rollback(&snap0)?;
        let snap_after = hook.snapshot();
        assert_eq!(snap_after.sha256, snap0.sha256);
        assert_eq!(
            hook.session().deltaproduct_layers[0]
                .max_abs_diff_from_snapshot(&snap0.session.deltaproduct_layers[0]),
            0.0
        );
        assert_eq!(hook.session().deltaproduct_layers[0].seqlen_offset(), 0);
        let fw = hook.session().ttt_e2e.as_ref().unwrap();
        let fw_snap0 = snap0.session.ttt_e2e.as_ref().unwrap();
        assert_eq!(fw.max_abs_diff_from_snapshot(fw_snap0), 0.0);

        // After rollback to anchor W_0 (zero W2), residual tensor is exact 0.0
        let h_after_rb = hook.apply_pre_lm_head_residual_tensor(&y_dec_normed)?;
        assert_eq!(max_abs_diff_tensor(&y_dec_normed, &h_after_rb)?, 0.0);
        Ok(())
    }

    #[test]
    fn zen8_gdn_hook_rank1_matches_baseline_gdn_recurrence() -> Result<()> {
        let b = 1;
        let s = 3;
        let nh = 2;
        let dk = 8;
        let dv = 8;

        // Unit-normalized k (as GatedDeltaNet::forward produces via l2_norm)
        let q = det_tensor(b * s * nh * dk, 401, 0.5)?.reshape((b, s, nh, dk))?;
        let k_raw = det_tensor(b * s * nh * dk, 402, 0.5)?.reshape((b, s, nh, dk))?;
        let k = crate::models::gdn::l2_norm(&k_raw, 1e-6)?;
        let v = det_tensor(b * s * nh * dv, 403, 0.5)?.reshape((b, s, nh, dv))?;
        // Negative log-decay g <= 0 -> alpha = exp(g) in (0, 1]
        let g = (det_tensor(b * s * nh, 404, 0.1)?.abs()?.neg()?).reshape((b, s, nh))?;
        // beta in (0, 1)
        let beta = hanzo_nn::ops::sigmoid(&det_tensor(b * s * nh, 405, 0.8)?.reshape((b, s, nh))?)?;

        let mut state_base = Tensor::zeros((b, nh, dk, dv), DType::F32, &Device::Cpu)?;
        let mut state_dp = Tensor::zeros((b, nh, dk, dv), DType::F32, &Device::Cpu)?;

        let y_base = gated_delta_rule_recurrence(&q, &k, &v, &g, &beta, &mut state_base)?;

        let mut dp_cfg = DeltaProductConfig::rank2(nh, dk, dv);
        dp_cfg.rank_k = 1;
        dp_cfg.key_norm_eps = 1e-6;
        let cfg = Zen8RuntimeConfig {
            enabled: true,
            ttt_e2e: None,
            deltaproduct: Some(dp_cfg),
            num_recurrent_layers: 1,
        };
        let mut hook = Zen8GdnForwardHook::new(cfg)?;
        let y_dp = hook.recurrence_tensor(0, &q, &k, &v, &g, &beta, &mut state_dp)?;

        let out_diff = max_abs_diff_tensor(&y_base, &y_dp)?;
        let state_diff = max_abs_diff_tensor(&state_base, &state_dp)?;
        assert!(
            out_diff < 1e-5,
            "rank-1 DeltaProduct hook output should match baseline GDN (diff={out_diff})"
        );
        assert!(
            state_diff < 1e-5,
            "rank-1 DeltaProduct hook state should match baseline GDN (diff={state_diff})"
        );
        Ok(())
    }
}
