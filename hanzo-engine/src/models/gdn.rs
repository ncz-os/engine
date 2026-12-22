#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Shared Gated Delta Net (GDN) implementation for hybrid models.
//!
//! Used by both Qwen3 Next (text-only) and Qwen3.5 MoE (multimodal) models.

use hanzo_ml::{DType, Device, IndexOp, Module, Result, Tensor, D};
use hanzo_nn::Linear;
use hanzo_quant::{QuantMethod, QuantizedConfig, RowParallelLayer, ShardedVarBuilder};
use std::cell::Cell;
use std::sync::Arc;

thread_local! {
    static GRAPH_CAPTURE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// RAII guard marking that the current thread is recording a CUDA/ROCm decode graph.
/// During graph capture (which immediately follows the eager warmup step for the same token),
/// `RecurrentStatePool::seqlen_offset` has already been advanced by warmup and must neither trip
/// the continuing-step desync check nor be double-advanced during capture recording.
pub(crate) struct GraphCaptureGuard;

impl Drop for GraphCaptureGuard {
    fn drop(&mut self) {
        GRAPH_CAPTURE_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

#[allow(dead_code)]
pub(crate) fn enter_graph_capture() -> GraphCaptureGuard {
    GRAPH_CAPTURE_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
    GraphCaptureGuard
}

#[inline]
pub(crate) fn is_graph_capture_active() -> bool {
    GRAPH_CAPTURE_DEPTH.with(|d| d.get() > 0)
}

use crate::{
    device_map::DeviceMapper,
    kv_cache::{GdnDeltaTape, RecurrentStatePool, RecurrentTrail},
    utils::unvarbuilder::UnVarBuilder,
};

// ====================== GDN Config Trait ======================

/// Trait abstracting over config differences between Qwen3 Next and Qwen3.5 MoE.
#[allow(dead_code)]
pub trait GdnConfig {
    fn hidden_size(&self) -> usize;
    fn rms_norm_eps(&self) -> f64;
    fn linear_conv_kernel_dim(&self) -> usize;
    fn linear_key_head_dim(&self) -> usize;
    fn linear_value_head_dim(&self) -> usize;
    fn linear_num_key_heads(&self) -> usize;
    fn linear_num_value_heads(&self) -> usize;
    fn quantization_config(&self) -> &Option<QuantizedConfig>;

    fn linear_key_dim(&self) -> usize {
        self.linear_num_key_heads() * self.linear_key_head_dim()
    }
    fn linear_value_dim(&self) -> usize {
        self.linear_num_value_heads() * self.linear_value_head_dim()
    }
    fn linear_conv_dim(&self) -> usize {
        self.linear_key_dim() * 2 + self.linear_value_dim()
    }
}

// ====================== RMSNorm Gated ======================

/// The gate's activation: silu or sigmoid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Act {
    Silu,
    Sigmoid,
}

/// RMSNorm with gating: `rms_norm(x) * weight * act(gate)`, the norm taken before the gate
/// (`norm_before_gate=True`). The gate is silu
/// unless [`RmsNormGated::sigmoid`] switches it.
pub struct RmsNormGated {
    pub weight: Tensor,
    eps: f64,
    act: Act,
}

impl RmsNormGated {
    pub fn new(
        size: usize,
        eps: f64,
        vb: ShardedVarBuilder,
        isq_target_device: Option<&Device>,
    ) -> Result<Self> {
        let mut weight = vb.get(size, "weight")?;
        if let Some(target_dev) = isq_target_device {
            weight = weight.to_device(target_dev)?;
        }
        Ok(Self::from_weight(weight, eps))
    }

    /// Build directly from an already-materialized weight (e.g. a dequantized GGUF tensor).
    pub fn from_weight(weight: Tensor, eps: f64) -> Self {
        let weight = weight.to_dtype(DType::F32).unwrap_or(weight);
        Self {
            weight,
            eps,
            act: Act::Silu,
        }
    }

    /// Gate with `sigmoid(gate)`, as a GDN whose config sets `output_gate_type = "sigmoid"` does.
    pub fn sigmoid(self) -> Self {
        Self {
            act: Act::Sigmoid,
            ..self
        }
    }

    /// Whether the gate is `sigmoid(gate)` rather than `silu(gate)`; the fused cross-backend GDN mixer reads it.
    pub fn gates_with_sigmoid(&self) -> bool {
        self.act == Act::Sigmoid
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward(&self, x: &Tensor, gate: &Tensor) -> Result<Tensor> {
        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?.contiguous()?;
        let gate = gate.to_dtype(DType::F32)?;
        let weight = self.weight.to_dtype(DType::F32)?;
        let normed = hanzo_nn::ops::rms_norm(&x, &weight, self.eps as f32)?;
        let out = match self.act {
            Act::Silu => crate::ops::mul_and_act(&gate, &normed, crate::layers::Activation::Silu)?,
            Act::Sigmoid => normed.broadcast_mul(&sigmoid(&gate)?)?,
        };
        out.to_dtype(dtype)
    }
}

// ====================== GDN layer cache ======================

/// The state after each position of one forward, batch-major.
#[derive(Debug, Clone, Default)]
pub struct GdnTrail {
    pub conv: Vec<Tensor>,
    pub recurrent: Vec<Tensor>,
    /// Compact forward-replay tape (`S_0` + `(k, v, g, beta)`), replacing `seq_len` full
    /// `[B, H, K, V]` state snapshots during DFlash 2 / speculative verify.
    pub delta_tape: Option<GdnDeltaTape>,
}

/// Opt-in escape hatch (`HANZO_GDN_LEGACY_TRAIL=1`) to revert to materializing every
/// per-step `[B, H, K, V]` state snapshot instead of using compact forward-replay `DeltaTape`.
fn gdn_force_legacy_trail() -> bool {
    matches!(
        std::env::var("HANZO_GDN_LEGACY_TRAIL").as_deref(),
        Ok("1") | Ok("true") | Ok("on")
    )
}

#[derive(Debug)]
pub struct GdnLayerCache {
    /// Conv state: (batch, conv_dim, kernel_size)
    pub conv_state: Tensor,
    /// Recurrent state: (batch, num_v_heads, head_k_dim, head_v_dim)
    pub recurrent_state: Tensor,
    pub seqlen_offset: usize,
    /// `Some` asks `forward` to fill it.
    pub trail: Option<GdnTrail>,
}

#[allow(dead_code)]
impl GdnLayerCache {
    pub fn new(cfg: &dyn GdnConfig, dtype: DType, device: &Device) -> Result<Self> {
        let conv_dim = cfg.linear_conv_dim();
        let conv_state = Tensor::zeros((1, conv_dim, cfg.linear_conv_kernel_dim()), dtype, device)?;
        let recurrent_state = Tensor::zeros(
            (
                1,
                cfg.linear_num_value_heads(),
                cfg.linear_key_head_dim(),
                cfg.linear_value_head_dim(),
            ),
            dtype,
            device,
        )?;
        Ok(Self {
            conv_state,
            recurrent_state,
            seqlen_offset: 0,
            trail: None,
        })
    }

    pub fn reset(&mut self) -> Result<()> {
        self.conv_state = self.conv_state.zeros_like()?;
        self.recurrent_state = self.recurrent_state.zeros_like()?;
        self.seqlen_offset = 0;
        Ok(())
    }
}

impl GdnLayerCache {
    /// Note the conv state after each position of `inputs`, the raw conv inputs of this forward
    /// as (batch, seq, conv_dim). Call before the conv advances `conv_state`. No-op without a
    /// trail.
    pub fn trail_conv(&mut self, inputs: &Tensor) -> Result<()> {
        let Some(trail) = self.trail.as_mut() else {
            return Ok(());
        };
        // The conv state is the last `kernel` raw inputs, so the state after position `t` is a
        // window over the old state followed by the new inputs. Store zero-copy narrowed views
        // (rewind materializes only the single kept step if anything is rejected).
        let kernel = self.conv_state.dim(D::Minus1)?;
        let window = Tensor::cat(
            &[
                &self.conv_state.to_dtype(inputs.dtype())?,
                &inputs.transpose(1, 2)?,
            ],
            D::Minus1,
        )?;
        trail.conv = (0..inputs.dim(1)?)
            .map(|t| window.narrow(D::Minus1, t + 1, kernel))
            .collect::<Result<_>>()?;
        Ok(())
    }

    /// The gated delta rule over this cache's recurrent state, recording a compact `GdnDeltaTape`
    /// (`S_0` + `(k, v, g, beta)`) when a trail was asked for so speculative verify avoids writing
    /// `seq_len` full `[B, H, K, V]` state snapshots (`16×` less memory traffic at `S=16`).
    pub fn recurrence(
        &mut self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
    ) -> Result<Tensor> {
        let Some(trail) = self.trail.as_mut() else {
            return gated_delta_rule_recurrence(q, k, v, g, beta, &mut self.recurrent_state);
        };
        let seq_len = q.dim(1)?;
        if seq_len > 0 && !gdn_force_legacy_trail() {
            let base_state = self.recurrent_state.copy()?;
            let out = gated_delta_rule_recurrence(q, k, v, g, beta, &mut self.recurrent_state)?;
            trail.recurrent.clear();
            trail.delta_tape = Some(GdnDeltaTape {
                base_state,
                k: k.clone(),
                v: v.clone(),
                g: g.clone(),
                beta: beta.clone(),
                seq_len,
            });
            return Ok(out);
        }
        if !gdn_force_portable() && seq_len > 0 {
            if let Some((out, rec_trail)) =
                recurrence_dsl_with_trail(q, k, v, g, beta, &mut self.recurrent_state)?
            {
                trail.recurrent = rec_trail;
                trail.delta_tape = None;
                return Ok(out);
            }
        }
        // Portable fallback: one position at a time, copying the state after each.
        trail.recurrent = Vec::with_capacity(seq_len);
        trail.delta_tape = None;
        let mut ys = Vec::with_capacity(seq_len);
        for t in 0..seq_len {
            let at = |x: &Tensor| x.narrow(1, t, 1)?.contiguous();
            ys.push(gated_delta_rule_recurrence(
                &at(q)?,
                &at(k)?,
                &at(v)?,
                &at(g)?,
                &at(beta)?,
                &mut self.recurrent_state,
            )?);
            trail.recurrent.push(self.recurrent_state.copy()?);
        }
        Tensor::cat(&ys, 1)
    }
}

impl Clone for GdnLayerCache {
    fn clone(&self) -> Self {
        Self {
            conv_state: self.conv_state.clone(),
            recurrent_state: self.recurrent_state.clone(),
            seqlen_offset: self.seqlen_offset,
            trail: self.trail.clone(),
        }
    }
}

// ====================== Pooled state ======================

/// The pool slots one forward reads and writes.
pub enum PoolSlots<'a> {
    /// One sequence at a host-known slot, `offset` tokens in. Access is constant-offset
    /// `narrow`/`slice_set` with no device sync, which keeps the decode step capturable by a
    /// CUDA/HIP graph.
    One { slot: usize, offset: usize },
    /// A batch: `device` lists the slots on the pool's device for the gather; `host` is the same
    /// list, read for the offsets and the scatter so a batched step never waits on the device to
    /// learn its own slot numbers (a `to_vec1` here stalled every recurrent layer of the step).
    Many { device: &'a Tensor, host: &'a [u32] },
}

impl<'a> PoolSlots<'a> {
    /// The batch's slots from the hybrid cache's device list and its host mirror.
    pub fn many(device: Option<&'a Tensor>, host: Option<&'a [u32]>) -> Result<Self> {
        match (device, host) {
            (Some(device), Some(host)) => Ok(Self::Many { device, host }),
            _ => hanzo_ml::bail!("missing recurrent state indices"),
        }
    }
}

/// Run `forward` over pooled state: load the batch's slots, let it advance them, write them back.
/// With `trail` the pool also keeps the state after each position, so a partly accepted verify can
/// rewind. Without it the pool's previous trail is dropped, since it no longer matches the state.
pub fn forward_pooled(
    pool: &mut RecurrentStatePool,
    slots: PoolSlots<'_>,
    layer_idx: usize,
    trail: bool,
    forward: impl FnOnce(&mut GdnLayerCache) -> Result<Tensor>,
) -> Result<Tensor> {
    forward_pooled_masked(pool, slots, layer_idx, trail, None, forward)
}

/// Like [`forward_pooled`], with an optional per-batch-row `active_rows` mask for mixed-pass
/// looped forwards (e.g. a batch combining a `passes = 1` row with a `passes = 3` row on pass
/// `p >= 1`).
///
/// Inactive rows (`active_rows[b] == false`) never mutate their backing pool slots, never advance
/// their `seqlen_offsets`, and never pollute the active rows' phase (`effective_offset`). For
/// single-sequence continuing steps (`PoolSlots::One { offset > 0 }`), verifies that the pool's
/// tracked `seqlen_offset` matches `offset` so a stale higher-pass bank can never silently run
/// out of sync.
pub fn forward_pooled_masked(
    pool: &mut RecurrentStatePool,
    slots: PoolSlots<'_>,
    layer_idx: usize,
    trail: bool,
    active_rows: Option<&[bool]>,
    forward: impl FnOnce(&mut GdnLayerCache) -> Result<Tensor>,
) -> Result<Tensor> {
    let capturing = is_graph_capture_active();
    let (slot_ids, start_offsets) = match &slots {
        PoolSlots::One { slot, offset } => {
            let pool_offset = pool.get_seqlen_offset(*slot);
            if *offset > 0 && !capturing && pool_offset != *offset {
                hanzo_ml::bail!(
                    "Hybrid layer {layer_idx}: recurrent state desync on slot {slot} (pool_offset={pool_offset}, seqlen_offset={offset})"
                );
            }
            (vec![*slot as u32], vec![*offset])
        }
        PoolSlots::Many { host, .. } => {
            let offsets: Vec<usize> = host
                .iter()
                .map(|&id| pool.get_seqlen_offset(id as usize))
                .collect();
            (host.to_vec(), offsets)
        }
    };
    if slot_ids.is_empty() {
        hanzo_ml::bail!("Hybrid recurrent state indices are empty.");
    }
    if let Some(mask) = active_rows {
        if mask.len() != slot_ids.len() {
            hanzo_ml::bail!(
                "Hybrid layer {layer_idx}: active_rows len {} does not match batch len {}",
                mask.len(),
                slot_ids.len()
            );
        }
    }
    let is_active = |row: usize| active_rows.is_none_or(|mask| mask[row]);
    let has_inactive = active_rows.is_some_and(|mask| mask.iter().any(|&a| !a));
    pool.ensure_materialized()?;
    // A layer forward reads `cache.conv_state` as carried history whenever `cache.seqlen_offset > 0`,
    // and zero-pads its left edge when `cache.seqlen_offset == 0`. When a new sequence (`offset == 0`)
    // shares a forward with a continuing one (`offset > 0`), reset every active `offset == 0` slot to
    // exact zeros and run the batch with `effective_offset > 0`: fresh rows carry all-zero history and
    // zero recurrent state (mathematically identical to zero-padding), while continuing rows keep
    // their live state and each slot advances independently from its own starting offset.
    let has_zero = start_offsets
        .iter()
        .enumerate()
        .any(|(row, &o)| is_active(row) && o == 0);
    let has_nonzero = start_offsets
        .iter()
        .enumerate()
        .any(|(row, &o)| is_active(row) && o > 0);
    if has_zero && has_nonzero {
        for (row, (&id, &offset)) in slot_ids.iter().zip(&start_offsets).enumerate() {
            if is_active(row) && offset == 0 {
                pool.reset_slot(id as usize)?;
            }
        }
    }
    let effective_offset = if has_nonzero {
        start_offsets
            .iter()
            .enumerate()
            .filter_map(|(row, &o)| is_active(row).then_some(o))
            .max()
            .unwrap_or(0)
    } else {
        start_offsets
            .iter()
            .enumerate()
            .find_map(|(row, &o)| is_active(row).then_some(o))
            .unwrap_or(0)
    };
    // Never use a zero-copy in-place narrow view when any row is inactive: an in-place GDN kernel
    // would overwrite the inactive row's backing pool slot directly.
    let contiguous_range = match &slots {
        PoolSlots::Many { host, .. } if !has_inactive && !pool.conv_state.device().is_cuda() => {
            contiguous_slot_range(host)
        }
        _ => None,
    };
    let (conv_state, recurrent_state) = match (&slots, contiguous_range) {
        (PoolSlots::One { slot, .. }, _) if !has_inactive => (
            pool.conv_state.narrow(0, *slot, 1)?,
            pool.recurrent_state.narrow(0, *slot, 1)?,
        ),
        (PoolSlots::One { slot, .. }, _) => (
            pool.conv_state.narrow(0, *slot, 1)?.copy()?,
            pool.recurrent_state.narrow(0, *slot, 1)?.copy()?,
        ),
        (PoolSlots::Many { .. }, Some((start, len))) => (
            pool.conv_state.narrow(0, start, len)?,
            pool.recurrent_state.narrow(0, start, len)?,
        ),
        (PoolSlots::Many { device, .. }, None) => (
            pool.gather_conv_state(device)?,
            pool.gather_recurrent_state(device)?,
        ),
    };
    let mut cache = GdnLayerCache {
        conv_state,
        recurrent_state,
        seqlen_offset: effective_offset,
        trail: (trail && !has_inactive).then(GdnTrail::default),
    };
    let out = forward(&mut cache)?;

    // A state the cache still holds in the pool's storage was left alone or updated in place (a
    // kernel writing its state back into the view it was given, perhaps returning a reshape of
    // it; a conv-only pool's empty state). There is nothing to copy, and `slice_set` cannot copy
    // a tensor onto its own storage.
    let conv = !shares_storage(&cache.conv_state, &pool.conv_state);
    let recurrent = !shares_storage(&cache.recurrent_state, &pool.recurrent_state);
    if has_inactive {
        let conv_dt = pool.conv_state.dtype();
        let rec_dt = pool.recurrent_state.dtype();
        for (row, &slot_idx) in slot_ids.iter().enumerate() {
            if !is_active(row) {
                continue;
            }
            if conv {
                let row_conv = cache
                    .conv_state
                    .narrow(0, row, 1)?
                    .contiguous()?
                    .to_dtype(conv_dt)?;
                pool.conv_state.slice_set(&row_conv, 0, slot_idx as usize)?;
            }
            if recurrent {
                let row_rec = cache
                    .recurrent_state
                    .narrow(0, row, 1)?
                    .contiguous()?
                    .to_dtype(rec_dt)?;
                pool.recurrent_state
                    .slice_set(&row_rec, 0, slot_idx as usize)?;
            }
        }
    } else {
        match (&slots, contiguous_range) {
            (PoolSlots::One { slot, .. }, _) => {
                if conv {
                    let conv = cache.conv_state.to_dtype(pool.conv_state.dtype())?;
                    pool.conv_state.slice_set(&conv.contiguous()?, 0, *slot)?;
                }
                if recurrent {
                    let state = cache
                        .recurrent_state
                        .to_dtype(pool.recurrent_state.dtype())?;
                    pool.recurrent_state
                        .slice_set(&state.contiguous()?, 0, *slot)?;
                }
            }
            (PoolSlots::Many { .. }, Some((start, _))) => {
                if conv {
                    let conv = cache.conv_state.to_dtype(pool.conv_state.dtype())?;
                    pool.conv_state.slice_set(&conv.contiguous()?, 0, start)?;
                }
                if recurrent {
                    let state = cache
                        .recurrent_state
                        .to_dtype(pool.recurrent_state.dtype())?;
                    pool.recurrent_state
                        .slice_set(&state.contiguous()?, 0, start)?;
                }
            }
            (PoolSlots::Many { device, host }, None) => {
                if conv {
                    pool.scatter_conv_state_indexed(device, host, &cache.conv_state)?;
                }
                if recurrent {
                    pool.scatter_recurrent_state_indexed(device, host, &cache.recurrent_state)?;
                }
            }
        }
    }
    let advanced = cache.seqlen_offset.saturating_sub(effective_offset);
    if !capturing {
        for (row, (&id, &offset)) in slot_ids.iter().zip(&start_offsets).enumerate() {
            if is_active(row) {
                pool.set_seqlen_offset(id as usize, offset + advanced);
            }
        }
    }
    pool.set_trail(cache.trail.map(|t| RecurrentTrail {
        slots: slot_ids,
        start_offsets,
        conv: t.conv,
        recurrent: t.recurrent,
        delta_tape: t.delta_tape,
    }));
    Ok(out)
}

/// Direct in-place pool-indexed forward for single-token `PoolSlots::Many` decode (`seq == 1`,
/// `trail == false`, continuing sequences `offset > 0`).
///
/// Hands the full `pool.conv_state` / `pool.recurrent_state` tensors plus GPU `slot_indices`
/// directly to `forward`, eliminating all gather/scatter VRAM traffic (~1–2 GB/tok at `B=8` across
/// 30 GDN layers) and keeping the step 100% CUDA-graph-capturable across arbitrary slot permutations.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
pub fn forward_pooled_direct(
    pool: &mut RecurrentStatePool,
    device_slots: &Tensor,
    host_slots: &[u32],
    layer_idx: usize,
    forward: impl FnOnce(&Tensor, &mut Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Tensor> {
    if host_slots.is_empty() {
        hanzo_ml::bail!("Hybrid recurrent state indices are empty.");
    }
    let start_offsets: Vec<usize> = host_slots
        .iter()
        .map(|&id| pool.get_seqlen_offset(id as usize))
        .collect();
    let first_offset = start_offsets[0];
    pool.ensure_materialized()?;
    if first_offset == 0 || start_offsets.iter().any(|&o| o == 0) {
        hanzo_ml::bail!(
            "Hybrid layer {layer_idx}: forward_pooled_direct requires continuing sequences (offset > 0)."
        );
    }
    let out = forward(&pool.conv_state, &mut pool.recurrent_state, device_slots)?;
    if !is_graph_capture_active() {
        for (&id, &offset) in host_slots.iter().zip(&start_offsets) {
            pool.set_seqlen_offset(id as usize, offset + 1);
        }
    }
    pool.set_trail(None);
    Ok(out)
}

/// Returns `Some((start, len))` when `slots` is a non-empty contiguous ascending run
/// `[start, start + 1, ..., start + len - 1]`, allowing a zero-copy `narrow` view on non-CUDA
/// backends instead of gather/scatter.
fn contiguous_slot_range(slots: &[u32]) -> Option<(usize, usize)> {
    let &first = slots.first()?;
    let start = first as usize;
    if slots
        .iter()
        .enumerate()
        .all(|(i, &s)| s as usize == start + i)
    {
        Some((start, slots.len()))
    } else {
        None
    }
}

/// Whether two tensors are views of one storage.
fn shares_storage(a: &Tensor, b: &Tensor) -> bool {
    let (a, _) = a.storage_and_layout();
    let (b, _) = b.storage_and_layout();
    std::ptr::eq(&*a, &*b)
}

// ====================== GDN math functions ======================

pub fn l2_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    // x * rsqrt(sum(x^2) + eps), expressed via the fused rms_norm kernel
    // (x * rsqrt(mean(x^2) + e) * w): w = 1/sqrt(n), e = eps/n makes it exact.
    // Cache the constant `1/sqrt(n)` weight per `(n, dtype, device)` so multi-token
    // GDN decode / speculative verify doesn't allocate 60 GPU buffers + 60 affine
    // kernels per forward pass (and stays CUDA-graph safe).
    static WEIGHT_CACHE: std::sync::OnceLock<
        std::sync::Mutex<
            std::collections::HashMap<(usize, DType, hanzo_ml::DeviceLocation), Tensor>,
        >,
    > = std::sync::OnceLock::new();
    let n = x.dim(D::Minus1)?;
    let dtype = x.dtype();
    let dev = x.device();
    let key = (n, dtype, dev.location());
    let weight = {
        let cache =
            WEIGHT_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = guard.get(&key).filter(|w| w.device().same_device(dev)) {
            w.clone()
        } else {
            let scale = (n as f64).sqrt().recip();
            let w = Tensor::ones(n, dtype, dev)?.affine(scale, 0.0)?;
            guard.insert(key, w.clone());
            w
        }
    };
    hanzo_nn::ops::rms_norm(&x.contiguous()?, &weight, (eps / n as f64) as f32)
}

pub fn softplus(x: &Tensor) -> Result<Tensor> {
    (Tensor::ones_like(x)? + x.exp()?)?.log()
}

pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    hanzo_nn::ops::sigmoid(x)
}

/// A/B knob: `ENGINE_GDN_PORTABLE=1` (or `GDN_FUSED_FALLBACK=1`) forces the portable ops-composed
/// scan on every backend, isolating the fused per-backend recurrence kernel's contribution. Default
/// (unset) uses the fused kernel where one exists. Read once, cached.
fn gdn_force_portable() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| {
        for key in [
            "ENGINE_GDN_PORTABLE",
            "ENGINE_GDN_FUSED_FALLBACK",
            "GDN_FUSED_FALLBACK",
            "HANZO_GDN_FUSED_FALLBACK",
        ] {
            if let Ok(v) = std::env::var(key) {
                return v != "0" && v != "false" && !v.is_empty();
            }
        }
        false
    })
}

/// Recurrent gated delta rule for prefill and decode. q,k: (b, s, v_heads, k_dim); v: (b, s,
/// v_heads, v_dim); g,beta: (b, s, v_heads); state: (b, v_heads, k_dim, v_dim), updated in place.
/// Returns (b, s, v_heads, v_dim). Single dispatch point: routes to the fused per-backend kernel
/// where one exists, else the portable scan (which also serves Vulkan/CPU). Dispatch is once per
/// call, so callers stay one backend-agnostic line at no per-element cost.
pub fn gated_delta_rule_recurrence(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let tracks_grad = q.track_op()
        || k.track_op()
        || v.track_op()
        || g.track_op()
        || beta.track_op()
        || state.track_op();
    if gdn_force_portable() || tracks_grad {
        return recurrence_portable(q, k, v, g, beta, state);
    }
    if let Some(out) = hanzo_ml::gdn::try_recurrence(q, k, v, g, beta, state, true)? {
        return Ok(out);
    }
    #[cfg(feature = "cuda")]
    if state.device().is_cuda() {
        return recurrence_cuda(q, k, v, g, beta, state);
    }
    #[cfg(feature = "metal")]
    if state.device().is_metal() {
        // seq==1 decode: skip the flatten/unflatten transposes, step the fused kernel in place.
        if q.dim(1)? == 1 && q.dim(0)? == 1 && state.dtype() == DType::F32 {
            return recurrence_metal_step(q, k, v, g, beta, state);
        }
        return recurrence_metal(q, k, v, g, beta, state);
    }
    #[cfg(feature = "rocm")]
    if state.device().is_rocm() {
        return recurrence_rocm(q, k, v, g, beta, state);
    }
    #[cfg(feature = "vulkan")]
    if state.device().is_vulkan()
        && q.dim(1)? == 1
        && state.dtype() == DType::F32
        && q.dim(3)? <= crate::vulkan::gdn::VULKAN_GDN_STEP_MAX_K
    {
        return recurrence_vulkan_step(q, k, v, g, beta, state);
    }
    recurrence_portable(q, k, v, g, beta, state)
}

/// Native Vulkan single decode step (seq==1) fallback when canonical DSL does not apply.
#[cfg(feature = "vulkan")]
fn recurrence_vulkan_step(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (b, _s, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;
    let bh = b * nh;
    let scale = 1.0 / (kd as f64).sqrt();
    let q = (q.reshape((bh, kd))?.to_dtype(DType::F32)? * scale)?.contiguous()?;
    let k = k.reshape((bh, kd))?.to_dtype(DType::F32)?.contiguous()?;
    let v = v.reshape((bh, vd))?.to_dtype(DType::F32)?.contiguous()?;
    let g = g.reshape(bh)?.to_dtype(DType::F32)?.contiguous()?;
    let beta = beta.reshape(bh)?.to_dtype(DType::F32)?.contiguous()?;
    let mut s = state.reshape((bh, kd, vd))?;
    let y = crate::vulkan::gdn::gdn_step_vulkan(&q, &k, &v, &g, &beta, &mut s)?;
    *state = s.reshape((b, nh, kd, vd))?;
    y.reshape((b, 1, nh, vd))
}

/// Flatten (b, s, heads, dim) -> (b*heads, s, dim) in f32 contiguous, the layout the fused
/// CUDA/Metal kernels expect. state (b, heads, k, v) flattens to (b*heads, k, v) the same way.
#[cfg(any(feature = "cuda", feature = "metal", feature = "rocm"))]
fn recurrence_flatten(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let (b, s, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;
    let bh = b * nh;
    let scale = 1.0 / (kd as f64).sqrt();
    let seq_dim = |t: &Tensor, d: usize| -> Result<Tensor> {
        if s == 1 {
            return t.to_dtype(DType::F32)?.contiguous()?.reshape((bh, 1, d));
        }
        t.transpose(1, 2)?
            .contiguous()?
            .to_dtype(DType::F32)?
            .reshape((bh, s, d))?
            .contiguous()
    };
    let scalar = |t: &Tensor| -> Result<Tensor> {
        if s == 1 {
            return t.to_dtype(DType::F32)?.contiguous()?.reshape((bh, 1));
        }
        t.to_dtype(DType::F32)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((bh, s))?
            .contiguous()
    };
    Ok((
        (seq_dim(q, kd)? * scale)?,
        seq_dim(k, kd)?,
        seq_dim(v, vd)?,
        scalar(g)?,
        scalar(beta)?,
        state
            .to_dtype(DType::F32)?
            .reshape((bh, kd, vd))?
            .contiguous()?,
    ))
}

/// Reshape a fused kernel's (b*heads, s, v_dim) output back to (b, s, heads, v_dim), write the
/// (b*heads, k, v) state back into `state`, and restore the input dtype.
#[cfg(any(feature = "cuda", feature = "metal", feature = "rocm"))]
fn recurrence_unflatten(
    out_bh: &Tensor,
    state_flat: &Tensor,
    q: &Tensor,
    v: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (b, s, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;
    *state = state_flat
        .reshape((b, nh, kd, vd))?
        .to_dtype(state.dtype())?;
    if s == 1 {
        return out_bh.reshape((b, 1, nh, vd))?.to_dtype(q.dtype());
    }
    out_bh
        .reshape((b, nh, s, vd))?
        .transpose(1, 2)?
        .contiguous()?
        .to_dtype(q.dtype())
}

/// Fused ROCm recurrence: uses 2-stage layout-native Chunked WY GDN prefill (`chunk=16`,
/// `K=128`, `V=128`) for `seq_len >= 16` (skipping all transpose copies and saturating all CUs),
/// and falls back to `hanzo_ml::rocm_backend::gdn_scan_rocm` for decode / short sequences / other
/// head dims (or when `HANZO_GDN_ROCM_WY=0`).
#[cfg(feature = "rocm")]
fn recurrence_rocm(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (b, s_len, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;

    if s_len >= crate::rocm::gdn::WY_CHUNK
        && kd == 128
        && vd == 128
        && crate::rocm::gdn::rocm_wy_enabled()
    {
        let dtype = q.dtype();
        let q = q.to_dtype(DType::F32)?;
        let k = k.to_dtype(DType::F32)?;
        let v = v.to_dtype(DType::F32)?;
        let g = g.to_dtype(DType::F32)?;
        let beta = beta.to_dtype(DType::F32)?;
        let mut s = state
            .to_dtype(DType::F32)?
            .reshape((b * nh, kd, vd))?
            .contiguous()?;
        let out =
            crate::rocm::gdn::chunked_wy_gdn_recurrence_native(&q, &k, &v, &g, &beta, &mut s)?;
        *state = s.reshape((b, nh, kd, vd))?.to_dtype(state.dtype())?;
        return out.to_dtype(dtype);
    }

    let (qf, kf, vf, gf, bf, statef) = recurrence_flatten(q, k, v, g, beta, state)?;
    let out = hanzo_ml::rocm_backend::gdn_scan_rocm(&qf, &kf, &vf, &gf, &bf, &statef)?;
    recurrence_unflatten(&out, &statef, q, v, state)
}

/// Fused CUDA recurrence: chunked scan for prefill (seq >= 64), single-pass for short/decode.
#[cfg(feature = "cuda")]
fn recurrence_cuda(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    const CHUNK_THRESHOLD: usize = 64;
    let (b, s_len, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;

    // Layout-native prefill fast path: for K in {64,128} the fused kernel reads
    // q/k/v/g/beta straight out of the model's [B,S,H,D] layout, so we skip the
    // transpose+contiguous reshuffle (the large `ucopy_f32` copies) that
    // `recurrence_flatten` does. Only the (small) state is flattened to [B*H,K,V].
    if s_len >= CHUNK_THRESHOLD && (kd == 64 || kd == 128) {
        let dtype = q.dtype();
        let q = q.to_dtype(DType::F32)?;
        let k = k.to_dtype(DType::F32)?;
        let v = v.to_dtype(DType::F32)?;
        let g = g.to_dtype(DType::F32)?;
        let beta = beta.to_dtype(DType::F32)?;
        let mut s = state
            .to_dtype(DType::F32)?
            .reshape((b * nh, kd, vd))?
            .contiguous()?;
        let out = crate::cuda::gdn::chunked_gated_delta_rule_recurrence_native_cuda(
            &q, &k, &v, &g, &beta, &mut s,
        )?;
        *state = s.reshape((b, nh, kd, vd))?.to_dtype(state.dtype())?;
        return out.to_dtype(dtype);
    }

    let (q_bh, k_bh, v_bh, g_bh, beta_bh, mut s) = recurrence_flatten(q, k, v, g, beta, state)?;
    let out_bh = if q.dim(1)? >= CHUNK_THRESHOLD {
        crate::cuda::gdn::chunked_gated_delta_rule_recurrence_cuda(
            &q_bh, &k_bh, &v_bh, &g_bh, &beta_bh, &mut s,
        )?
    } else {
        crate::cuda::gdn::gated_delta_rule_recurrence_cuda(
            &q_bh, &k_bh, &v_bh, &g_bh, &beta_bh, &mut s,
        )?
    };
    recurrence_unflatten(&out_bh, &s, q, v, state)
}

/// Backend-independent canonical DSL GDN recurrence with per-step state-trail recording
/// (CUDA, Metal, ROCm, Vulkan) for transactional speculative rollback.
fn recurrence_dsl_with_trail(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Option<(Tensor, Vec<Tensor>)>> {
    if q.device().is_cpu() {
        return Ok(None);
    }
    let (b, s_len, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;
    if !matches!((kd, vd), (128, 128) | (64, 64)) {
        return Ok(None);
    }
    let scale = 1.0 / (kd as f64).sqrt();
    let seq_dim = |t: &Tensor, d: usize| -> Result<Tensor> {
        if s_len == 1 {
            return t.to_dtype(DType::F32)?.contiguous()?.reshape((b, nh, 1, d));
        }
        t.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)
    };
    let scalar = |t: &Tensor| -> Result<Tensor> {
        if s_len == 1 {
            return t.to_dtype(DType::F32)?.contiguous()?.reshape((b, nh, 1));
        }
        t.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)
    };
    let q_4d = (seq_dim(q, kd)? * scale)?;
    let k_4d = seq_dim(k, kd)?;
    let v_4d = seq_dim(v, vd)?;
    let g_3d = scalar(g)?;
    let beta_3d = scalar(beta)?;
    let mut s = state.to_dtype(DType::F32)?.contiguous()?;
    let Some((out_4d, trail_all)) =
        hanzo_ml::dflash2_qsa::try_gdn_scan_trail(&q_4d, &k_4d, &v_4d, &g_3d, &beta_3d, &mut s)?
    else {
        return Ok(None);
    };
    *state = s;
    let out = if s_len == 1 {
        out_4d.reshape((b, 1, nh, vd))?.to_dtype(q.dtype())?
    } else {
        out_4d.transpose(1, 2)?.contiguous()?.to_dtype(q.dtype())?
    };
    let states = (0..s_len)
        .map(|t| trail_all.narrow(0, t, 1)?.reshape((b, nh, kd, vd)))
        .collect::<Result<Vec<_>>>()?;
    Ok(Some((out, states)))
}

/// Fused Metal recurrence (mirrors the CUDA layout-native prefill path).
#[cfg(feature = "metal")]
fn recurrence_metal(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    const WY_NATIVE_THRESHOLD: usize = 16;
    const CHUNK_THRESHOLD: usize = 64;
    let (b, s_len, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;

    // Layout-native Chunked WY prefill fast path (`K=128, V=128, seq >= 16`):
    // reads q/k/v/g/beta directly in `[B, S, H, D]` and scales q in-kernel, eliminating
    // 6 full-tensor transpose+contiguous copies + `q * scale` per GDN layer.
    if s_len >= WY_NATIVE_THRESHOLD
        && kd == 128
        && vd == 128
        && crate::metal::gdn::metal_wy_enabled()
    {
        let dtype = q.dtype();
        let q = q.to_dtype(DType::F32)?;
        let k = k.to_dtype(DType::F32)?;
        let v = v.to_dtype(DType::F32)?;
        let g = g.to_dtype(DType::F32)?;
        let beta = beta.to_dtype(DType::F32)?;
        let mut s = state
            .to_dtype(DType::F32)?
            .reshape((b * nh, kd, vd))?
            .contiguous()?;
        let out = crate::metal::gdn::chunked_gated_delta_rule_recurrence_native_metal(
            &q, &k, &v, &g, &beta, &mut s,
        )?;
        *state = s.reshape((b, nh, kd, vd))?.to_dtype(state.dtype())?;
        return out.to_dtype(dtype);
    }

    let (q_bh, k_bh, v_bh, g_bh, beta_bh, mut s) = recurrence_flatten(q, k, v, g, beta, state)?;
    let out_bh = if s_len >= CHUNK_THRESHOLD {
        crate::metal::gdn::chunked_gated_delta_rule_recurrence_metal(
            &q_bh, &k_bh, &v_bh, &g_bh, &beta_bh, &mut s,
        )?
    } else {
        crate::metal::gdn::gated_delta_rule_recurrence_metal(
            &q_bh, &k_bh, &v_bh, &g_bh, &beta_bh, &mut s,
        )?
    };
    recurrence_unflatten(&out_bh, &s, q, v, state)
}

/// Native Metal single decode step (seq==1, batch==1). Mirrors `recurrence_vulkan_step`: cheap
/// reshapes (no transpose) into the [BH, ..] layout, applies the 1/sqrt(k_dim) q-scale, steps the
/// fused kernel with the state updated in place, and reshapes y back to (1, 1, v_heads, v_dim).
#[cfg(feature = "metal")]
fn recurrence_metal_step(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let (b, _s, nh, kd) = q.dims4()?;
    let vd = v.dim(D::Minus1)?;
    let bh = b * nh;
    let scale = 1.0 / (kd as f64).sqrt();
    let q = (q.reshape((bh, kd))?.to_dtype(DType::F32)? * scale)?.contiguous()?;
    let k = k.reshape((bh, kd))?.to_dtype(DType::F32)?.contiguous()?;
    let v = v.reshape((bh, vd))?.to_dtype(DType::F32)?.contiguous()?;
    let g = g.reshape(bh)?.to_dtype(DType::F32)?.contiguous()?;
    let beta = beta.reshape(bh)?.to_dtype(DType::F32)?.contiguous()?;
    let mut s = state.reshape((bh, kd, vd))?.contiguous()?;
    let y = crate::metal::gdn::gated_delta_rule_step_metal(&q, &k, &v, &g, &beta, &mut s)?;
    *state = s.reshape((b, nh, kd, vd))?.to_dtype(state.dtype())?;
    y.reshape((b, 1, nh, vd))
}

/// Portable f32 reference scan. Serves CPU, Vulkan, and any backend without a fused kernel.
pub(crate) fn recurrence_portable(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    let dtype = q.dtype();
    let k_head_dim = q.dim(D::Minus1)?;
    let scale = 1.0 / (k_head_dim as f64).sqrt();

    // Transpose to (batch, heads, seq, dim) and cast to f32
    let q = (q.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)? * scale)?;
    let k = k.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
    let v = v.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
    // g, beta: (batch, seq, heads) -> (batch, heads, seq)
    let g = g.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;
    let beta = beta.transpose(1, 2)?.contiguous()?.to_dtype(DType::F32)?;

    let seq_len = q.dim(2)?;
    let mut s = state.to_dtype(DType::F32)?;
    let mut outputs = Vec::with_capacity(seq_len);

    for i in 0..seq_len {
        // q_t, k_t: (batch, heads, k_dim); v_t: (batch, heads, v_dim)
        let q_t = q.i((.., .., i, ..))?;
        let k_t = k.i((.., .., i, ..))?;
        let v_t = v.i((.., .., i, ..))?;
        // g_t, beta_t: (batch, heads)
        let g_t = g.i((.., .., i))?;
        let beta_t = beta.i((.., .., i))?;

        // s = s * exp(g_t)
        let decay = g_t.exp()?.unsqueeze(D::Minus1)?.unsqueeze(D::Minus1)?;
        s = s.broadcast_mul(&decay)?;

        // kv_mem = (s * k_t[:,:,:,None]).sum(dim=2) -> (batch, heads, v_dim)
        let k_exp = k_t.unsqueeze(D::Minus1)?; // (batch, heads, k_dim, 1)
        let kv_mem = s.broadcast_mul(&k_exp)?.sum(2)?;

        // delta = (v_t - kv_mem) * beta_t[:,:,None]
        let beta_exp = beta_t.unsqueeze(D::Minus1)?;
        let delta = (v_t - kv_mem)?.broadcast_mul(&beta_exp)?;

        // s = s + k_t[:,:,:,None] * delta[:,:,None,:]
        let outer = k_exp.broadcast_mul(&delta.unsqueeze(2)?)?;
        s = (s + outer)?;

        // y_t = (s * q_t[:,:,:,None]).sum(dim=2) -> (batch, heads, v_dim)
        let q_exp = q_t.unsqueeze(D::Minus1)?;
        let y_t = s.broadcast_mul(&q_exp)?.sum(2)?;

        outputs.push(y_t);
    }

    *state = s.to_dtype(state.dtype())?;

    // Stack: (batch, heads, v_dim) * seq -> (batch, heads, seq, v_dim)
    let out = Tensor::stack(&outputs, 2)?;
    // Transpose back to (batch, seq, heads, v_dim)
    out.transpose(1, 2)?.contiguous()?.to_dtype(dtype)
}

// ====================== Gated Delta Net layer ======================

/// The two checkpoint layouts of the delta-net input projections, in the form each one is usable in.
pub enum GdnInProj {
    /// One interleaved grouped-head matrix per pair, which only exists dense.
    Merged { qkvz: Linear, ba: Linear },
    /// The HF section-major projections, kept quantized because nothing has to be re-indexed.
    Split {
        qkv: Arc<dyn QuantMethod>,
        z: Arc<dyn QuantMethod>,
        b: Arc<dyn QuantMethod>,
        a: Arc<dyn QuantMethod>,
    },
}

pub struct GatedDeltaNet {
    pub in_proj: GdnInProj,
    pub conv1d_weight: Tensor,
    pub dt_bias: Tensor,
    pub dt_bias_f32: Tensor,
    pub a_log: Tensor,
    pub neg_exp_a: Tensor,
    pub norm: RmsNormGated,
    pub out_proj: Arc<dyn QuantMethod>,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel_size: usize,
    pub key_dim: usize,
    pub value_dim: usize,
}

/// Whether to try merged weight names first or separate HF names with fallback.
pub enum GdnWeightMode {
    /// Only load merged weight names (in_proj_qkvz, in_proj_ba)
    MergedOnly,
    /// Try merged first, fall back to separate HF names (in_proj_qkv + in_proj_z, in_proj_b + in_proj_a)
    MergedWithFallback,
}

/// Rows produced by the conv state spliced onto the left of a continuation are context, not output.
fn trim_carried(out: &Tensor, carried: usize) -> Result<Tensor> {
    if carried == 0 {
        return Ok(out.clone());
    }
    let len = out.dim(1)?;
    out.narrow(1, carried, len - carried)
}

impl GatedDeltaNet {
    pub fn load(
        vb: ShardedVarBuilder,
        cfg: &dyn GdnConfig,
        mapper: &dyn DeviceMapper,
        layer_idx: usize,
        loading_isq: bool,
        comm: &Arc<hanzo_quant::Comm>,
        weight_mode: GdnWeightMode,
    ) -> Result<Self> {
        let isq_target_device = if loading_isq {
            mapper.device_for(layer_idx, false).cloned()
        } else {
            None
        };

        let num_k_heads = cfg.linear_num_key_heads();
        let num_v_heads = cfg.linear_num_value_heads();
        let head_k_dim = cfg.linear_key_head_dim();
        let head_v_dim = cfg.linear_value_head_dim();
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_kernel_size = cfg.linear_conv_kernel_dim();
        let hidden_size = cfg.hidden_size();

        let vb_la = mapper.set_device(layer_idx, vb.pp("linear_attn"), loading_isq);

        // ISQ stages vb_la on the CPU and only moves what it claims; the input projections are not
        // ISQ targets and a QuantMethod cannot be moved after loading, so they load on the device.
        let vb_proj = mapper.set_device(layer_idx, vb.pp("linear_attn"), false);

        // ModelOpt ships in_proj_* as per-tensor FP8, which a raw get() hands to a matmul as fp8
        // bytes. Everything here goes through the quantized loader instead.
        let proj = |name: &str, out_dim: usize| -> Result<Arc<dyn QuantMethod>> {
            hanzo_quant::linear_no_bias(
                hidden_size,
                out_dim,
                cfg.quantization_config(),
                vb_proj.pp(name),
            )
        };
        let dense = |name: &str, out_dim: usize| -> Result<Linear> {
            Ok(Linear::new(
                proj(name, out_dim)?
                    .dequantize_w()?
                    .to_dtype(vb_la.dtype())?,
                None,
            ))
        };

        let merged = match weight_mode {
            GdnWeightMode::MergedOnly => true,
            GdnWeightMode::MergedWithFallback => {
                vb_la.contains_tensor("in_proj_qkvz.weight")
                    || vb_la.contains_tensor("in_proj_qkvz.weight_packed")
            }
        };
        let in_proj = if merged {
            GdnInProj::Merged {
                qkvz: dense("in_proj_qkvz", key_dim * 2 + value_dim * 2)?,
                ba: dense("in_proj_ba", num_v_heads * 2)?,
            }
        } else {
            GdnInProj::Split {
                qkv: proj("in_proj_qkv", key_dim * 2 + value_dim)?,
                z: proj("in_proj_z", value_dim)?,
                b: proj("in_proj_b", num_v_heads)?,
                a: proj("in_proj_a", num_v_heads)?,
            }
        };

        let conv_dim = key_dim * 2 + value_dim;
        let mut conv1d_weight = match vb_la.get((conv_dim, 1, conv_kernel_size), "conv1d.weight") {
            Ok(w) => w,
            Err(_) => vb_la
                .get((conv_dim, conv_kernel_size, 1), "conv1d.weight")?
                .transpose(1, 2)?
                .contiguous()?,
        };
        let mut dt_bias = vb_la.get(num_v_heads, "dt_bias")?;
        let mut a_log = vb_la.get(num_v_heads, "A_log")?;

        if let Some(ref target_dev) = isq_target_device {
            conv1d_weight = conv1d_weight.to_device(target_dev)?;
            dt_bias = dt_bias.to_device(target_dev)?;
            a_log = a_log.to_device(target_dev)?;
        }
        let dt_bias_f32 = dt_bias.to_dtype(DType::F32)?.contiguous()?;
        let neg_exp_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;

        let norm = RmsNormGated::new(
            head_v_dim,
            cfg.rms_norm_eps(),
            vb_la.pp("norm"),
            isq_target_device.as_ref(),
        )?;

        let out_proj = RowParallelLayer::new(
            value_dim,
            hidden_size,
            cfg.quantization_config(),
            false,
            comm,
            vb_la.pp("out_proj"),
        )?;

        Ok(Self {
            in_proj,
            conv1d_weight,
            dt_bias,
            dt_bias_f32,
            a_log,
            neg_exp_a,
            norm,
            out_proj,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel_size,
            key_dim,
            value_dim,
        })
    }

    /// Records what `load` reads back, so a UQFF residual round trips into the variant it came from.
    pub fn add_residual_tensors(&self, uvb_la: &UnVarBuilder) {
        match &self.in_proj {
            GdnInProj::Merged { qkvz, ba } => {
                uvb_la
                    .pp("in_proj_qkvz")
                    .add_tensor("weight", qkvz.weight().clone());
                uvb_la
                    .pp("in_proj_ba")
                    .add_tensor("weight", ba.weight().clone());
            }
            GdnInProj::Split { qkv, z, b, a } => {
                uvb_la.pp("in_proj_qkv").add(qkv);
                uvb_la.pp("in_proj_z").add(z);
                uvb_la.pp("in_proj_b").add(b);
                uvb_la.pp("in_proj_a").add(a);
            }
        }
        uvb_la.add_tensor("conv1d.weight", self.conv1d_weight.clone());
        uvb_la.add_tensor("dt_bias", self.dt_bias.clone());
        uvb_la.add_tensor("A_log", self.a_log.clone());
        uvb_la
            .pp("norm")
            .add_tensor("weight", self.norm.weight.clone());
    }

    /// (q, k, v) flat over key_dim/value_dim, z as (b, s, v_heads, head_v_dim), b and a as (b, s, v_heads).
    fn project_in(&self, x: &Tensor) -> Result<[Tensor; 6]> {
        let (batch_size, seq_len, _hidden) = x.dims3()?;
        let v_per_group = self.num_v_heads / self.num_k_heads;
        match &self.in_proj {
            GdnInProj::Merged { qkvz, ba } => {
                let v_group = v_per_group * self.head_v_dim;
                let group_size_qkvz = 2 * self.head_k_dim + 2 * v_group;
                let mixed_qkvz = qkvz.forward(x)?.reshape((
                    batch_size,
                    seq_len,
                    self.num_k_heads,
                    group_size_qkvz,
                ))?;
                let mixed_ba = ba.forward(x)?.reshape((
                    batch_size,
                    seq_len,
                    self.num_k_heads,
                    2 * v_per_group,
                ))?;
                Ok([
                    mixed_qkvz.narrow(D::Minus1, 0, self.head_k_dim)?.reshape((
                        batch_size,
                        seq_len,
                        self.key_dim,
                    ))?,
                    mixed_qkvz
                        .narrow(D::Minus1, self.head_k_dim, self.head_k_dim)?
                        .reshape((batch_size, seq_len, self.key_dim))?,
                    mixed_qkvz
                        .narrow(D::Minus1, 2 * self.head_k_dim, v_group)?
                        .reshape((batch_size, seq_len, self.value_dim))?,
                    mixed_qkvz
                        .narrow(D::Minus1, 2 * self.head_k_dim + v_group, v_group)?
                        .reshape((batch_size, seq_len, self.num_v_heads, self.head_v_dim))?,
                    mixed_ba.narrow(D::Minus1, 0, v_per_group)?.reshape((
                        batch_size,
                        seq_len,
                        self.num_v_heads,
                    ))?,
                    mixed_ba
                        .narrow(D::Minus1, v_per_group, v_per_group)?
                        .reshape((batch_size, seq_len, self.num_v_heads))?,
                ])
            }
            GdnInProj::Split { qkv, z, b, a } => {
                let qkv = qkv.forward(x)?;
                Ok([
                    qkv.narrow(D::Minus1, 0, self.key_dim)?,
                    qkv.narrow(D::Minus1, self.key_dim, self.key_dim)?,
                    qkv.narrow(D::Minus1, 2 * self.key_dim, self.value_dim)?,
                    z.forward(x)?.reshape((
                        batch_size,
                        seq_len,
                        self.num_v_heads,
                        self.head_v_dim,
                    ))?,
                    b.forward(x)?,
                    a.forward(x)?,
                ])
            }
        }
    }

    pub fn forward(&self, x: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        self.forward_with_zen8_hook(x, cache, None)
    }

    /// Forward pass with an optional Zen 8 [`crate::zen8::Zen8GdnForwardHook`].
    ///
    /// When `zen8_hook` is `None` or disabled (`!hook.is_enabled()`), runs the exact baseline
    /// Zen 7 `cache.recurrence` path with zero extra overhead and exact `0.0` numerical diff.
    pub fn forward_with_zen8_hook(
        &self,
        x: &Tensor,
        cache: &mut GdnLayerCache,
        zen8_hook: Option<(&mut crate::zen8::Zen8GdnForwardHook, usize)>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, _hidden) = x.dims3()?;
        let dtype = x.dtype();
        let v_per_group = self.num_v_heads / self.num_k_heads;

        let [q, k, v_flat, z, b, a] = self.project_in(x)?;

        // 1. Concatenate q, k, v for conv1d
        let mixed_qkv = Tensor::cat(&[&q, &k, &v_flat], D::Minus1)?;

        cache.trail_conv(&mixed_qkv)?;

        // 2. Apply causal conv1d (includes silu activation)
        let mixed_qkv = if cache.seqlen_offset > 0 && seq_len == 1 {
            self.causal_conv1d_update(&mixed_qkv, cache)?
        } else {
            self.causal_conv1d_full(&mixed_qkv, cache)?
        };

        // 3. Split back after conv and reshape to per-head
        let q = mixed_qkv.narrow(D::Minus1, 0, self.key_dim)?;
        let k = mixed_qkv.narrow(D::Minus1, self.key_dim, self.key_dim)?;
        let v = mixed_qkv.narrow(D::Minus1, self.key_dim * 2, self.value_dim)?;

        let q = q.reshape((batch_size, seq_len, self.num_k_heads, self.head_k_dim))?;
        let k = k.reshape((batch_size, seq_len, self.num_k_heads, self.head_k_dim))?;
        let v = v.reshape((batch_size, seq_len, self.num_v_heads, self.head_v_dim))?;

        // 4. Compute beta and g
        let (beta, g) =
            if let Some(pair) = hanzo_ml::gdn::try_gating(&b, &a, &self.a_log, &self.dt_bias)? {
                pair
            } else {
                #[cfg(feature = "cuda")]
                {
                    if b.device().is_cuda() {
                        let b_flat = b.contiguous()?.flatten_all()?;
                        let a_flat = a.contiguous()?.flatten_all()?;
                        let (beta_flat, g_flat) = crate::cuda::gdn::fused_gdn_gating_cuda(
                            &b_flat,
                            &a_flat,
                            &self.neg_exp_a,
                            &self.dt_bias_f32,
                        )?;
                        let shape = b.shape();
                        (beta_flat.reshape(shape)?, g_flat.reshape(shape)?)
                    } else {
                        self.compute_beta_g_cpu(&b, &a, dtype)?
                    }
                }
                #[cfg(feature = "metal")]
                {
                    if b.device().is_metal() {
                        let b_flat = b.contiguous()?.flatten_all()?;
                        let a_flat = a.contiguous()?.flatten_all()?;
                        let a_log_f32 = self.a_log.to_dtype(DType::F32)?.contiguous()?;
                        let (beta_flat, g_flat) = crate::metal::gdn::fused_gdn_gating_metal(
                            &b_flat,
                            &a_flat,
                            &a_log_f32,
                            &self.dt_bias_f32,
                        )?;
                        let shape = b.shape();
                        (beta_flat.reshape(shape)?, g_flat.reshape(shape)?)
                    } else {
                        self.compute_beta_g_cpu(&b, &a, dtype)?
                    }
                }
                #[cfg(not(any(feature = "cuda", feature = "metal")))]
                {
                    self.compute_beta_g_cpu(&b, &a, dtype)?
                }
            };

        // 5. If num_v_heads > num_k_heads, repeat_interleave q and k
        let (q, k) = if v_per_group > 1 {
            let q = q
                .unsqueeze(3)?
                .repeat((1, 1, 1, v_per_group, 1))?
                .reshape((batch_size, seq_len, self.num_v_heads, self.head_k_dim))?;
            let k = k
                .unsqueeze(3)?
                .repeat((1, 1, 1, v_per_group, 1))?
                .reshape((batch_size, seq_len, self.num_v_heads, self.head_k_dim))?;
            (q, k)
        } else {
            (q, k)
        };

        // 6. L2-normalize q and k
        let q = l2_norm(&q, 1e-6)?;
        let k = l2_norm(&k, 1e-6)?;

        // 7. Apply recurrence (zero-overhead opt-in Zen 8 DeltaProduct hook when active)
        let y = match zen8_hook {
            Some((hook, rec_layer_idx))
                if hook.is_enabled() && hook.config().deltaproduct_active() =>
            {
                hook.recurrence_tensor(
                    rec_layer_idx,
                    &q,
                    &k,
                    &v,
                    &g,
                    &beta,
                    &mut cache.recurrent_state,
                )?
            }
            _ => cache.recurrence(&q, &k, &v, &g, &beta)?,
        };

        cache.seqlen_offset += seq_len;

        // 8. Apply RMSNormGated
        let z_shape = z.shape().clone();
        let y = y.reshape(((), self.head_v_dim))?;
        let z = z.reshape(((), self.head_v_dim))?;
        let y = self.norm.forward(&y, &z)?;
        let y = y.reshape(z_shape)?;
        let y = y.reshape((batch_size, seq_len, self.value_dim))?;

        // 9. Output projection
        let y_proj = y;
        let res = self.out_proj.forward(&y_proj)?;
        Ok(res)
    }

    fn compute_beta_g_cpu(&self, b: &Tensor, a: &Tensor, dtype: DType) -> Result<(Tensor, Tensor)> {
        let beta = hanzo_nn::ops::sigmoid(b)?;
        let a_f = a.to_dtype(DType::F32)?;
        let dt_bias_expanded = self.dt_bias_f32.unsqueeze(0)?.unsqueeze(0)?;
        let g = self
            .neg_exp_a
            .unsqueeze(0)?
            .unsqueeze(0)?
            .broadcast_mul(&softplus(&a_f.broadcast_add(&dt_bias_expanded)?)?)?
            .to_dtype(dtype)?;
        Ok((beta, g))
    }

    /// Single-step causal conv1d update for decode.
    fn causal_conv1d_update(&self, x: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        let (_batch, seq_len, _conv_dim) = x.dims3()?;

        if seq_len == 1 {
            if let Some(out) =
                hanzo_ml::gdn::try_conv1d_step(x, &self.conv1d_weight, &mut cache.conv_state)?
            {
                return Ok(out);
            }
        }

        // Native Vulkan single decode step fallback when canonical DSL does not apply.
        #[cfg(feature = "vulkan")]
        if x.device().is_vulkan()
            && x.dtype() == DType::F32
            && x.dim(0)? == 1
            && x.dim(1)? == 1
            && self.conv_kernel_size <= crate::vulkan::gdn::VULKAN_GDN_CONV_MAX_K
        {
            let weight = self
                .conv1d_weight
                .squeeze(1)?
                .to_dtype(DType::F32)?
                .contiguous()?;
            let conv_dim = weight.dim(0)?;
            let x_flat = x.reshape(conv_dim)?.contiguous()?;
            let mut s = cache
                .conv_state
                .reshape((conv_dim, self.conv_kernel_size))?;
            let out = crate::vulkan::gdn::gdn_conv1d_step_vulkan(&mut s, &x_flat, &weight)?;
            cache.conv_state = s.reshape((1, conv_dim, self.conv_kernel_size))?;
            return out.reshape((1, 1, conv_dim));
        }

        let x_t = x.transpose(1, 2)?.contiguous()?;

        #[cfg(feature = "cuda")]
        if x_t.device().is_cuda() {
            let weight = self
                .conv1d_weight
                .squeeze(1)?
                .to_dtype(x_t.dtype())?
                .contiguous()?;
            let conv_state = cache.conv_state.contiguous()?;
            let (output, new_conv_state) = crate::cuda::gdn::causal_conv1d_cuda(
                &x_t,
                &weight,
                &conv_state,
                self.conv_kernel_size,
                true,
            )?;
            cache.conv_state = new_conv_state;
            return output.transpose(1, 2);
        }

        #[cfg(feature = "metal")]
        if x_t.device().is_metal() {
            let weight = self
                .conv1d_weight
                .squeeze(1)?
                .to_dtype(x_t.dtype())?
                .contiguous()?;
            let conv_state = cache.conv_state.contiguous()?;
            let (output, new_conv_state) = crate::metal::gdn::causal_conv1d_metal(
                &x_t,
                &weight,
                &conv_state,
                true,
                self.conv_kernel_size,
            )?;
            cache.conv_state = new_conv_state;
            return output.transpose(1, 2);
        }

        // CPU fallback
        let state_len = cache.conv_state.dim(2)?;
        let hidden_new = Tensor::cat(&[cache.conv_state.clone(), x_t], 2)?;
        let new_len = hidden_new.dim(2)?;
        cache.conv_state = hidden_new.narrow(2, new_len - state_len, state_len)?;

        let weight = self
            .conv1d_weight
            .squeeze(1)?
            .to_dtype(hidden_new.dtype())?;
        let mut conv_outputs = Vec::with_capacity(seq_len);
        let total_len = hidden_new.dim(2)?;
        for i in (total_len - seq_len)..total_len {
            let window =
                hidden_new.narrow(2, i + 1 - self.conv_kernel_size, self.conv_kernel_size)?;
            let out = window
                .broadcast_mul(&weight.unsqueeze(0)?)?
                .sum(D::Minus1)?;
            conv_outputs.push(out);
        }
        let out = Tensor::stack(&conv_outputs, 2)?;
        let out = hanzo_nn::ops::silu(&out)?;
        out.transpose(1, 2)
    }

    /// Full sequence causal conv1d for prefill.
    fn causal_conv1d_full(&self, x: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        let (batch_size, seq_len, conv_dim) = x.dims3()?;
        if hanzo_ml::quantized::dsl::select_impl(
            hanzo_ml::quantized::dsl::QkBackend::from_device(x.device()),
            hanzo_ml::quantized::dsl::QkOp::Gdn {
                seq_len,
                k_dim: 128,
                v_dim: 128,
            },
        ) == hanzo_ml::quantized::dsl::QkImpl::Dsl
        {
            let x_raw_t = x.transpose(1, 2)?.contiguous()?;
            if let Some((out_t, new_state)) = hanzo_ml::gdn::try_conv1d_stateful(
                &x_raw_t,
                &self.conv1d_weight,
                &cache.conv_state,
                cache.seqlen_offset > 0,
            )? {
                cache.conv_state = new_state;
                return out_t.transpose(1, 2)?.contiguous();
            }
        }
        // The full kernel has no conv_state argument and zero-pads its left edge, which is right
        // only at the start of a sequence. A continuation (a later prefill chunk, or a speculative
        // replay) must see the previous tokens, so splice them on and drop their outputs after.
        let carried = if cache.seqlen_offset > 0 {
            self.conv_kernel_size - 1
        } else {
            0
        };
        let x_t = if carried > 0 {
            let left = cache
                .conv_state
                .narrow(D::Minus1, 1, carried)?
                .to_dtype(x.dtype())?;
            Tensor::cat(&[&left, &x.transpose(1, 2)?], D::Minus1)?.contiguous()?
        } else {
            x.transpose(1, 2)?.contiguous()?
        };
        let seq_len = seq_len + carried;

        #[cfg(feature = "cuda")]
        if x_t.device().is_cuda() {
            let weight = self
                .conv1d_weight
                .squeeze(1)?
                .to_dtype(x_t.dtype())?
                .contiguous()?;
            let (output, new_conv_state) = crate::cuda::gdn::causal_conv1d_cuda(
                &x_t,
                &weight,
                &cache.conv_state,
                self.conv_kernel_size,
                false,
            )?;
            cache.conv_state = new_conv_state;
            return trim_carried(&output.transpose(1, 2)?, carried);
        }

        #[cfg(feature = "metal")]
        if x_t.device().is_metal() {
            let weight = self
                .conv1d_weight
                .squeeze(1)?
                .to_dtype(x_t.dtype())?
                .contiguous()?;
            let (output, new_conv_state) = crate::metal::gdn::causal_conv1d_metal(
                &x_t,
                &weight,
                &cache.conv_state,
                false,
                self.conv_kernel_size,
            )?;
            cache.conv_state = new_conv_state;
            return trim_carried(&output.transpose(1, 2)?, carried);
        }

        // CPU fallback
        let pad_width = self.conv_kernel_size.saturating_sub(seq_len);
        cache.conv_state = if pad_width > 0 {
            let zeros =
                Tensor::zeros((batch_size, conv_dim, pad_width), x_t.dtype(), x_t.device())?;
            Tensor::cat(&[zeros, x_t.clone()], 2)?
        } else {
            x_t.narrow(2, seq_len - self.conv_kernel_size, self.conv_kernel_size)?
        };

        let padded_t = Tensor::cat(
            &[
                Tensor::zeros(
                    (batch_size, conv_dim, self.conv_kernel_size - 1),
                    x_t.dtype(),
                    x_t.device(),
                )?,
                x_t,
            ],
            2,
        )?;

        let weight = self.conv1d_weight.squeeze(1)?.to_dtype(padded_t.dtype())?;

        let mut conv_outputs = Vec::with_capacity(seq_len);
        for i in 0..seq_len {
            let window = padded_t.narrow(2, i, self.conv_kernel_size)?;
            let out = window
                .broadcast_mul(&weight.unsqueeze(0)?)?
                .sum(D::Minus1)?;
            conv_outputs.push(out);
        }
        let out = Tensor::stack(&conv_outputs, 2)?;
        let out = hanzo_nn::ops::silu(&out)?;
        trim_carried(&out.transpose(1, 2)?, carried)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::kv_cache::RecurrentLayerConfig;
    use hanzo_quant::{QuantMethodConfig, UnquantLinear};

    // A kernel may write its state back into the tensor it was given; on the one-slot path that
    // tensor is a view of the pool, so there is nothing left to copy (the ROCm scan does this).
    #[test]
    fn pooled_forward_keeps_states_updated_in_place() -> Result<()> {
        let dev = Device::Cpu;
        let mut pool = RecurrentStatePool::new(
            RecurrentLayerConfig {
                conv_dim: 3,
                conv_width: 2,
                state_dims: vec![2],
                conv_dtype: DType::F32,
                state_dtype: DType::F32,
            },
            &dev,
        )?;
        let slot = pool.allocate().expect("a free slot");
        let out = forward_pooled(
            &mut pool,
            PoolSlots::One { slot, offset: 0 },
            0,
            false,
            |cache| {
                cache
                    .conv_state
                    .slice_set(&Tensor::ones((1, 3, 2), DType::F32, &dev)?, 0, 0)?;
                cache
                    .recurrent_state
                    .slice_set(&Tensor::full(2f32, (1, 2), &dev)?, 0, 0)?;
                // A kernel may return the state as a reshape of the view: a new tensor over the
                // same storage.
                cache.recurrent_state =
                    cache.recurrent_state.reshape((1, 2, 1))?.reshape((1, 2))?;
                cache.seqlen_offset += 1;
                Tensor::zeros(1, DType::F32, &dev)
            },
        )?;
        assert_eq!(out.dims(), [1]);
        let conv = pool
            .conv_state
            .narrow(0, slot, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let state = pool
            .recurrent_state
            .narrow(0, slot, 1)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(conv, vec![1.0; 6]);
        assert_eq!(state, vec![2.0; 2]);
        assert_eq!(pool.get_seqlen_offset(slot), 1);
        Ok(())
    }

    #[test]
    fn contiguous_slot_range_detection_and_pooled_parity() -> Result<()> {
        assert_eq!(contiguous_slot_range(&[]), None);
        assert_eq!(contiguous_slot_range(&[2]), Some((2, 1)));
        assert_eq!(contiguous_slot_range(&[0, 1, 2, 3]), Some((0, 4)));
        assert_eq!(contiguous_slot_range(&[3, 4, 5]), Some((3, 3)));
        assert_eq!(contiguous_slot_range(&[0, 2, 1]), None);
        assert_eq!(contiguous_slot_range(&[1, 1]), None);

        let dev = Device::Cpu;
        let cfg = RecurrentLayerConfig {
            conv_dim: 2,
            conv_width: 3,
            state_dims: vec![2],
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let mut pool_contig = RecurrentStatePool::new_with_capacity(cfg.clone(), &dev, 6)?;
        let mut pool_perm = RecurrentStatePool::new_with_capacity(cfg, &dev, 6)?;
        let c_slots = [1u32, 2, 3];
        let p_slots = [4u32, 0, 2];
        let c_dev = Tensor::from_slice(&c_slots, c_slots.len(), &dev)?;
        let p_dev = Tensor::from_slice(&p_slots, p_slots.len(), &dev)?;

        let step = |cache: &mut GdnLayerCache| -> Result<Tensor> {
            cache.conv_state = (&cache.conv_state + 1.5f64)?;
            cache.recurrent_state = (&cache.recurrent_state + 2.25f64)?;
            cache.seqlen_offset += 1;
            Ok(cache.recurrent_state.clone())
        };
        let y_c = forward_pooled(
            &mut pool_contig,
            PoolSlots::Many {
                device: &c_dev,
                host: &c_slots,
            },
            0,
            false,
            step,
        )?;
        let y_p = forward_pooled(
            &mut pool_perm,
            PoolSlots::Many {
                device: &p_dev,
                host: &p_slots,
            },
            0,
            false,
            step,
        )?;
        assert_eq!(
            y_c.flatten_all()?.to_vec1::<f32>()?,
            y_p.flatten_all()?.to_vec1::<f32>()?
        );
        for (&cs, &ps) in c_slots.iter().zip(&p_slots) {
            assert_eq!(
                pool_contig
                    .conv_state
                    .i(cs as usize)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                pool_perm
                    .conv_state
                    .i(ps as usize)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
            assert_eq!(
                pool_contig
                    .recurrent_state
                    .i(cs as usize)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
                pool_perm
                    .recurrent_state
                    .i(ps as usize)?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            );
            assert_eq!(pool_contig.get_seqlen_offset(cs as usize), 1);
            assert_eq!(pool_perm.get_seqlen_offset(ps as usize), 1);
        }
        assert_eq!(
            pool_contig
                .conv_state
                .i(0)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            vec![0.0; 6]
        );
        Ok(())
    }

    /// `forward_pooled_masked` must leave inactive rows' backing pool slots & offsets 100%
    /// bit-identical (preventing mixed-pass continuous batches from polluting lower-pass GDN
    /// banks), and `PoolSlots::One` must reject any continuing step whose pool offset lags behind
    /// `seqlen_offset`.
    #[test]
    fn forward_pooled_masked_isolates_inactive_rows_and_rejects_single_slot_desync() -> Result<()> {
        let dev = Device::Cpu;
        let Tiny {
            gdn,
            hidden,
            conv_dim,
            conv_kernel_size,
            state_dims,
        } = tiny_gdn(&dev)?;
        let cfg = RecurrentLayerConfig {
            conv_dim,
            conv_width: conv_kernel_size,
            state_dims: state_dims.to_vec(),
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let mut pool = RecurrentStatePool::new_with_capacity(cfg.clone(), &dev, 2)?;
        assert_eq!((pool.allocate(), pool.allocate()), (Some(0), Some(1)));

        // Single-slot desync guard: slot 0 is at offset 0, calling with offset 5 must fail fast.
        let x1 = Tensor::randn(0.0f32, 0.25, (1, 1, hidden), &dev)?;
        let err = forward_pooled_masked(
            &mut pool,
            PoolSlots::One { slot: 0, offset: 5 },
            12,
            false,
            None,
            |cache| gdn.forward(&x1, cache),
        )
        .err()
        .expect("continuing single-slot step with lagging pool offset must fail")
        .to_string();
        assert!(err.contains("recurrent state desync"), "{err}");

        // Masked batch `[inactive slot 0, active slot 1]`: slot 0 stays exact zeros at offset 0,
        // while slot 1 matches a standalone single-row forward bit-for-bit.
        let mut ref_pool = RecurrentStatePool::new_with_capacity(cfg, &dev, 1)?;
        assert_eq!(ref_pool.allocate(), Some(0));

        let x_a = Tensor::randn(0.0f32, 0.25, (1, 3, hidden), &dev)?;
        let x_b = Tensor::randn(0.0f32, 0.25, (1, 3, hidden), &dev)?;
        let x_batch = Tensor::cat(&[&x_a, &x_b], 0)?;
        let slots_dev = Tensor::new(&[0u32, 1u32], &dev)?;
        let out_batch = forward_pooled_masked(
            &mut pool,
            PoolSlots::Many {
                device: &slots_dev,
                host: &[0, 1],
            },
            40,
            false,
            Some(&[false, true]),
            |cache| gdn.forward(&x_batch, cache),
        )?;
        let out_ref = forward_pooled_masked(
            &mut ref_pool,
            PoolSlots::One { slot: 0, offset: 0 },
            40,
            false,
            None,
            |cache| gdn.forward(&x_b, cache),
        )?;

        assert_eq!(pool.get_seqlen_offset(0), 0);
        assert_eq!(pool.get_seqlen_offset(1), 3);
        assert!(pool
            .conv_state
            .i(0)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|&v| v == 0.0));
        assert!(pool
            .recurrent_state
            .i(0)?
            .flatten_all()?
            .to_vec1::<f32>()?
            .iter()
            .all(|&v| v == 0.0));

        let diff_out = (&out_batch.i(1)? - &out_ref.i(0)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        let diff_state = (&pool.recurrent_state.i(1)? - &ref_pool.recurrent_state.i(0)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()?;
        assert!(diff_out <= 1e-5, "active row output diverged: {diff_out}");
        assert!(
            diff_state <= 1e-5,
            "active row state diverged: {diff_state}"
        );
        Ok(())
    }

    /// Mixed new (`offset == 0`) and continuing (`offset > 0`) sequences sharing a `forward_pooled`
    /// call (both full GDN layers and conv-only side pools like Zen 7 layer 40 n-gram) must succeed
    /// with zero error and match separate single-sequence runs bit-for-bit across `seq_len = 1` and
    /// `seq_len > 1`, for both contiguous and permuted slot orders.
    #[test]
    fn forward_pooled_handles_mixed_new_and_continuing_sequences_bit_identically() -> Result<()> {
        let dev = Device::Cpu;
        let Tiny {
            gdn,
            hidden,
            conv_dim,
            conv_kernel_size,
            state_dims,
        } = tiny_gdn(&dev)?;
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
        };
        let cfg = RecurrentLayerConfig {
            conv_dim,
            conv_width: conv_kernel_size,
            state_dims: state_dims.to_vec(),
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };

        for &(seq_len, slots) in &[
            (1usize, [0u32, 1u32]), // contiguous: continuing slot 0 + fresh slot 1, decode len
            (4usize, [2u32, 0u32]), // permuted: continuing slot 2 + fresh slot 0, prefill len
            (4usize, [0u32, 2u32]), // permuted: fresh slot 0 first + continuing slot 2 second
        ] {
            let prompt_len = 5usize;
            let cont_slot = if slots == [0, 2] {
                2usize
            } else {
                slots[0] as usize
            };
            let fresh_slot = if slots == [0, 2] {
                0usize
            } else {
                slots[1] as usize
            };

            let x_prompt = synthetic(prompt_len * hidden, 101 + seq_len, &dev)?
                .reshape((1, prompt_len, hidden))?;
            let x_cont =
                synthetic(seq_len * hidden, 202 + seq_len, &dev)?.reshape((1, seq_len, hidden))?;
            let x_fresh =
                synthetic(seq_len * hidden, 303 + seq_len, &dev)?.reshape((1, seq_len, hidden))?;

            // Independent single-sequence reference runs.
            let mut ref_cont_pool = RecurrentStatePool::new_with_capacity(cfg.clone(), &dev, 4)?;
            forward_pooled(
                &mut ref_cont_pool,
                PoolSlots::One { slot: 0, offset: 0 },
                0,
                false,
                |c| gdn.forward(&x_prompt, c),
            )?;
            let ref_cont_out = forward_pooled(
                &mut ref_cont_pool,
                PoolSlots::One {
                    slot: 0,
                    offset: prompt_len,
                },
                0,
                false,
                |c| gdn.forward(&x_cont, c),
            )?;

            let mut ref_fresh_pool = RecurrentStatePool::new_with_capacity(cfg.clone(), &dev, 4)?;
            let ref_fresh_out = forward_pooled(
                &mut ref_fresh_pool,
                PoolSlots::One { slot: 0, offset: 0 },
                0,
                false,
                |c| gdn.forward(&x_fresh, c),
            )?;

            // Combined mixed-phase batch: prefill `cont_slot`, intentionally pollute `fresh_slot`
            // with stale non-zero bytes while its offset is 0 to verify `forward_pooled` resets it.
            let mut mixed_pool = RecurrentStatePool::new_with_capacity(cfg.clone(), &dev, 4)?;
            forward_pooled(
                &mut mixed_pool,
                PoolSlots::One {
                    slot: cont_slot,
                    offset: 0,
                },
                0,
                false,
                |c| gdn.forward(&x_prompt, c),
            )?;
            let dirty_conv = Tensor::full(9.5f32, (1, conv_dim, conv_kernel_size), &dev)?;
            mixed_pool
                .conv_state
                .slice_set(&dirty_conv, 0, fresh_slot)?;
            assert_eq!(mixed_pool.get_seqlen_offset(cont_slot), prompt_len);
            assert_eq!(mixed_pool.get_seqlen_offset(fresh_slot), 0);

            let x_batch = if slots[0] as usize == cont_slot {
                Tensor::cat(&[&x_cont, &x_fresh], 0)?
            } else {
                Tensor::cat(&[&x_fresh, &x_cont], 0)?
            };
            let idx_dev = Tensor::from_slice(&slots, slots.len(), &dev)?;
            let mixed_out = forward_pooled(
                &mut mixed_pool,
                PoolSlots::Many {
                    device: &idx_dev,
                    host: &slots,
                },
                40,
                false,
                |c| gdn.forward(&x_batch, c),
            )?;

            let (cont_row, fresh_row) = if slots[0] as usize == cont_slot {
                (0usize, 1usize)
            } else {
                (1usize, 0usize)
            };
            let got_cont_out = mixed_out.narrow(0, cont_row, 1)?;
            let got_fresh_out = mixed_out.narrow(0, fresh_row, 1)?;
            assert!(
                max_abs(&got_cont_out, &ref_cont_out)? < 1e-5,
                "continuing row output diverged for seq_len={seq_len} slots={slots:?}"
            );
            assert!(
                max_abs(&got_fresh_out, &ref_fresh_out)? < 1e-5,
                "fresh row output diverged for seq_len={seq_len} slots={slots:?}"
            );
            assert!(
                max_abs(
                    &mixed_pool.conv_state.narrow(0, cont_slot, 1)?,
                    &ref_cont_pool.conv_state.narrow(0, 0, 1)?,
                )? < 1e-5
            );
            assert!(
                max_abs(
                    &mixed_pool.conv_state.narrow(0, fresh_slot, 1)?,
                    &ref_fresh_pool.conv_state.narrow(0, 0, 1)?,
                )? < 1e-5
            );
            assert!(
                max_abs(
                    &mixed_pool.recurrent_state.narrow(0, cont_slot, 1)?,
                    &ref_cont_pool.recurrent_state.narrow(0, 0, 1)?,
                )? < 1e-5
            );
            assert!(
                max_abs(
                    &mixed_pool.recurrent_state.narrow(0, fresh_slot, 1)?,
                    &ref_fresh_pool.recurrent_state.narrow(0, 0, 1)?,
                )? < 1e-5
            );
            assert_eq!(
                mixed_pool.get_seqlen_offset(cont_slot),
                prompt_len + seq_len
            );
            assert_eq!(mixed_pool.get_seqlen_offset(fresh_slot), seq_len);
        }

        // Conv-only side pool (Zen 7 layer 40 n-gram layout: `state_dims = []`).
        let side_cfg = RecurrentLayerConfig {
            conv_dim: 4,
            conv_width: 3,
            state_dims: Vec::new(),
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let mut side_pool = RecurrentStatePool::new_with_capacity(side_cfg, &dev, 4)?;
        let live_hist = Tensor::full(3.0f32, (1, 4, 3), &dev)?;
        side_pool.conv_state.slice_set(&live_hist, 0, 0)?;
        side_pool.set_seqlen_offset(0, 12);
        let side_slots = [0u32, 1u32];
        let side_dev = Tensor::from_slice(&side_slots, side_slots.len(), &dev)?;
        let out = forward_pooled(
            &mut side_pool,
            PoolSlots::Many {
                device: &side_dev,
                host: &side_slots,
            },
            40,
            false,
            |cache| {
                assert!(cache.seqlen_offset > 0);
                let out = cache.conv_state.copy()?;
                cache.conv_state = (&cache.conv_state + 1.0f64)?;
                cache.seqlen_offset += 2;
                Ok(out)
            },
        )?;
        assert_eq!(out.i(0)?.flatten_all()?.to_vec1::<f32>()?, vec![3.0; 12]);
        assert_eq!(out.i(1)?.flatten_all()?.to_vec1::<f32>()?, vec![0.0; 12]);
        assert_eq!(side_pool.get_seqlen_offset(0), 14);
        assert_eq!(side_pool.get_seqlen_offset(1), 2);
        Ok(())
    }

    fn synthetic(n: usize, seed: usize, dev: &Device) -> Result<Tensor> {
        let v = (0..n)
            .map(|i| (((i * 2654435761 + seed * 40503) % 1009) as f32 / 504.0) - 1.0)
            .collect::<Vec<_>>();
        Tensor::from_vec(v, n, dev)
    }

    fn unquant(w: Tensor) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(UnquantLinear::new(
            QuantMethodConfig::Unquantized(Linear::new(w, None)),
        )?))
    }

    /// The gated RMSNorm with `norm_before_gate=True` and one group, in f64: each row is
    /// `x * rsqrt(mean(x²) + eps) * w * act(z)`.
    fn gated_norm_reference(x: &[f64], z: &[f64], w: &[f64], eps: f64, sigmoid: bool) -> Vec<f64> {
        let n = w.len();
        let mut out = Vec::with_capacity(x.len());
        for (xr, zr) in x.chunks(n).zip(z.chunks(n)) {
            let variance = xr.iter().map(|v| v * v).sum::<f64>() / n as f64;
            let inv = 1.0 / (variance + eps).sqrt();
            for ((a, g), wj) in xr.iter().zip(zr).zip(w) {
                let s = 1.0 / (1.0 + (-g).exp());
                let act = if sigmoid { s } else { g * s };
                out.push(a * inv * wj * act);
            }
        }
        out
    }

    /// Both gates against the reference: `from_weight` gates with silu, `.sigmoid()` with sigmoid.
    #[test]
    fn rms_norm_gated_matches_reference() -> Result<()> {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let dev = Device::Cpu;
        let (rows, n, eps) = (6usize, 128usize, 1e-6);
        let mut rng = StdRng::seed_from_u64(0x676e_6f72);
        let mut draw = |len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|_| rng.random_range(-scale..scale)).collect()
        };
        let (x, z, w) = (draw(rows * n, 2.0), draw(rows * n, 4.0), draw(n, 1.5));
        let wide = |v: &[f32]| v.iter().map(|&a| f64::from(a)).collect::<Vec<_>>();

        for sigmoid in [false, true] {
            let norm = RmsNormGated::from_weight(Tensor::from_vec(w.clone(), n, &dev)?, eps);
            let norm = if sigmoid { norm.sigmoid() } else { norm };
            let got = norm
                .forward(
                    &Tensor::from_vec(x.clone(), (rows, n), &dev)?,
                    &Tensor::from_vec(z.clone(), (rows, n), &dev)?,
                )?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let want = gated_norm_reference(&wide(&x), &wide(&z), &wide(&w), eps, sigmoid);
            let worst = got
                .iter()
                .zip(&want)
                .map(|(g, r)| (f64::from(*g) - r).abs() / r.abs().max(1e-3))
                .fold(0f64, f64::max);
            assert!(
                worst < 1e-5,
                "sigmoid={sigmoid}: max relative error {worst:.3e}"
            );
        }
        Ok(())
    }

    // The split projections and the merged grouped-head matrix must be the same linear map. The merge
    // recipe written out here is the HF layout's definition, not a call into the code under test.
    #[test]
    fn gdn_split_in_proj_matches_merged() -> Result<()> {
        let dev = Device::Cpu;
        let (num_k_heads, num_v_heads, head_k_dim, head_v_dim) = (2usize, 4usize, 6usize, 8usize);
        let (hidden, conv_kernel_size) = (10usize, 4usize);
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let v_per_group = num_v_heads / num_k_heads;
        let conv_dim = key_dim * 2 + value_dim;
        let rows = |n: usize, seed: usize| -> Result<Tensor> {
            synthetic(n * hidden, seed, &dev)?.reshape((n, hidden))
        };

        let qkv_w = rows(key_dim * 2 + value_dim, 1)?;
        let z_w = rows(value_dim, 2)?;
        let b_w = rows(num_v_heads, 3)?;
        let a_w = rows(num_v_heads, 4)?;

        let group = |t: &Tensor, per_head: usize| -> Result<Tensor> {
            t.reshape((num_k_heads, per_head, hidden))
        };
        let qkvz_w = Tensor::cat(
            &[
                group(&qkv_w.narrow(0, 0, key_dim)?, head_k_dim)?,
                group(&qkv_w.narrow(0, key_dim, key_dim)?, head_k_dim)?,
                group(
                    &qkv_w.narrow(0, key_dim * 2, value_dim)?,
                    v_per_group * head_v_dim,
                )?,
                group(&z_w, v_per_group * head_v_dim)?,
            ],
            1,
        )?
        .reshape((key_dim * 2 + value_dim * 2, hidden))?;
        let ba_w = Tensor::cat(&[group(&b_w, v_per_group)?, group(&a_w, v_per_group)?], 1)?
            .reshape((num_v_heads * 2, hidden))?;

        let conv1d_weight = synthetic(conv_dim * conv_kernel_size, 5, &dev)?.reshape((
            conv_dim,
            1,
            conv_kernel_size,
        ))?;
        let dt_bias = synthetic(num_v_heads, 6, &dev)?;
        let a_log = synthetic(num_v_heads, 7, &dev)?;
        let norm_weight = synthetic(head_v_dim, 8, &dev)?;
        let out_w = synthetic(hidden * value_dim, 9, &dev)?.reshape((hidden, value_dim))?;

        let build = |in_proj: GdnInProj| -> Result<GatedDeltaNet> {
            let dt_bias_f32 = dt_bias.to_dtype(DType::F32)?.contiguous()?;
            let neg_exp_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;
            Ok(GatedDeltaNet {
                in_proj,
                conv1d_weight: conv1d_weight.clone(),
                dt_bias: dt_bias.clone(),
                dt_bias_f32,
                a_log: a_log.clone(),
                neg_exp_a,
                norm: RmsNormGated::from_weight(norm_weight.clone(), 1e-6),
                out_proj: unquant(out_w.clone())?,
                num_k_heads,
                num_v_heads,
                head_k_dim,
                head_v_dim,
                conv_kernel_size,
                key_dim,
                value_dim,
            })
        };
        let merged = build(GdnInProj::Merged {
            qkvz: Linear::new(qkvz_w, None),
            ba: Linear::new(ba_w, None),
        })?;
        let split = build(GdnInProj::Split {
            qkv: unquant(qkv_w)?,
            z: unquant(z_w)?,
            b: unquant(b_w)?,
            a: unquant(a_w)?,
        })?;

        let fresh_cache = || -> Result<GdnLayerCache> {
            Ok(GdnLayerCache {
                conv_state: Tensor::zeros((1, conv_dim, conv_kernel_size), DType::F32, &dev)?,
                recurrent_state: Tensor::zeros(
                    (1, num_v_heads, head_k_dim, head_v_dim),
                    DType::F32,
                    &dev,
                )?,
                seqlen_offset: 0,
                trail: None,
            })
        };
        let mut merged_cache = fresh_cache()?;
        let mut split_cache = fresh_cache()?;
        let mut worst = 0f32;
        // Prefill then decode: the second step reads the conv and recurrent state the first one wrote.
        for (step, seq_len) in [5usize, 1].into_iter().enumerate() {
            let x = synthetic(seq_len * hidden, 20 + step, &dev)?.reshape((1, seq_len, hidden))?;
            let ym = merged
                .forward(&x, &mut merged_cache)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let ys = split
                .forward(&x, &mut split_cache)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(ym.len(), ys.len());
            worst = ym
                .iter()
                .zip(&ys)
                .fold(worst, |acc, (m, s)| acc.max((m - s).abs()));
        }
        eprintln!("[gdn split-vs-merged] max_abs={worst:.3e}");
        assert!(worst < 1e-5, "split != merged, max_abs={worst}");
        Ok(())
    }

    /// A prompt served in chunks must equal the same prompt served whole. The full conv kernel has
    /// no conv_state argument and zero-pads its left edge, so before the carry a second chunk
    /// convolved its first kernel_size-1 rows against zeros. Chunked prefill is the live path: a
    /// long prompt arrives in 4096-token pieces.
    #[test]
    fn gdn_chunked_prefill_matches_contiguous() -> Result<()> {
        let dev = Device::Cpu;
        let (num_k_heads, num_v_heads, head_k_dim, head_v_dim) = (2usize, 4usize, 6usize, 8usize);
        let (hidden, conv_kernel_size) = (10usize, 4usize);
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let v_per_group = num_v_heads / num_k_heads;
        let conv_dim = key_dim * 2 + value_dim;

        let qkvz_w = synthetic((key_dim * 2 + value_dim * 2) * hidden, 31, &dev)?
            .reshape((key_dim * 2 + value_dim * 2, hidden))?;
        let ba_w =
            synthetic(num_v_heads * 2 * hidden, 32, &dev)?.reshape((num_v_heads * 2, hidden))?;
        let dt_bias = synthetic(num_v_heads, 34, &dev)?;
        let dt_bias_f32 = dt_bias.to_dtype(DType::F32)?.contiguous()?;
        let a_log = synthetic(num_v_heads, 35, &dev)?;
        let neg_exp_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;
        let gdn = GatedDeltaNet {
            in_proj: GdnInProj::Merged {
                qkvz: Linear::new(qkvz_w, None),
                ba: Linear::new(ba_w, None),
            },
            conv1d_weight: synthetic(conv_dim * conv_kernel_size, 33, &dev)?.reshape((
                conv_dim,
                1,
                conv_kernel_size,
            ))?,
            dt_bias,
            dt_bias_f32,
            a_log,
            neg_exp_a,
            norm: RmsNormGated::from_weight(synthetic(head_v_dim, 36, &dev)?, 1e-6),
            out_proj: unquant(
                synthetic(hidden * value_dim, 37, &dev)?.reshape((hidden, value_dim))?,
            )?,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel_size,
            key_dim,
            value_dim,
        };
        let _ = v_per_group;

        let fresh = || -> Result<GdnLayerCache> {
            Ok(GdnLayerCache {
                conv_state: Tensor::zeros((1, conv_dim, conv_kernel_size), DType::F32, &dev)?,
                recurrent_state: Tensor::zeros(
                    (1, num_v_heads, head_k_dim, head_v_dim),
                    DType::F32,
                    &dev,
                )?,
                seqlen_offset: 0,
                trail: None,
            })
        };

        let total = 8usize;
        let x = synthetic(total * hidden, 38, &dev)?.reshape((1, total, hidden))?;

        let mut whole_cache = fresh()?;
        let whole = gdn.forward(&x, &mut whole_cache)?;

        // The split lands past kernel_size, so the second chunk's left edge is real context.
        let split_at = 5usize;
        let mut chunk_cache = fresh()?;
        let first = x.narrow(1, 0, split_at)?;
        gdn.forward(&first, &mut chunk_cache)?;
        chunk_cache.seqlen_offset += split_at;
        let second = x.narrow(1, split_at, total - split_at)?;
        let tail = gdn.forward(&second, &mut chunk_cache)?;

        let want: Vec<f32> = whole
            .narrow(1, split_at, total - split_at)?
            .flatten_all()?
            .to_vec1()?;
        let got: Vec<f32> = tail.flatten_all()?.to_vec1()?;
        assert_eq!(want.len(), got.len());
        let worst = want
            .iter()
            .zip(&got)
            .fold(0f32, |acc, (w, g)| acc.max((w - g).abs()));
        eprintln!("[gdn chunked-vs-contiguous] max_abs={worst:.3e}");
        assert!(
            worst < 1e-5,
            "chunked prefill != contiguous, max_abs={worst}"
        );
        Ok(())
    }

    /// A small merged-projection layer on synthetic weights, with the shapes its state takes.
    struct Tiny {
        gdn: GatedDeltaNet,
        hidden: usize,
        conv_dim: usize,
        conv_kernel_size: usize,
        state_dims: [usize; 3],
    }

    fn tiny_gdn(dev: &Device) -> Result<Tiny> {
        let (num_k_heads, num_v_heads, head_k_dim, head_v_dim) = (2usize, 4usize, 6usize, 8usize);
        let (hidden, conv_kernel_size) = (10usize, 4usize);
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let dt_bias = synthetic(num_v_heads, 54, dev)?;
        let dt_bias_f32 = dt_bias.to_dtype(DType::F32)?.contiguous()?;
        let a_log = synthetic(num_v_heads, 55, dev)?;
        let neg_exp_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;
        let gdn = GatedDeltaNet {
            in_proj: GdnInProj::Merged {
                qkvz: Linear::new(
                    synthetic((key_dim * 2 + value_dim * 2) * hidden, 51, dev)?
                        .reshape((key_dim * 2 + value_dim * 2, hidden))?,
                    None,
                ),
                ba: Linear::new(
                    synthetic(num_v_heads * 2 * hidden, 52, dev)?
                        .reshape((num_v_heads * 2, hidden))?,
                    None,
                ),
            },
            conv1d_weight: synthetic(conv_dim * conv_kernel_size, 53, dev)?.reshape((
                conv_dim,
                1,
                conv_kernel_size,
            ))?,
            dt_bias,
            dt_bias_f32,
            a_log,
            neg_exp_a,
            norm: RmsNormGated::from_weight(synthetic(head_v_dim, 56, dev)?, 1e-6),
            out_proj: unquant(
                synthetic(hidden * value_dim, 57, dev)?.reshape((hidden, value_dim))?,
            )?,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel_size,
            key_dim,
            value_dim,
        };
        Ok(Tiny {
            gdn,
            hidden,
            conv_dim,
            conv_kernel_size,
            state_dims: [num_v_heads, head_k_dim, head_v_dim],
        })
    }

    /// Speculative rollback restores a checkpoint and replays the accepted prefix in one forward.
    /// That wide continuation takes the full conv path plus the carried state, while decoding the same
    /// tokens one at a time takes the update path, so the two are independent implementations. Width 2
    /// sits below the kernel, where a wrong saved window hides from any check on the output alone.
    #[test]
    fn gdn_replay_after_rewind_matches_stepwise() -> Result<()> {
        let dev = Device::Cpu;
        let Tiny {
            gdn,
            hidden,
            conv_dim,
            conv_kernel_size,
            state_dims: [num_v_heads, head_k_dim, head_v_dim],
        } = tiny_gdn(&dev)?;
        let snapshot = |c: &GdnLayerCache| GdnLayerCache {
            conv_state: c.conv_state.clone(),
            recurrent_state: c.recurrent_state.clone(),
            seqlen_offset: c.seqlen_offset,
            trail: None,
        };
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
        };

        let (prompt_len, drafted, accepted) = (5usize, 4usize, 2usize);
        let all = synthetic((prompt_len + drafted) * hidden, 58, &dev)?.reshape((
            1,
            prompt_len + drafted,
            hidden,
        ))?;
        let draft = all.narrow(1, prompt_len, drafted)?;

        let mut cache = GdnLayerCache {
            conv_state: Tensor::zeros((1, conv_dim, conv_kernel_size), DType::F32, &dev)?,
            recurrent_state: Tensor::zeros(
                (1, num_v_heads, head_k_dim, head_v_dim),
                DType::F32,
                &dev,
            )?,
            seqlen_offset: 0,
            trail: None,
        };
        gdn.forward(&all.narrow(1, 0, prompt_len)?, &mut cache)?;
        cache.seqlen_offset = prompt_len;
        let checkpoint = snapshot(&cache);

        // advance over the whole draft, then roll back and replay only what was accepted
        gdn.forward(&draft, &mut cache)?;
        let mut replay = snapshot(&checkpoint);
        let replayed = gdn.forward(&draft.narrow(1, 0, accepted)?, &mut replay)?;

        let mut truth = snapshot(&checkpoint);
        let mut rows = Vec::with_capacity(accepted);
        for i in 0..accepted {
            truth.seqlen_offset = prompt_len + i;
            rows.push(gdn.forward(&draft.narrow(1, i, 1)?, &mut truth)?);
        }
        let stepwise = Tensor::cat(&rows, 1)?;

        let out = max_abs(&replayed, &stepwise)?;
        let conv = max_abs(&replay.conv_state, &truth.conv_state)?;
        let rec = max_abs(&replay.recurrent_state, &truth.recurrent_state)?;
        eprintln!(
            "[gdn replay-vs-stepwise] out={out:.3e} conv_state={conv:.3e} recurrent={rec:.3e}"
        );
        assert!(out < 1e-5, "replayed output != stepwise, max_abs={out}");
        assert!(
            conv < 1e-5,
            "replayed conv_state != stepwise, max_abs={conv}"
        );
        assert!(
            rec < 1e-5,
            "replayed recurrent_state != stepwise, max_abs={rec}"
        );
        Ok(())
    }

    /// A verify runs the anchor and every draft through the layer. Rejecting the tail and rewinding
    /// must leave the layer where plain decoding of the accepted tokens alone would: the same state,
    /// and the same output for every token after. Two sequences of different lengths share the
    /// forward, sit in slots that differ from their batch rows, and reject different amounts, so the
    /// drafts here are wrong on purpose.
    #[test]
    fn gdn_rewind_after_verify_matches_plain_decode() -> Result<()> {
        let dev = Device::Cpu;
        let Tiny {
            gdn,
            hidden,
            conv_dim,
            conv_kernel_size,
            state_dims,
        } = tiny_gdn(&dev)?;
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()
        };
        let run = |pool: &mut RecurrentStatePool, slots: &[u32], x: &Tensor, trail: bool| {
            let indices = Tensor::from_vec(slots.to_vec(), slots.len(), &dev)?;
            let slots = PoolSlots::Many {
                device: &indices,
                host: slots,
            };
            forward_pooled(pool, slots, 0, trail, |cache| gdn.forward(x, cache))
        };

        const VERIFY: usize = 4;
        // (slot, prompt length, tokens of the verify that were right). Batch order is `seqs` order.
        let seqs = [(1u32, 3usize, 3usize), (0u32, 5usize, 1usize)];
        let order: Vec<u32> = seqs.iter().map(|s| s.0).collect();
        let streams = seqs
            .iter()
            .map(|&(slot, prompt, _)| {
                synthetic((prompt + VERIFY) * hidden, 60 + slot as usize, &dev)?.reshape((
                    1,
                    prompt + VERIFY,
                    hidden,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let wrong = synthetic(seqs.len() * VERIFY * hidden, 70, &dev)?.reshape((
            seqs.len(),
            VERIFY,
            hidden,
        ))?;
        // The token each sequence truly decodes `step` tokens after its prompt.
        let truth = |row: usize, step: usize| streams[row].narrow(1, seqs[row].1 + step, 1);

        let prefilled = || -> Result<RecurrentStatePool> {
            let mut pool = RecurrentStatePool::new(
                RecurrentLayerConfig {
                    conv_dim,
                    conv_width: conv_kernel_size,
                    state_dims: state_dims.to_vec(),
                    conv_dtype: DType::F32,
                    state_dtype: DType::F32,
                },
                &dev,
            )?;
            assert_eq!((pool.allocate(), pool.allocate()), (Some(0), Some(1)));
            for (row, &(slot, prompt, _)) in seqs.iter().enumerate() {
                run(
                    &mut pool,
                    &[slot],
                    &streams[row].narrow(1, 0, prompt)?,
                    false,
                )?;
            }
            Ok(pool)
        };

        // Plain decode, one true token per step, keeping the outputs and the state after each.
        let mut plain = prefilled()?;
        let mut plain_out = Vec::with_capacity(VERIFY);
        let mut plain_state = Vec::with_capacity(VERIFY);
        for step in 0..VERIFY {
            let x = Tensor::cat(&[truth(0, step)?, truth(1, step)?], 0)?;
            plain_out.push(run(&mut plain, &order, &x, false)?);
            plain_state.push((plain.conv_state.copy()?, plain.recurrent_state.copy()?));
        }

        // One verify forward: each row is right for its first `kept` tokens, wrong after.
        let mut spec = prefilled()?;
        let rows = seqs
            .iter()
            .enumerate()
            .map(|(row, &(_, prompt, kept))| {
                Tensor::cat(
                    &[
                        streams[row].narrow(1, prompt, kept)?,
                        wrong.narrow(0, row, 1)?.narrow(1, kept, VERIFY - kept)?,
                    ],
                    1,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let verified = run(&mut spec, &order, &Tensor::cat(&rows, 0)?, true)?;

        for (row, &(slot, prompt, kept)) in seqs.iter().enumerate() {
            for step in 0..kept {
                let got = verified.narrow(0, row, 1)?.narrow(1, step, 1)?;
                let want = plain_out[step].narrow(0, row, 1)?;
                let err = max_abs(&got, &want)?;
                assert!(
                    err < 1e-5,
                    "verify row {row} step {step} != plain, max_abs={err}"
                );
            }

            spec.rewind(slot as usize, VERIFY - kept)?;

            assert_eq!(spec.get_seqlen_offset(slot as usize), prompt + kept);
            let (conv, recurrent) = &plain_state[kept - 1];
            let slot = slot as usize;
            let conv_err = max_abs(&spec.conv_state.i(slot)?, &conv.i(slot)?)?;
            let rec_err = max_abs(&spec.recurrent_state.i(slot)?, &recurrent.i(slot)?)?;
            eprintln!(
                "[gdn rewind] row {row} kept {kept}: conv={conv_err:.3e} recurrent={rec_err:.3e}"
            );
            assert!(
                conv_err < 1e-5,
                "rewound conv state != plain, max_abs={conv_err}"
            );
            assert!(
                rec_err < 1e-5,
                "rewound recurrent state != plain, max_abs={rec_err}"
            );
        }

        // The sequences now sit at different depths. Their next true tokens decode as plain did.
        let x = Tensor::cat(&[truth(0, seqs[0].2)?, truth(1, seqs[1].2)?], 0)?;
        let next = run(&mut spec, &order, &x, false)?;
        for (row, &(_, _, kept)) in seqs.iter().enumerate() {
            let err = max_abs(
                &next.narrow(0, row, 1)?,
                &plain_out[kept].narrow(0, row, 1)?,
            )?;
            assert!(
                err < 1e-5,
                "decode after rewind, row {row} != plain, max_abs={err}"
            );
        }
        Ok(())
    }

    // Scalar reimplementation of the Vulkan gdn_step.comp single-step math (one (bh, v) state column,
    // looping k). q is pre-scaled by the caller, exactly as gated_delta_rule_recurrence applies the
    // 1/sqrt(k_dim) scale internally and as our engine wrapper does before the kernel. State layout is
    // [bh][k][v] at k*v_dim + v, matching the CPU reference's (heads, k_dim, v_dim) contiguous order.
    #[allow(clippy::too_many_arguments)]
    fn gdn_step_scalar(
        q: &[f32],         // [bh, k]  (pre-scaled)
        k: &[f32],         // [bh, k]
        v: &[f32],         // [bh, v]
        g: &[f32],         // [bh]
        beta: &[f32],      // [bh]
        state: &mut [f32], // [bh, k, v]
        bh: usize,
        k_dim: usize,
        v_dim: usize,
    ) -> Vec<f32> {
        let mut out = vec![0f32; bh * v_dim];
        for b in 0..bh {
            let qk_base = b * k_dim;
            let state_base = b * k_dim * v_dim;
            let decay = g[b].exp();
            let beta_t = beta[b];
            for v_idx in 0..v_dim {
                let v_t = v[b * v_dim + v_idx];
                let mut s = vec![0f32; k_dim];
                let mut kv_mem = 0f32;
                for j in 0..k_dim {
                    let sj = state[state_base + j * v_dim + v_idx] * decay;
                    s[j] = sj;
                    kv_mem += sj * k[qk_base + j];
                }
                let delta = (v_t - kv_mem) * beta_t;
                let mut y_t = 0f32;
                for j in 0..k_dim {
                    let sj = s[j] + k[qk_base + j] * delta;
                    state[state_base + j * v_dim + v_idx] = sj;
                    y_t += sj * q[qk_base + j];
                }
                out[b * v_dim + v_idx] = y_t;
            }
        }
        out
    }

    // The Vulkan single-step kernel must reproduce gated_delta_rule_recurrence for seq_len==1. This
    // pins the shader's arithmetic against the portable reference on the CPU (the shader is a literal
    // GLSL transliteration of gdn_step_scalar), independent of any GPU.
    #[test]
    fn gdn_step_matches_reference_seq1() -> Result<()> {
        let dev = Device::Cpu;
        let heads = 4usize;
        let k_dim = 6usize;
        let v_dim = 5usize;

        // Deterministic pseudo-random inputs in [-1, 1]-ish ranges.
        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345 + 7) % 2000) as f32 / 1000.0) - 1.0)
                .collect()
        };

        // Reference tensors: q,k (1,1,heads,k_dim); v (1,1,heads,v_dim); g,beta (1,1,heads);
        // state (1,heads,k_dim,v_dim).
        let q_v = gen(heads * k_dim, 1);
        let k_v = gen(heads * k_dim, 2);
        let v_v = gen(heads * v_dim, 3);
        let g_v: Vec<f32> = gen(heads, 4).iter().map(|x| x * 0.5 - 0.5).collect(); // g < 0 (decay<1)
        let beta_v: Vec<f32> = gen(heads, 5).iter().map(|x| (x + 1.0) * 0.5).collect(); // [0,1]
        let state_v = gen(heads * k_dim * v_dim, 6);

        let q = Tensor::from_vec(q_v.clone(), (1, 1, heads, k_dim), &dev)?;
        let k = Tensor::from_vec(k_v.clone(), (1, 1, heads, k_dim), &dev)?;
        let v = Tensor::from_vec(v_v.clone(), (1, 1, heads, v_dim), &dev)?;
        let g = Tensor::from_vec(g_v.clone(), (1, 1, heads), &dev)?;
        let beta = Tensor::from_vec(beta_v.clone(), (1, 1, heads), &dev)?;
        let mut state_ref = Tensor::from_vec(state_v.clone(), (1, heads, k_dim, v_dim), &dev)?;

        let y_ref = gated_delta_rule_recurrence(&q, &k, &v, &g, &beta, &mut state_ref)?;
        let y_ref = y_ref.flatten_all()?.to_vec1::<f32>()?;
        let state_ref = state_ref.flatten_all()?.to_vec1::<f32>()?;

        // Shader-equivalent scalar path: q pre-scaled by 1/sqrt(k_dim) (the reference does this
        // internally; the engine wrapper does it before the kernel).
        let scale = 1.0 / (k_dim as f32).sqrt();
        let q_scaled: Vec<f32> = q_v.iter().map(|x| x * scale).collect();
        let mut state_shader = state_v.clone();
        let y_shader = gdn_step_scalar(
            &q_scaled,
            &k_v,
            &v_v,
            &g_v,
            &beta_v,
            &mut state_shader,
            heads,
            k_dim,
            v_dim,
        );

        for (a, b) in y_ref.iter().zip(y_shader.iter()) {
            assert!((a - b).abs() < 1e-5, "y mismatch: ref={a} shader={b}");
        }
        for (a, b) in state_ref.iter().zip(state_shader.iter()) {
            assert!((a - b).abs() < 1e-5, "state mismatch: ref={a} shader={b}");
        }
        Ok(())
    }

    // The Vulkan conv1d single-step kernel must reproduce causal_conv1d_update for seq_len==1 with a
    // conv_state of width k (drop oldest column, append x), including the silu. Pins that arithmetic
    // on the CPU; the shader is a literal transliteration.
    #[test]
    fn gdn_conv1d_step_matches_reference_seq1() -> Result<()> {
        let dev = Device::Cpu;
        let conv_dim = 7usize;
        let k = 4usize;

        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 2654435761 + seed * 40503 + 11) % 2000) as f32 / 1000.0) - 1.0)
                .collect()
        };
        let cs_v = gen(conv_dim * k, 1); // conv_state [conv_dim, k]
        let x_v = gen(conv_dim, 2); // new column [conv_dim]
        let w_v = gen(conv_dim * k, 3); // weight [conv_dim, k]

        // Reference: replicate causal_conv1d_update for seq=1 via tensor ops. conv_state (1,conv_dim,k),
        // x (1,1,conv_dim). window = [conv_state | x][:, :, 1..k+1]; out = silu(sum(window*weight)).
        let conv_state = Tensor::from_vec(cs_v.clone(), (1, conv_dim, k), &dev)?;
        let x_t = Tensor::from_vec(x_v.clone(), (1, conv_dim, 1), &dev)?;
        let weight = Tensor::from_vec(w_v.clone(), (conv_dim, k), &dev)?;
        let hidden = Tensor::cat(&[&conv_state, &x_t], 2)?; // (1, conv_dim, k+1)
        let window = hidden.narrow(2, 1, k)?; // (1, conv_dim, k)
        let out_ref = (window.clone() * weight.unsqueeze(0)?)?.sum(D::Minus1)?; // (1, conv_dim)
        let out_ref = hanzo_nn::ops::silu(&out_ref)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let new_state_ref = window.flatten_all()?.to_vec1::<f32>()?; // new conv_state == window

        // Shader-equivalent scalar path (matches gdn_conv1d_step.comp).
        let mut cs = cs_v.clone();
        let mut out_shader = vec![0f32; conv_dim];
        for c in 0..conv_dim {
            let base = c * k;
            let mut win = vec![0f32; k];
            for j in 0..k - 1 {
                win[j] = cs[base + j + 1];
            }
            win[k - 1] = x_v[c];
            let mut acc = 0f32;
            for j in 0..k {
                acc += win[j] * w_v[base + j];
            }
            out_shader[c] = acc / (1.0 + (-acc).exp());
            cs[base..(k + base)].copy_from_slice(&win[..k]);
        }

        for (a, b) in out_ref.iter().zip(out_shader.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "conv out mismatch: ref={a} shader={b}"
            );
        }
        for (a, b) in new_state_ref.iter().zip(cs.iter()) {
            assert!(
                (a - b).abs() < 1e-5,
                "conv state mismatch: ref={a} shader={b}"
            );
        }
        Ok(())
    }

    // Tiny prefill (seq>1) reproduction of the recurrence shape contract on a given device. Built so a
    // human can repro the qwen35moe Vulkan `unexpected rank, expected: 2, got: 1 ([2048])` prompt-step
    // crash in seconds instead of loading a 22GB GGUF. Inputs are constructed on CPU (deterministic,
    // identical per device) then moved to `dev`, so the CPU and Vulkan runs are bit-for-bit comparable.
    fn run_gdn_recurrence_shapes(dev: &Device) -> Result<()> {
        let (batch, nvh, hkd, hvd, seq) = (1usize, 4usize, 8usize, 4usize, 3usize);

        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345 + 7) % 2000) as f32 / 1000.0) - 1.0)
                .collect()
        };
        let on = |v: Vec<f32>, shape: (usize, usize, usize, usize)| -> Result<Tensor> {
            Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)
        };
        let on3 = |v: Vec<f32>, shape: (usize, usize, usize)| -> Result<Tensor> {
            Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)
        };

        let q = on(gen(batch * seq * nvh * hkd, 1), (batch, seq, nvh, hkd))?;
        let k = on(gen(batch * seq * nvh * hkd, 2), (batch, seq, nvh, hkd))?;
        let v = on(gen(batch * seq * nvh * hvd, 3), (batch, seq, nvh, hvd))?;
        let g = on3(
            gen(batch * seq * nvh, 4)
                .iter()
                .map(|x| x * 0.5 - 0.5)
                .collect(),
            (batch, seq, nvh),
        )?;
        let beta = on3(
            gen(batch * seq * nvh, 5)
                .iter()
                .map(|x| (x + 1.0) * 0.5)
                .collect(),
            (batch, seq, nvh),
        )?;
        let mut state = Tensor::from_vec(
            gen(batch * nvh * hkd * hvd, 6),
            (batch, nvh, hkd, hvd),
            &Device::Cpu,
        )?
        .to_device(dev)?;
        let state_shape_before = state.dims().to_vec();

        let y = gated_delta_rule_recurrence(&q, &k, &v, &g, &beta, &mut state)?;

        assert_eq!(
            y.dims(),
            &[batch, seq, nvh, hvd],
            "recurrence output rank/shape wrong on {dev:?}"
        );
        assert_eq!(
            state.dims(),
            state_shape_before.as_slice(),
            "recurrence mutated state shape on {dev:?}"
        );
        // Mirror the qwen35moe post-recurrence reshape (model step 8): collapse to (tokens, head_v_dim)
        // then read the rank. This is where the GGUF forward consumes the output, so it catches a
        // collapsed/extra dim escaping the recurrence as well as a bug inside it.
        let y2 = y.reshape(((), hvd))?;
        assert_eq!(
            y2.dims().len(),
            2,
            "post-recurrence reshape lost a dim on {dev:?}"
        );
        assert_eq!(
            y2.dims(),
            &[batch * seq * nvh, hvd],
            "post-recurrence shape wrong on {dev:?}"
        );

        // Force a readback so any deferred Vulkan dispatch actually executes (lazy backends can defer
        // the bad op until the buffer is read); also pins that the result is finite.
        let host = y.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
        assert_eq!(host.len(), batch * seq * nvh * hvd);
        assert!(
            host.iter().all(|x| x.is_finite()),
            "non-finite recurrence output on {dev:?}"
        );
        Ok(())
    }

    // CPU twin: must always pass. Directly comparable to the Vulkan test below.
    #[test]
    fn gdn_recurrence_cpu_shapes() -> Result<()> {
        run_gdn_recurrence_shapes(&Device::Cpu)
    }

    // `recurrence_portable` is the semantics of record for GDN, and hanzo-kernel's `gdn_scan` claims it
    // as its bit-exact target. That claim was only ever checked against the DSL's own oracle, so a drift
    // between the two repos could not be caught here. This closes the loop: same inputs, this crate's
    // scan vs `hanzo_kernel::gdn::gdn_scan_ref`, which `gdn_scan_cpu_bit_exact` gates the lowered kernel
    // against. Composing the two gives engine-portable == DSL-on-every-backend, which is the
    // precondition for GDN ever dispatching to the DSL (today ROCm has no fused arm and lands here, at
    // ~10 tensor launches per timestep).
    //
    // Layout: this crate takes (batch, seq, heads, dim) and scales q by 1/sqrt(k_dim) internally; the
    // oracle takes bh-major [bh, seq, dim] with bh = batch*heads and q pre-scaled. Hence the transpose
    // to (batch, heads, seq, dim) before flattening, and the explicit scale on the oracle's q.
    #[test]
    fn gdn_recurrence_portable_matches_dsl_oracle() -> Result<()> {
        let dev = Device::Cpu;
        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345 + 7) % 2000) as f32 / 1000.0) - 1.0)
                .collect()
        };
        let max_rel = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs() / x.abs().max(1e-4))
                .fold(0.0f32, f32::max)
        };
        // bh-major flatten of a (batch, seq, heads, ..) tensor, matching the oracle's indexing.
        let bh_major = |t: &Tensor| -> Result<Vec<f32>> {
            t.transpose(1, 2)?.contiguous()?.flatten_all()?.to_vec1()
        };
        // Decode, short prefill, a real prefill chunk at the shipping head dim, and non-square dims.
        for &(batch, nvh, hkd, hvd, seq) in &[
            (1usize, 4usize, 128usize, 128usize, 1usize),
            (1, 8, 128, 128, 7),
            (1, 4, 128, 128, 64),
            (2, 3, 48, 32, 40),
        ] {
            let q = Tensor::from_vec(
                gen(batch * seq * nvh * hkd, 1),
                (batch, seq, nvh, hkd),
                &dev,
            )?;
            let k = Tensor::from_vec(
                gen(batch * seq * nvh * hkd, 2),
                (batch, seq, nvh, hkd),
                &dev,
            )?;
            let v = Tensor::from_vec(
                gen(batch * seq * nvh * hvd, 3),
                (batch, seq, nvh, hvd),
                &dev,
            )?;
            // g < 0 (decay in (0,1]) and beta in [0,1] are the physical GDN gate ranges.
            let g = Tensor::from_vec(
                gen(batch * seq * nvh, 4)
                    .iter()
                    .map(|x| x * 0.5 - 0.5)
                    .collect::<Vec<_>>(),
                (batch, seq, nvh),
                &dev,
            )?;
            let beta = Tensor::from_vec(
                gen(batch * seq * nvh, 5)
                    .iter()
                    .map(|x| (x + 1.0) * 0.5)
                    .collect::<Vec<_>>(),
                (batch, seq, nvh),
                &dev,
            )?;
            let state0 = Tensor::from_vec(
                gen(batch * nvh * hkd * hvd, 6),
                (batch, nvh, hkd, hvd),
                &dev,
            )?;

            let mut s_port = state0.clone();
            let y_port = recurrence_portable(&q, &k, &v, &g, &beta, &mut s_port)?;

            let scale = 1.0f32 / (hkd as f32).sqrt();
            let q_ref: Vec<f32> = bh_major(&q)?.iter().map(|x| x * scale).collect();
            let mut s_ref = state0.flatten_all()?.to_vec1::<f32>()?;
            let y_ref = hanzo_kernel::gdn::gdn_scan_ref(
                &q_ref,
                &bh_major(&k)?,
                &bh_major(&v)?,
                &g.transpose(1, 2)?.contiguous()?.flatten_all()?.to_vec1()?,
                &beta
                    .transpose(1, 2)?
                    .contiguous()?
                    .flatten_all()?
                    .to_vec1()?,
                &mut s_ref,
                batch * nvh,
                seq,
                hkd,
                hvd,
            );

            let ry = max_rel(&bh_major(&y_port)?, &y_ref);
            let rs = max_rel(&s_port.flatten_all()?.to_vec1::<f32>()?, &s_ref);
            eprintln!(
                "[gdn portable-vs-dsl-oracle] b{batch} h{nvh} k{hkd} v{hvd} s{seq}  y_rel={ry:.2e} state_rel={rs:.2e}"
            );
            assert!(
                ry < 1e-4 && rs < 1e-4,
                "portable!=dsl oracle b{batch} h{nvh} k{hkd} v{hvd} s{seq} y_rel={ry} state_rel={rs}"
            );
        }
        Ok(())
    }

    // The fused CUDA recurrence (cuda/gdn.cu: tiled decode kernel for seq<64, warp-per-column prefill
    // kernel for seq>=64) must match the portable ops-composed scan bit-for-bit within f32 reorder.
    // This is the correctness gate for the fused-vs-ops-composed path the GDN_FUSED_FALLBACK knob
    // selects. Covers decode (seq=1 -> tiled), short prefill (seq=7 -> tiled), and a real prefill chunk
    // (seq=64 -> warp), at the shipping head dim 128. Skips cleanly with no CUDA device.
    #[cfg(feature = "cuda")]
    #[test]
    fn gdn_recurrence_cuda_matches_portable() -> Result<()> {
        let Some(dev) =
            crate::models::zen_dsl::test_device::cuda(0, "gdn_recurrence_cuda_matches_portable")?
        else {
            return Ok(());
        };
        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345 + 7) % 2000) as f32 / 1000.0) - 1.0)
                .collect()
        };
        let l2_norm_rows = |mut v: Vec<f32>, dim: usize| -> Vec<f32> {
            for chunk in v.chunks_exact_mut(dim) {
                let norm = chunk.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                for x in chunk {
                    *x /= norm;
                }
            }
            v
        };
        let max_rel = |a: &[f32], b: &[f32]| -> (f32, f32) {
            let mut mrel = 0.0f32;
            let mut mabs = 0.0f32;
            for (&x, &y) in a.iter().zip(b) {
                assert!(
                    x.is_finite() && y.is_finite(),
                    "non-finite GDN value: x={x} y={y}"
                );
                let ad = (x - y).abs();
                let rel = ad / x.abs().max(1e-2);
                if ad > mabs {
                    mabs = ad;
                }
                if rel > mrel {
                    mrel = rel;
                }
            }
            (mrel, mabs)
        };
        for &seed_off in &[0usize, 100usize] {
            for &(batch, nvh, hkd, hvd, seq) in &[
                (1usize, 4usize, 128usize, 128usize, 1usize),
                (1, 8, 128, 128, 7),
                (1, 4, 128, 128, 64),
            ] {
                let on4 = |v: Vec<f32>, s: (usize, usize, usize, usize)| -> Result<Tensor> {
                    Tensor::from_vec(v, s, &Device::Cpu)?.to_device(&dev)
                };
                let on3 = |v: Vec<f32>, s: (usize, usize, usize)| -> Result<Tensor> {
                    Tensor::from_vec(v, s, &Device::Cpu)?.to_device(&dev)
                };
                let q = on4(
                    gen(batch * seq * nvh * hkd, seed_off + 1),
                    (batch, seq, nvh, hkd),
                )?;
                // Real GDN inputs L2-normalize k per head so ||I - beta * k k^T|| <= 1
                // instead of exploding geometrically by ~42^seq over multi-step tests.
                let k = on4(
                    l2_norm_rows(gen(batch * seq * nvh * hkd, seed_off + 2), hkd),
                    (batch, seq, nvh, hkd),
                )?;
                let v = on4(
                    gen(batch * seq * nvh * hvd, seed_off + 3),
                    (batch, seq, nvh, hvd),
                )?;
                let g = on3(
                    gen(batch * seq * nvh, seed_off + 4)
                        .iter()
                        .map(|x| x * 0.5 - 0.5)
                        .collect(),
                    (batch, seq, nvh),
                )?;
                let beta = on3(
                    gen(batch * seq * nvh, seed_off + 5)
                        .iter()
                        .map(|x| (x + 1.0) * 0.5)
                        .collect(),
                    (batch, seq, nvh),
                )?;
                let state0 = Tensor::from_vec(
                    gen(batch * nvh * hkd * hvd, seed_off + 6),
                    (batch, nvh, hkd, hvd),
                    &Device::Cpu,
                )?
                .to_device(&dev)?;

                let mut s_fused = state0.copy()?;
                let y_fused = recurrence_cuda(&q, &k, &v, &g, &beta, &mut s_fused)?;
                let mut s_port = state0.copy()?;
                let y_port = recurrence_portable(&q, &k, &v, &g, &beta, &mut s_port)?;

                let yf = y_fused.flatten_all()?.to_vec1::<f32>()?;
                let yp = y_port.flatten_all()?.to_vec1::<f32>()?;
                let sf = s_fused.flatten_all()?.to_vec1::<f32>()?;
                let sp = s_port.flatten_all()?.to_vec1::<f32>()?;
                let (ry, ay) = max_rel(&yp, &yf);
                let (rs, as_) = max_rel(&sp, &sf);
                eprintln!(
                    "[gdn cuda-vs-portable] seed={seed_off} b{batch} h{nvh} k{hkd} v{hvd} s{seq}  y_rel={ry:.2e} (abs={ay:.2e}) state_rel={rs:.2e} (abs={as_:.2e})"
                );
                // Kernel builds with NVCC --use_fast_math (__expf + FMA contraction) vs portable F32.
                assert!(
                    ry < 1e-4 && rs < 1e-4,
                    "fused!=portable seed={seed_off} b{batch} s{seq} y_rel={ry} state_rel={rs}"
                );
            }
        }
        Ok(())
    }

    // Fast Vulkan reproduction of the qwen35moe prompt-step recurrence shape crash. Skips cleanly with
    // no GPU. Run on a ROCm box (evo) with:
    //   cargo test --features rocm -p hanzo-engine gdn_scan_rocm_matches_portable -- --nocapture
    #[test]
    #[cfg_attr(not(feature = "rocm"), ignore = "requires rocm feature")]
    fn gdn_scan_rocm_matches_portable() -> Result<()> {
        #[cfg(feature = "rocm")]
        {
            let Some(dev) =
                crate::models::zen_dsl::test_device::rocm(0, "gdn_scan_rocm_matches_portable")?
            else {
                return Ok(());
            };
            return run_gdn_scan_rocm_matches_portable(&dev);
        }
        #[cfg(not(feature = "rocm"))]
        {
            eprintln!("skip: built without the rocm feature");
            Ok(())
        }
    }

    #[cfg(feature = "rocm")]
    fn run_gdn_scan_rocm_matches_portable(dev: &Device) -> Result<()> {
        let (batch, nvh, hkd, hvd, seq) = (1usize, 4usize, 128usize, 128usize, 32usize);
        let gen = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 1103515245 + seed * 12345 + 7) % 2000) as f32 / 1000.0) - 1.0)
                .collect()
        };
        let on = |v: Vec<f32>, shape: (usize, usize, usize, usize)| -> Result<Tensor> {
            Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)
        };
        let on3 = |v: Vec<f32>, shape: (usize, usize, usize)| -> Result<Tensor> {
            Tensor::from_vec(v, shape, &Device::Cpu)?.to_device(dev)
        };
        // Production GDN always L2-normalizes q and k before recurrence so ||k||_2 = 1 and
        // (I - beta * k k^T) remains contraction-stable over 32 steps (unnormalized [-1,1]^128
        // has ||k||^2 ~ 43, amplifying 1-ULP FMA order differences exponentially).
        let q = l2_norm(
            &on(gen(batch * seq * nvh * hkd, 1), (batch, seq, nvh, hkd))?,
            1e-6,
        )?;
        let k = l2_norm(
            &on(gen(batch * seq * nvh * hkd, 2), (batch, seq, nvh, hkd))?,
            1e-6,
        )?;
        let v = on(gen(batch * seq * nvh * hvd, 3), (batch, seq, nvh, hvd))?;
        let g = on3(
            gen(batch * seq * nvh, 4)
                .iter()
                .map(|x| x * 0.5 - 0.5)
                .collect(),
            (batch, seq, nvh),
        )?;
        let beta = on3(
            gen(batch * seq * nvh, 5)
                .iter()
                .map(|x| (x + 1.0) * 0.5)
                .collect(),
            (batch, seq, nvh),
        )?;
        let cpu = |t: &Tensor| -> Result<Tensor> { t.to_device(&Device::Cpu) };
        let (qc, kc, vc, gc, bc) = (cpu(&q)?, cpu(&k)?, cpu(&v)?, cpu(&g)?, cpu(&beta)?);
        let sc = Tensor::from_vec(
            gen(batch * nvh * hkd * hvd, 6),
            (batch, nvh, hkd, hvd),
            &Device::Cpu,
        )?;
        let state_dev = sc.to_device(dev)?;

        let mut state_fused = state_dev.clone();
        let y_fused = gated_delta_rule_recurrence(&q, &k, &v, &g, &beta, &mut state_fused)?;
        let mut state_ref = sc.clone();
        let y_ref = recurrence_portable(&qc, &kc, &vc, &gc, &bc, &mut state_ref)?;

        let a = y_fused
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let b = y_ref.flatten_all()?.to_vec1::<f32>()?;
        let max_rel = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1e-3))
            .fold(0f32, f32::max);
        assert!(
            max_rel < 1e-4,
            "gdn_scan_rocm vs portable max_rel {max_rel}"
        );

        let sf = state_fused
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let sr = state_ref.flatten_all()?.to_vec1::<f32>()?;
        let state_rel = sf
            .iter()
            .zip(&sr)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1e-3))
            .fold(0f32, f32::max);
        assert!(
            state_rel < 1e-4,
            "gdn_scan_rocm state divergence {state_rel}"
        );
        Ok(())
    }

    // no GPU. Run on a Vulkan box with:
    //   cargo test --features vulkan -p hanzo-engine gdn_recurrence_vulkan_shapes -- --nocapture --include-ignored
    #[test]
    #[cfg_attr(not(feature = "vulkan"), ignore = "requires vulkan feature")]
    fn gdn_recurrence_vulkan_shapes() -> Result<()> {
        #[cfg(feature = "vulkan")]
        {
            let Ok(dev) = Device::new_vulkan(0) else {
                eprintln!("skip: no vulkan device");
                return Ok(());
            };
            return run_gdn_recurrence_shapes(&dev);
        }
        #[cfg(not(feature = "vulkan"))]
        {
            eprintln!("skip: built without the vulkan feature");
            Ok(())
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gdn_recurrence_cuda_trail_matches_step_loop() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for &(b, s, nh, kd, vd) in &[
            (1usize, 16usize, 4usize, 128usize, 128usize),
            (2, 8, 3, 48, 64),
        ] {
            let q = Tensor::randn(0f32, 0.25f32, (b, s, nh, kd), &dev)?;
            let k = Tensor::randn(0f32, 0.25f32, (b, s, nh, kd), &dev)?;
            let v = Tensor::randn(0f32, 0.25f32, (b, s, nh, vd), &dev)?;
            let g = Tensor::randn(-0.5f32, 0.2f32, (b, s, nh), &dev)?;
            let beta = Tensor::randn(0f32, 0.25f32, (b, s, nh), &dev)?;
            let s0 = Tensor::randn(0f32, 0.2f32, (b, nh, kd, vd), &dev)?;

            let mut cache = GdnLayerCache {
                conv_state: Tensor::zeros((b, 4, 3), DType::F32, &dev)?,
                recurrent_state: s0.copy()?,
                seqlen_offset: 0,
                trail: Some(GdnTrail::default()),
            };
            let fused_out = cache.recurrence(&q, &k, &v, &g, &beta)?;
            let trail = cache.trail.expect("trail populated");
            let tape = trail.delta_tape.as_ref().expect("delta_tape populated");
            assert_eq!(tape.seq_len, s);
            assert!(trail.recurrent.is_empty());

            // Compare each step's output and DeltaTape-replayed state against running step-by-step.
            let mut ref_state = s0;
            let mut ref_outs = Vec::with_capacity(s);
            for t in 0..s {
                let y_t = gated_delta_rule_recurrence(
                    &q.narrow(1, t, 1)?.contiguous()?,
                    &k.narrow(1, t, 1)?.contiguous()?,
                    &v.narrow(1, t, 1)?.contiguous()?,
                    &g.narrow(1, t, 1)?.contiguous()?,
                    &beta.narrow(1, t, 1)?.contiguous()?,
                    &mut ref_state,
                )?;
                ref_outs.push(y_t);
                let replayed = if t + 1 == s {
                    cache.recurrent_state.clone()
                } else {
                    tape.replay_all(t + 1)?
                };
                let got_s = replayed.flatten_all()?.to_vec1::<f32>()?;
                let want_s = ref_state.flatten_all()?.to_vec1::<f32>()?;
                let max_s_err = got_s
                    .iter()
                    .zip(&want_s)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    max_s_err < 1e-4,
                    "delta_tape state mismatch at k_dim={kd} step={t}: max_err={max_s_err}"
                );
            }
            let ref_out = Tensor::cat(&ref_outs, 1)?;
            let got_v = fused_out.flatten_all()?.to_vec1::<f32>()?;
            let want_v = ref_out.flatten_all()?.to_vec1::<f32>()?;
            let max_o_err = got_v
                .iter()
                .zip(&want_v)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_o_err < 1e-4,
                "trail out mismatch k_dim={kd}: {max_o_err}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_gdn_stand_down_and_partial_rewind_matches_plain_decode() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let (num_k_heads, num_v_heads, head_k_dim, head_v_dim) = (2usize, 4usize, 16usize, 16usize);
        let (hidden, conv_kernel_size) = (32usize, 4usize);
        let key_dim = num_k_heads * head_k_dim;
        let value_dim = num_v_heads * head_v_dim;
        let conv_dim = key_dim * 2 + value_dim;
        let dt_bias = synthetic(num_v_heads, 54, &dev)?;
        let dt_bias_f32 = dt_bias.to_dtype(DType::F32)?.contiguous()?;
        let a_log = synthetic(num_v_heads, 55, &dev)?;
        let neg_exp_a = a_log.to_dtype(DType::F32)?.exp()?.neg()?.contiguous()?;
        let gdn = GatedDeltaNet {
            in_proj: GdnInProj::Merged {
                qkvz: Linear::new(
                    (synthetic((key_dim * 2 + value_dim * 2) * hidden, 51, &dev)? * 0.2)?
                        .to_dtype(DType::F16)?
                        .reshape((key_dim * 2 + value_dim * 2, hidden))?,
                    None,
                ),
                ba: Linear::new(
                    (synthetic(num_v_heads * 2 * hidden, 52, &dev)? * 0.2)?
                        .to_dtype(DType::F16)?
                        .reshape((num_v_heads * 2, hidden))?,
                    None,
                ),
            },
            conv1d_weight: (synthetic(conv_dim * conv_kernel_size, 53, &dev)? * 0.2)?
                .to_dtype(DType::F16)?
                .reshape((conv_dim, 1, conv_kernel_size))?,
            dt_bias,
            dt_bias_f32,
            a_log,
            neg_exp_a,
            norm: RmsNormGated::from_weight(
                synthetic(head_v_dim, 56, &dev)?.to_dtype(DType::F16)?,
                1e-6,
            ),
            out_proj: unquant(
                (synthetic(hidden * value_dim, 57, &dev)? * 0.2)?
                    .to_dtype(DType::F16)?
                    .reshape((hidden, value_dim))?,
            )?,
            num_k_heads,
            num_v_heads,
            head_k_dim,
            head_v_dim,
            conv_kernel_size,
            key_dim,
            value_dim,
        };
        let state_dims = [num_v_heads, head_k_dim, head_v_dim];
        let cfg = RecurrentLayerConfig {
            conv_dim,
            conv_width: conv_kernel_size,
            state_dims: state_dims.to_vec(),
            conv_dtype: DType::F16,
            state_dtype: DType::F16,
        };
        let mut spec = RecurrentStatePool::new(cfg.clone(), &dev)?;
        let mut plain = RecurrentStatePool::new(cfg, &dev)?;
        let seqs = [(1u32, 0u64, 3usize), (0u32, 1u64, 1usize)];
        for pool in [&mut spec, &mut plain] {
            for s in [pool.allocate(), pool.allocate()] {
                s.expect("slot");
            }
        }
        let max_abs = |a: &Tensor, b: &Tensor| -> Result<f32> {
            (a - b)?
                .to_dtype(DType::F32)?
                .abs()?
                .flatten_all()?
                .max(0)?
                .to_scalar::<f32>()
        };
        let (prompt, verify, plain_steps) = (5usize, 4usize, 5usize);
        let tok = |seed: u64, len: usize| -> Result<Tensor> {
            synthetic(len * hidden, seed as usize, &dev)?
                .to_dtype(DType::F16)?
                .reshape((1, len, hidden))
        };
        let prompts: Vec<Tensor> = seqs
            .iter()
            .map(|&(_, seed, _)| tok(seed + 10, prompt))
            .collect::<Result<_>>()?;
        let drafts: Vec<Tensor> = seqs
            .iter()
            .map(|&(_, seed, _)| tok(seed + 20, verify))
            .collect::<Result<_>>()?;
        let post_stand_down: Vec<Tensor> = seqs
            .iter()
            .map(|&(_, seed, _)| tok(seed + 40, plain_steps))
            .collect::<Result<_>>()?;

        // Reference plain stepwise execution over accepted verify tokens + post-stand-down plain steps.
        let mut ref_verify_outs = vec![Vec::new(), Vec::new()];
        let mut ref_rewind_states = Vec::new();
        let mut ref_plain_outs = vec![Vec::new(), Vec::new()];
        let mut ref_final_states = Vec::new();
        for (row, &(slot, _, kept)) in seqs.iter().enumerate() {
            let slot = slot as usize;
            forward_pooled(
                &mut plain,
                PoolSlots::One { slot, offset: 0 },
                0,
                false,
                |c| gdn.forward(&prompts[row], c),
            )?;
            for step in 0..kept {
                let x = drafts[row].narrow(1, step, 1)?;
                let y = forward_pooled(
                    &mut plain,
                    PoolSlots::One {
                        slot,
                        offset: prompt + step,
                    },
                    0,
                    false,
                    |c| gdn.forward(&x, c),
                )?;
                ref_verify_outs[row].push(y);
            }
            ref_rewind_states.push((
                plain.conv_state.i(slot)?.copy()?,
                plain.recurrent_state.i(slot)?.copy()?,
            ));
            for step in 0..plain_steps {
                let x = post_stand_down[row].narrow(1, step, 1)?;
                let y = forward_pooled(
                    &mut plain,
                    PoolSlots::One {
                        slot,
                        offset: prompt + kept + step,
                    },
                    0,
                    false,
                    |c| gdn.forward(&x, c),
                )?;
                ref_plain_outs[row].push(y);
            }
            ref_final_states.push((
                plain.conv_state.i(slot)?.copy()?,
                plain.recurrent_state.i(slot)?.copy()?,
            ));
        }

        // Batched prefill -> speculative verify (trail=true) -> partial rewind.
        let order_host: Vec<u32> = seqs.iter().map(|&(slot, _, _)| slot).collect();
        let order = Tensor::from_vec(order_host.clone(), (2,), &dev)?;
        let batch = || PoolSlots::Many {
            device: &order,
            host: &order_host,
        };
        let prompt_batch = Tensor::cat(&prompts, 0)?;
        forward_pooled(&mut spec, batch(), 0, false, |c| {
            gdn.forward(&prompt_batch, c)
        })?;

        let verify_batch = Tensor::cat(&drafts, 0)?;
        let verify_out = forward_pooled(&mut spec, batch(), 0, true, |c| {
            gdn.forward(&verify_batch, c)
        })?;
        for (row, &(slot, _, kept)) in seqs.iter().enumerate() {
            let slot = slot as usize;
            for step in 0..kept {
                let got = verify_out.narrow(0, row, 1)?.narrow(1, step, 1)?;
                let out_err = max_abs(&got, &ref_verify_outs[row][step])?;
                assert!(
                    out_err < 5e-3,
                    "CUDA verify row {row} step {step} out_err={out_err}"
                );
            }
            spec.rewind(slot, verify - kept)?;
            assert_eq!(spec.get_seqlen_offset(slot), prompt + kept);
            let conv_err = max_abs(&spec.conv_state.i(slot)?, &ref_rewind_states[row].0)?;
            let rec_err = max_abs(&spec.recurrent_state.i(slot)?, &ref_rewind_states[row].1)?;
            assert!(
                conv_err < 5e-3 && rec_err < 5e-3,
                "CUDA post-rewind state mismatch row {row}: conv={conv_err}, rec={rec_err}"
            );
        }

        // Stand-down transition: subsequent plain decode steps (`trail=false`) match stepwise truth.
        for step in 0..plain_steps {
            for (row, &(slot, _, kept)) in seqs.iter().enumerate() {
                let slot = slot as usize;
                let x = post_stand_down[row].narrow(1, step, 1)?;
                let got = forward_pooled(
                    &mut spec,
                    PoolSlots::One {
                        slot,
                        offset: prompt + kept + step,
                    },
                    0,
                    false,
                    |c| gdn.forward(&x, c),
                )?;
                let out_err = max_abs(&got, &ref_plain_outs[row][step])?;
                assert!(
                    out_err < 5e-3,
                    "CUDA post-stand-down step {step} row {row} mismatch: out_err={out_err}"
                );
            }
        }
        for (row, &(slot, _, _)) in seqs.iter().enumerate() {
            let slot = slot as usize;
            let conv_err = max_abs(&spec.conv_state.i(slot)?, &ref_final_states[row].0)?;
            let rec_err = max_abs(&spec.recurrent_state.i(slot)?, &ref_final_states[row].1)?;
            assert!(
                conv_err < 5e-3 && rec_err < 5e-3,
                "CUDA final post-stand-down state mismatch row {row}: conv={conv_err}, rec={rec_err}"
            );
        }
        Ok(())
    }

    /// Deliverable A parity + 30-layer Zen 7 Metal GPU microbenchmark:
    /// compares old full-snapshot `gated_delta_rule_recurrence_with_trail_metal` (`S=16` copies,
    /// `33.55 MB/layer` = `1006.6 MB/round`) vs compact `GdnDeltaTape` (`1 × S_0` copy + zero-copy
    /// `(k, v, g, beta)` views, `2.10 MB/layer` = `62.9 MB/round`) across `accept = 0, 1, 5, 16`.
    #[cfg(feature = "metal")]
    #[test]
    fn gdn_deltatape_metal_parity_and_bench() -> Result<()> {
        use std::time::Instant;

        let dev = Device::new_metal(0)?;
        let (b, s, nh, kd, vd) = (1usize, 16usize, 32usize, 128usize, 128usize);
        let layers = 30usize;

        let q = Tensor::randn(0f32, 0.25f32, (b, s, nh, kd), &dev)?;
        let k_raw = Tensor::randn(0f32, 0.25f32, (b, s, nh, kd), &dev)?;
        let k = l2_norm(&k_raw, 1e-6)?;
        let v = Tensor::randn(0f32, 0.5f32, (b, s, nh, vd), &dev)?;
        let g = Tensor::randn(-0.25f32, 0.1f32, (b, s, nh), &dev)?.clamp(-1.5f32, -0.01f32)?;
        let beta = Tensor::randn(0.5f32, 0.15f32, (b, s, nh), &dev)?.clamp(0.05f32, 0.95f32)?;
        let s0 = Tensor::randn(0f32, 0.1f32, (b, nh, kd, vd), &dev)?;

        // 1) Ground-truth states after accept = 0, 1, 5, 16 via sequential 1-step Metal recurrence.
        let mut ref_states: Vec<Tensor> = Vec::with_capacity(s + 1);
        ref_states.push(s0.copy()?);
        let mut ref_state = s0.copy()?;
        let mut ref_outs = Vec::with_capacity(s);
        for t in 0..s {
            let y_t = gated_delta_rule_recurrence(
                &q.narrow(1, t, 1)?.contiguous()?,
                &k.narrow(1, t, 1)?.contiguous()?,
                &v.narrow(1, t, 1)?.contiguous()?,
                &g.narrow(1, t, 1)?.contiguous()?,
                &beta.narrow(1, t, 1)?.contiguous()?,
                &mut ref_state,
            )?;
            ref_outs.push(y_t);
            ref_states.push(ref_state.copy()?);
        }
        let ref_out = Tensor::cat(&ref_outs, 1)?;

        // 2) Full-snapshot DSL trail (`S=16` full [BH, K, V] copies via canonical DSL).
        let mut old_state = s0.copy()?;
        let (old_out, old_trail) =
            recurrence_dsl_with_trail(&q, &k, &v, &g, &beta, &mut old_state)?
                .expect("canonical DSL gdn_scan_trail available on Metal");

        // 3) New GdnDeltaTape via GdnLayerCache::recurrence.
        let mut cache = GdnLayerCache {
            conv_state: Tensor::zeros((b, 4, 3), DType::F32, &dev)?,
            recurrent_state: s0.copy()?,
            seqlen_offset: 0,
            trail: Some(GdnTrail::default()),
        };
        let new_out = cache.recurrence(&q, &k, &v, &g, &beta)?;
        let trail = cache.trail.expect("trail populated");
        let tape = trail.delta_tape.as_ref().expect("delta_tape populated");
        assert_eq!(tape.seq_len, s);
        assert!(trail.recurrent.is_empty());

        let max_err = |a: &Tensor, b: &Tensor| -> Result<f32> {
            let av = a.flatten_all()?.to_vec1::<f32>()?;
            let bv = b.flatten_all()?.to_vec1::<f32>()?;
            Ok(av
                .iter()
                .zip(&bv)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max))
        };

        let out_err_vs_ref = max_err(&new_out, &ref_out)?;
        let out_err_vs_old = max_err(&new_out, &old_out)?;
        assert!(
            out_err_vs_ref < 1e-5,
            "DeltaTape output vs ref max_err={out_err_vs_ref:.2e}"
        );
        assert!(
            out_err_vs_old < 1e-5,
            "DeltaTape output vs old trail max_err={out_err_vs_old:.2e}"
        );

        for &accept in &[0usize, 1, 5, 16] {
            let got = if accept == s {
                cache.recurrent_state.clone()
            } else {
                tape.replay_row(0, accept)?
            };
            let err_ref = max_err(&got, &ref_states[accept])?;
            let err_old = if accept == 0 {
                max_err(&got, &s0)?
            } else {
                max_err(&got, &old_trail[accept - 1])?
            };
            println!(
                "DELTATAPE PARITY accept={accept:2}: max|err vs step_ref|={err_ref:.2e}  max|err vs old_trail|={err_old:.2e}"
            );
            assert!(
                err_ref < 1e-5,
                "DeltaTape accept={accept} vs ref mismatch: {err_ref:.2e}"
            );
            assert!(
                err_old < 1e-5,
                "DeltaTape accept={accept} vs old_trail mismatch: {err_old:.2e}"
            );
        }

        // 4) Microbenchmark across 30 Zen 7 layers (S=16, H=32, K=128, V=128).
        let state_bytes = b * nh * kd * vd * std::mem::size_of::<f32>();
        let old_trail_mb_30 = (state_bytes * s * layers) as f64 / (1024.0 * 1024.0);
        let tape_base_mb_30 = (state_bytes * layers) as f64 / (1024.0 * 1024.0);
        let tape_inputs_mb_30 = (((b * s * nh * (kd + vd)) + 2 * (b * s * nh))
            * std::mem::size_of::<f32>()
            * layers) as f64
            / (1024.0 * 1024.0);

        // Warmup both paths.
        for _ in 0..3 {
            let mut st_old = s0.copy()?;
            let _ = recurrence_dsl_with_trail(&q, &k, &v, &g, &beta, &mut st_old)?;
            let mut c_new = GdnLayerCache {
                conv_state: Tensor::zeros((b, 4, 3), DType::F32, &dev)?,
                recurrent_state: s0.copy()?,
                seqlen_offset: 0,
                trail: Some(GdnTrail::default()),
            };
            let _ = c_new.recurrence(&q, &k, &v, &g, &beta)?;
        }
        dev.synchronize()?;

        let iters = 10usize;

        // BEFORE: 30 layers of full-trail Metal verify (`gated_delta_rule_recurrence_with_trail_metal`).
        let mut old_states: Vec<Tensor> = (0..layers).map(|_| s0.copy()).collect::<Result<_>>()?;
        dev.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..iters {
            for st in &mut old_states {
                let (_o, _tr) = recurrence_dsl_with_trail(&q, &k, &v, &g, &beta, st)?
                    .expect("canonical DSL gdn_scan_trail available on Metal");
            }
        }
        dev.synchronize()?;
        let old_30_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // AFTER (full accept = 16): 30 layers of DeltaTape verify + O(1) accept (ZERO rollback work).
        let mut new_caches: Vec<GdnLayerCache> = (0..layers)
            .map(|_| {
                Ok(GdnLayerCache {
                    conv_state: Tensor::zeros((b, 4, 3), DType::F32, &dev)?,
                    recurrent_state: s0.copy()?,
                    seqlen_offset: 0,
                    trail: Some(GdnTrail::default()),
                })
            })
            .collect::<Result<_>>()?;
        dev.synchronize()?;
        let t1 = Instant::now();
        for _ in 0..iters {
            for c in &mut new_caches {
                c.trail = Some(GdnTrail::default());
                let _o = c.recurrence(&q, &k, &v, &g, &beta)?;
            }
        }
        dev.synchronize()?;
        let new_verify_30_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;

        // AFTER (partial accept = 5): replay cost across 30 layers.
        let tapes: Vec<GdnDeltaTape> = new_caches
            .iter()
            .map(|c| c.trail.as_ref().unwrap().delta_tape.clone().unwrap())
            .collect();
        dev.synchronize()?;
        let t2 = Instant::now();
        for _ in 0..iters {
            for tape in &tapes {
                let _restored = tape.replay_row(0, 5)?;
            }
        }
        dev.synchronize()?;
        let replay5_30_ms = t2.elapsed().as_secs_f64() * 1e3 / iters as f64;

        println!(
            "DELTATAPE BENCH (30 layers, S={s}, H={nh}, K={kd}, V={vd}):\n\
             \x20 BEFORE old_with_trail : {old_30_ms:.2} ms/round ({:.3} ms/layer) | trail writes = {old_trail_mb_30:.1} MiB\n\
             \x20 AFTER  DeltaTape ver  : {new_verify_30_ms:.2} ms/round ({:.3} ms/layer) | base copy = {tape_base_mb_30:.1} MiB (+ {tape_inputs_mb_30:.1} MiB zero-copy input views)\n\
             \x20 AFTER  replay(accept5): {replay5_30_ms:.2} ms/round ({:.3} ms/layer) | total partial = {:.2} ms/round\n\
             \x20 SPEEDUP (accept=16)   : {:.2}x | MEMORY SAVED = {:.1} MiB/round ({:.1}x less state written)",
            old_30_ms / layers as f64,
            new_verify_30_ms / layers as f64,
            replay5_30_ms / layers as f64,
            new_verify_30_ms + replay5_30_ms,
            old_30_ms / new_verify_30_ms,
            old_trail_mb_30 - tape_base_mb_30,
            old_trail_mb_30 / tape_base_mb_30,
        );

        Ok(())
    }
}
