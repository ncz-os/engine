//! Canonical Hanzo DSL dispatch hub for Zen / Qwen3.5 / Qwen4 hybrid transformer models.
//!
//! Centralizes:
//! - Re-exports of the canonical `hanzo-ml` fused DSL operators (`zen7`, `moe_grouped`,
//!   `ple_ngram`, `dflash2_qsa`, `gdn`, `flash_attn`, `fwht`).
//! - Shared fused helpers (`mul_sigmoid`) so every gated-attention architecture
//!   (`quantized_qwen3_5_moe`, `vision_models::qwen3_5`, `vision_models::qwen3_5_moe`,
//!   `qwen3_next`, `quantized_qwen3_next`, and `zen6`/`zen7`) executes one coalesced DSL kernel
//!   across CUDA, ROCm, Metal, and Vulkan instead of unfused `sigmoid` + `broadcast_mul`.
//! - Accurate `GgmlDType` / `QMatMul` metadata extraction for [`crate::models::compiled_graph`].
//! - Fail-closed GPU test device helpers honoring `HANZO_REQUIRE_GPU=1`.

#[allow(unused_imports)]
pub use hanzo_ml::zen7::{
    try_gdn_decode_mixer_128, try_hyper_combine, try_hyper_combine_gated, try_hyper_mean,
    try_hyper_rms_norm, try_hyper_silu_div, try_hyper_split_silu_inj, try_moe_route,
    try_moe_weighted_combine, try_mul_sigmoid, try_qk_norm_partial_rope, zen7_dsl_enabled,
};
#[allow(unused_imports)]
pub use hanzo_ml::{dflash2_qsa, flash_attn, fwht, gdn, moe_grouped, ple_ngram};

use hanzo_kernel::compiler::QuantFormat;
use hanzo_ml::quantized::{GgmlDType, QMatMul};
use hanzo_ml::{Result, Tensor};

/// Fused attention output gate: `y * sigmoid(gate)` in F32, rounded once to `y.dtype()`.
///
/// Dispatches through the canonical Hanzo DSL kernel (`hanzo_ml::zen7::try_mul_sigmoid`) across
/// CUDA, ROCm, Metal, and Vulkan whenever autograd is inactive and shapes match; falls back to
/// `y * sigmoid(gate)` on CPU or when `HANZO_ZEN7_DSL=0` / `HANZO_ZEN6_DSL=0`.
pub(crate) fn mul_sigmoid(y: &Tensor, gate: &Tensor) -> Result<Tensor> {
    let gate_matched = if gate.dtype() == y.dtype() {
        gate.clone()
    } else {
        gate.to_dtype(y.dtype())?
    };
    if !y.track_op() && !gate_matched.track_op() {
        if let Some(out) = try_mul_sigmoid(y, &gate_matched)? {
            return Ok(out);
        }
    }
    let gate_sig = hanzo_nn::ops::sigmoid(&gate_matched)?;
    y.broadcast_mul(&gate_sig)
}

/// Map a GGUF [`GgmlDType`] to the canonical compiler [`QuantFormat`] so
/// [`crate::models::compiled_graph::CompiledGraphRuntime`] plans schedules with the actual
/// weight bit-width instead of assuming `Q4K`.
#[inline]
pub(crate) fn ggml_dtype_to_quant_format(dt: GgmlDType) -> QuantFormat {
    match dt {
        GgmlDType::F32 => QuantFormat::Fp32,
        GgmlDType::F16 => QuantFormat::Fp16,
        GgmlDType::BF16 => QuantFormat::Bf16,
        GgmlDType::PQ2_0 => QuantFormat::Pq2_0,
        GgmlDType::PTQ1_0 => QuantFormat::Ptq1_0,
        GgmlDType::MXFP4 => QuantFormat::MxFp4,
        GgmlDType::Q6K => QuantFormat::Q6K,
        GgmlDType::Q4K | GgmlDType::Q4_0 | GgmlDType::Q4_1 => QuantFormat::Q4K,
        // Remaining integer/k-quant formats use Q4K roofline as conservative fallback until
        // dedicated QuantFormat variants are added in hanzo-kernel.
        _ => QuantFormat::Q4K,
    }
}

/// Extract `(num_experts, inter_dim, QuantFormat)` from a 3D GGUF MoE gate bank `[E, inter, hidden]`.
pub(crate) fn qmatmul_moe_dims_and_format(
    gate: &QMatMul,
    fallback_experts: usize,
    fallback_inter: usize,
) -> (usize, usize, QuantFormat) {
    match gate {
        QMatMul::QTensor(q) => {
            let (e, inter) = match q.shape().dims3() {
                Ok((e, n, _k)) => (e.max(1), n.max(1)),
                Err(_) => (fallback_experts.max(1), fallback_inter.max(1)),
            };
            (e, inter, ggml_dtype_to_quant_format(q.dtype()))
        }
        QMatMul::Tensor(t) | QMatMul::TensorF16(t) => {
            let (e, inter) = match t.shape().dims3() {
                Ok((e, n, _k)) => (e.max(1), n.max(1)),
                Err(_) => (fallback_experts.max(1), fallback_inter.max(1)),
            };
            (
                e,
                inter,
                crate::models::compiled_graph::dtype_to_quant_format(t.dtype()),
            )
        }
        #[cfg(feature = "vulkan")]
        QMatMul::VulkanQuant { qtensor, dtype, .. } => {
            let (e, inter) = match qtensor.shape().dims3() {
                Ok((e, n, _k)) => (e.max(1), n.max(1)),
                Err(_) => (fallback_experts.max(1), fallback_inter.max(1)),
            };
            (e, inter, ggml_dtype_to_quant_format(*dtype))
        }
        #[cfg(feature = "rocm")]
        QMatMul::RocmQuant { qtensor, dtype, .. } => {
            let (e, inter) = match qtensor.shape().dims3() {
                Ok((e, n, _k)) => (e.max(1), n.max(1)),
                Err(_) => (fallback_experts.max(1), fallback_inter.max(1)),
            };
            (e, inter, ggml_dtype_to_quant_format(*dtype))
        }
    }
}

/// Fail-closed GPU test device helpers.
///
/// When `HANZO_REQUIRE_GPU=1` (or `true`/`yes`) is set in the environment, a failed accelerator
/// initialization returns `Err` so hardware qualification runs can never silently pass without
/// executing GPU kernels. Without `HANZO_REQUIRE_GPU`, tests return `Ok(None)` with a diagnostic
/// message when no accelerator is attached.
#[cfg(test)]
pub(crate) mod test_device {
    #[allow(unused_imports)]
    use hanzo_ml::{Device, Result};

    pub(crate) fn require_gpu() -> bool {
        matches!(
            std::env::var("HANZO_REQUIRE_GPU").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes" | "YES")
        )
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda(ordinal: usize, test_name: &str) -> Result<Option<Device>> {
        match Device::new_cuda(ordinal) {
            Ok(dev) => Ok(Some(dev)),
            Err(err) if require_gpu() => Err(hanzo_ml::Error::msg(format!(
                "{test_name}: HANZO_REQUIRE_GPU=1 but CUDA device {ordinal} init failed: {err}"
            ))),
            Err(err) => {
                eprintln!("skip {test_name}: no CUDA device {ordinal} ({err})");
                Ok(None)
            }
        }
    }

    #[cfg(feature = "rocm")]
    pub(crate) fn rocm(ordinal: usize, test_name: &str) -> Result<Option<Device>> {
        match Device::new_rocm(ordinal) {
            Ok(dev) => Ok(Some(dev)),
            Err(err) if require_gpu() => Err(hanzo_ml::Error::msg(format!(
                "{test_name}: HANZO_REQUIRE_GPU=1 but ROCm device {ordinal} init failed: {err}"
            ))),
            Err(err) => {
                eprintln!("skip {test_name}: no ROCm device {ordinal} ({err})");
                Ok(None)
            }
        }
    }

    #[cfg(feature = "metal")]
    pub(crate) fn metal(ordinal: usize, test_name: &str) -> Result<Option<Device>> {
        match Device::new_metal(ordinal) {
            Ok(dev) => Ok(Some(dev)),
            Err(err) if require_gpu() => Err(hanzo_ml::Error::msg(format!(
                "{test_name}: HANZO_REQUIRE_GPU=1 but Metal device {ordinal} init failed: {err}"
            ))),
            Err(err) => {
                eprintln!("skip {test_name}: no Metal device {ordinal} ({err})");
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{DType, Device};

    #[test]
    fn ggml_dtype_maps_distinct_quant_formats() {
        assert_eq!(
            ggml_dtype_to_quant_format(GgmlDType::PQ2_0),
            QuantFormat::Pq2_0
        );
        assert_eq!(
            ggml_dtype_to_quant_format(GgmlDType::PTQ1_0),
            QuantFormat::Ptq1_0
        );
        assert_eq!(
            ggml_dtype_to_quant_format(GgmlDType::MXFP4),
            QuantFormat::MxFp4
        );
        assert_eq!(ggml_dtype_to_quant_format(GgmlDType::Q4K), QuantFormat::Q4K);
        assert_eq!(ggml_dtype_to_quant_format(GgmlDType::Q6K), QuantFormat::Q6K);
        assert_eq!(
            ggml_dtype_to_quant_format(GgmlDType::BF16),
            QuantFormat::Bf16
        );
    }

    #[test]
    fn mul_sigmoid_matches_reference_on_cpu_and_gpu() -> Result<()> {
        #[allow(unused_mut)]
        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        if let Some(dev) = test_device::cuda(0, "mul_sigmoid_matches_reference_on_cpu_and_gpu")? {
            devices.push(dev);
        }
        #[cfg(feature = "rocm")]
        if let Some(dev) = test_device::rocm(0, "mul_sigmoid_matches_reference_on_cpu_and_gpu")? {
            devices.push(dev);
        }
        #[cfg(feature = "metal")]
        if let Some(dev) = test_device::metal(0, "mul_sigmoid_matches_reference_on_cpu_and_gpu")? {
            devices.push(dev);
        }
        let y_vals: Vec<f32> = (0..128).map(|i| ((i as f32) - 64.0) * 0.05).collect();
        let g_vals: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin() * 2.0).collect();
        let y_cpu = Tensor::from_vec(y_vals, (2, 4, 16), &Device::Cpu)?;
        let g_cpu = Tensor::from_vec(g_vals, (2, 4, 16), &Device::Cpu)?;
        let expected = y_cpu.broadcast_mul(&hanzo_nn::ops::sigmoid(&g_cpu)?)?;

        for dev in devices {
            for dt in [DType::F32, DType::BF16] {
                let y = y_cpu.to_device(&dev)?.to_dtype(dt)?;
                let g = g_cpu.to_device(&dev)?.to_dtype(dt)?;
                let got = mul_sigmoid(&y, &g)?;
                assert_eq!(got.dtype(), dt);
                let max_diff = (got.to_dtype(DType::F32)?.to_device(&Device::Cpu)? - &expected)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                let tol = if dt == DType::BF16 { 3e-2 } else { 1e-5 };
                assert!(
                    max_diff < tol,
                    "mul_sigmoid mismatch on {dev:?} ({dt:?}): max_diff={max_diff}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn moe_router_topk_dsl_matches_reference_on_gpu() -> Result<()> {
        #[allow(unused_mut)]
        let mut devices = Vec::new();
        #[cfg(feature = "cuda")]
        if let Some(dev) = test_device::cuda(0, "moe_router_topk_dsl_matches_reference_on_gpu")? {
            devices.push(dev);
        }
        #[cfg(feature = "rocm")]
        if let Some(dev) = test_device::rocm(0, "moe_router_topk_dsl_matches_reference_on_gpu")? {
            devices.push(dev);
        }
        #[cfg(feature = "metal")]
        if let Some(dev) = test_device::metal(0, "moe_router_topk_dsl_matches_reference_on_gpu")? {
            devices.push(dev);
        }
        if devices.is_empty() {
            return Ok(());
        }
        let (tokens, experts, topk) = (4usize, 256usize, 8usize);
        let vals: Vec<f32> = (0..tokens * experts)
            .map(|i| (((i * 1103515245 + 12345) % 4096) as f32 / 1024.0) - 2.0)
            .collect();
        let cpu_logits = Tensor::from_vec(vals, (tokens, experts), &Device::Cpu)?;
        let cfg = crate::ops::MoeRouterTopKConfig {
            top_k: topk,
            score_function: crate::ops::MoeRouterScoreFunction::Softmax,
            selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
            renormalize: true,
            norm_min: 0.0,
            output_scale: 1.0,
            logit_clip: None,
        };
        let ref_out = crate::ops::moe_router_topk(&cpu_logits, cfg, None, None)?;
        let ref_vals: Vec<Vec<f32>> = ref_out.values.to_vec2()?;
        let ref_ids: Vec<Vec<u32>> = ref_out.indices.to_vec2()?;

        for dev in devices {
            let dev_logits = cpu_logits.to_device(&dev)?;
            let got = crate::ops::moe_router_topk(&dev_logits, cfg, None, None)?;
            assert!(got.values.device().same_device(&dev));
            assert!(got.indices.device().same_device(&dev));
            let got_vals: Vec<Vec<f32>> = got.values.to_device(&Device::Cpu)?.to_vec2()?;
            let got_ids: Vec<Vec<u32>> = got.indices.to_device(&Device::Cpu)?.to_vec2()?;
            assert_eq!(got_ids, ref_ids, "router topk indices mismatch on {dev:?}");
            for t in 0..tokens {
                for k in 0..topk {
                    let diff = (got_vals[t][k] - ref_vals[t][k]).abs();
                    assert!(
                        diff < 1e-4,
                        "router topk weight mismatch on {dev:?} at ({t},{k}): got={} ref={}",
                        got_vals[t][k],
                        ref_vals[t][k]
                    );
                }
            }
        }
        Ok(())
    }
}
