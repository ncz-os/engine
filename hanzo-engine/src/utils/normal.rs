#![allow(dead_code, unused)]

use std::{fmt::Display, str::FromStr};

use anyhow::Result;
use hanzo_ml::{DType, Device, Tensor};
use hanzo_quant::log::once_log_info;
use serde::{Deserialize, Serialize};
use tracing::debug;

#[derive(Clone, Copy, Default, Debug, Deserialize, Serialize, PartialEq)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq, eq_int))]
/// DType for the model.
///
/// If the model is quantized, this is ignored so it is reasonable to use the [`Default`] impl.
///
/// Note: When using `Auto`, fallback pattern is: BF16 -> F16 -> 32
pub enum ModelDType {
    #[default]
    #[serde(rename = "auto")]
    Auto,
    #[serde(rename = "bf16")]
    BF16,
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "f32")]
    F32,
}

impl Display for ModelDType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::BF16 => write!(f, "bf16"),
            Self::F16 => write!(f, "f16"),
            Self::F32 => write!(f, "f32"),
        }
    }
}

impl FromStr for ModelDType {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "bf16" => Ok(Self::BF16),
            "f16" => Ok(Self::F16),
            "f32" => Ok(Self::F32),
            other => Err(format!("Model DType `{other}` is not supported.")),
        }
    }
}

/// Type which can be converted to a DType
pub trait TryIntoDType {
    fn try_into_dtype(&self, devices: &[&Device]) -> Result<DType>;
    /// Returns `true` when the caller requested automatic dtype selection (`ModelDType::Auto`).
    fn is_auto(&self) -> bool {
        false
    }
}

impl TryIntoDType for DType {
    fn try_into_dtype(&self, _: &[&Device]) -> Result<DType> {
        if !matches!(self, DType::BF16 | DType::F32 | DType::F64 | DType::F16) {
            anyhow::bail!("DType must be one of BF16, F16, F32, F64");
        }
        once_log_info(format!("DType selected is {self:?}."));
        Ok(*self)
    }
}

#[cfg(feature = "cuda")]
fn get_dtypes() -> Vec<DType> {
    use std::process::Command;

    // >= is supported
    const MIN_BF16_CC: usize = 800;
    // >= is supported
    const MIN_F16_CC: usize = 530;

    let raw_out = Command::new("nvidia-smi")
        .arg("--query-gpu=compute_cap")
        .arg("--format=csv")
        .output()
        .expect("Failed to run `nvidia-smi` but CUDA is selected.")
        .stdout;
    let out = String::from_utf8(raw_out).expect("`nvidia-smi` did not return valid utf8");
    // This reduce-min will always return at least one value so unwrap is OK.
    let min_cc = out
        .split('\n')
        .skip(1)
        .filter(|cc| !cc.trim().is_empty())
        .map(|cc| cc.trim().parse::<f32>().unwrap())
        .reduce(|a, b| if a < b { a } else { b })
        .unwrap();
    debug!("Detected minimum CUDA compute capability {min_cc}");
    // 7.5 -> 750
    #[allow(clippy::cast_possible_truncation)]
    let min_cc = (min_cc * 100.) as usize;

    let mut dtypes = Vec::new();
    if min_cc >= MIN_BF16_CC {
        dtypes.push(DType::BF16);
    } else {
        debug!("Skipping BF16 because CC < 8.0");
    }
    if min_cc >= MIN_F16_CC {
        dtypes.push(DType::F16);
    } else {
        debug!("Skipping F16 because CC < 5.3");
    }
    dtypes
}

fn get_dtypes_non_cuda() -> Vec<DType> {
    vec![DType::BF16, DType::F16]
}

#[cfg(not(feature = "cuda"))]
fn get_dtypes() -> Vec<DType> {
    get_dtypes_non_cuda()
}

fn determine_auto_dtype_all(devices: &[&Device]) -> hanzo_ml::Result<DType> {
    // On ROCm: CDNA2/3/4 (AMD Instinct MI210/MI250X/MI300X/MI325X/MI355X) have native BF16 MFMA,
    // whereas RDNA3/3.5/4 (e.g. Strix Halo) have fast FP16 WMMA and slower BF16 matmuls.
    #[cfg(feature = "rocm")]
    if let Some(rocm_dev) = devices.iter().find(|d| d.is_rocm()) {
        if crate::rocm::device_info::rocm_device_info(rocm_dev)
            .is_some_and(|info| info.bf16_mfma_ready)
        {
            return Ok(DType::BF16);
        }
        return Ok(DType::F16);
    }
    // We can safely use bf16 for accelerate because we cast up to f32 in all matmuls anyway.
    #[cfg(feature = "accelerate")]
    return Ok(DType::BF16);
    #[cfg(not(feature = "accelerate"))]
    {
        let dev_dtypes = get_dtypes();
        for dtype in get_dtypes_non_cuda()
            .iter()
            .filter(|x| dev_dtypes.contains(x))
        {
            let mut results = Vec::new();
            for device in devices {
                // Try a matmul
                let x = Tensor::zeros((2, 2), *dtype, device)?;
                results.push(x.matmul(&x));
            }
            if results.iter().all(|x| x.is_ok()) {
                return Ok(*dtype);
            } else {
                for result in results {
                    match result {
                        Ok(_) => (),
                        Err(e) => match e {
                            // For CUDA
                            hanzo_ml::Error::UnsupportedDTypeForOp(_, _) => continue,
                            // Accelerate backend doesn't support f16/bf16
                            // Metal backend doesn't support f16
                            hanzo_ml::Error::Msg(_) => continue,
                            // This is when the metal backend doesn't support bf16
                            hanzo_ml::Error::Metal(_) => continue,
                            // If running with RUST_BACKTRACE=1
                            hanzo_ml::Error::WithBacktrace { .. } => continue,
                            other => return Err(other),
                        },
                    }
                }
            }
        }
        Ok(DType::F32)
    }
}

impl TryIntoDType for ModelDType {
    fn try_into_dtype(&self, devices: &[&Device]) -> Result<DType> {
        let dtype = match self {
            // Vulkan stores all floats as f32; auto bf16/f16 would force a CPU roundtrip on every
            // to_dtype cast-back. Explicit --dtype still honored (only Auto is steered here).
            Self::Auto if devices.iter().any(|d| d.is_vulkan()) => DType::F32,
            // x86 CPUs have no native f16 arithmetic (every op upconverts) and the CPU kernels expect a
            // uniform float dtype -- a mixed f16 activation against the f32 rope/mask caches fails. F32
            // is the CPU-native compute type, so steer CPU-only Auto to it (this is what makes a huge
            // quantized MoE like GLM-5.2 run CPU-streamed; the weights stay quantized on disk).
            Self::Auto if devices.iter().all(|d| d.is_cpu()) => DType::F32,
            Self::Auto => determine_auto_dtype_all(devices).map_err(anyhow::Error::msg)?,
            Self::BF16 => DType::BF16,
            Self::F16 => DType::F16,
            Self::F32 => DType::F32,
        };
        once_log_info(format!("DType selected is {dtype:?}."));
        Ok(dtype)
    }

    fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }
}

/// Runtime identity of a selected CUDA device, queried via the CUDA driver API
/// before any PTX or CUTLASS kernel JIT runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceSelectionInfo {
    pub ordinal: usize,
    pub name: String,
    pub pci_bus_id: String,
    pub compute_cap_major: i32,
    pub compute_cap_minor: i32,
}

impl CudaDeviceSelectionInfo {
    /// Compute capability as `major * 10 + minor` (e.g. `120` for `sm_120`, `121` for `sm_121`).
    pub fn sm_number(&self) -> u32 {
        (self.compute_cap_major.max(0) as u32) * 10 + (self.compute_cap_minor.max(0) as u32)
    }

    /// Format a clear, single-line startup banner suitable for logging before PTX/CUTLASS JIT.
    pub fn format_banner(
        &self,
        cuda_visible_devices: Option<&str>,
        cuda_device_order: Option<&str>,
    ) -> String {
        let visible = cuda_visible_devices
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("<unset>");
        let order = cuda_device_order
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("FASTEST_FIRST (default)");
        format!(
            "CUDA device selected: cuda:{} \"{}\" (pci={}, compute_cap=sm_{}{}, CUDA_VISIBLE_DEVICES={}, CUDA_DEVICE_ORDER={})",
            self.ordinal,
            self.name,
            self.pci_bus_id,
            self.compute_cap_major,
            self.compute_cap_minor,
            visible,
            order,
        )
    }
}

/// Query the runtime CUDA device ordinal, name, PCI bus ID, and compute capability via the
/// CUDA driver API without triggering any PTX/CUTLASS JIT compilation.
#[cfg(feature = "cuda")]
pub fn cuda_device_selection_info(device: &Device) -> Option<CudaDeviceSelectionInfo> {
    let Device::Cuda(dev) = device else {
        return None;
    };
    use hanzo_ml::cuda::cudarc::driver::{result, sys};
    let stream = dev.cuda_stream();
    let ctx = stream.context();
    let ordinal = ctx.ordinal();
    #[allow(clippy::cast_possible_truncation)]
    let cu_device = result::device::get(ordinal as i32).ok()?;
    let name = result::device::get_name(cu_device).unwrap_or_else(|_| "unknown".to_string());
    let pci_bus_id = {
        let mut buf = [0u8; 64];
        #[allow(clippy::cast_possible_truncation)]
        let status = unsafe {
            sys::cuDeviceGetPCIBusId(
                buf.as_mut_ptr() as *mut core::ffi::c_char,
                buf.len() as core::ffi::c_int,
                cu_device,
            )
        };
        if status == sys::CUresult::CUDA_SUCCESS {
            let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
            String::from_utf8_lossy(&buf[..nul]).trim().to_string()
        } else {
            "unknown".to_string()
        }
    };
    let compute_cap_major = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        )
    }
    .ok()?;
    let compute_cap_minor = unsafe {
        result::device::get_attribute(
            cu_device,
            sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        )
    }
    .ok()?;
    Some(CudaDeviceSelectionInfo {
        ordinal,
        name,
        pci_bus_id,
        compute_cap_major,
        compute_cap_minor,
    })
}

/// Non-CUDA stub: always returns `None`.
#[cfg(not(feature = "cuda"))]
pub fn cuda_device_selection_info(_device: &Device) -> Option<CudaDeviceSelectionInfo> {
    None
}

/// Runtime compute capability (`major * 10 + minor`, e.g. `120` for `sm_120`) for a CUDA device.
pub fn cuda_device_compute_cap(device: &Device) -> Option<u32> {
    cuda_device_selection_info(device).map(|info| info.sm_number())
}

/// Log the resolved CUDA device index, name, PCI bus ID, and compute capability (`sm_XX`)
/// BEFORE any PTX or CUTLASS JIT runs, so heterogeneous dual-GPU setups immediately show which
/// physical GPU was selected under `CUDA_VISIBLE_DEVICES` / `CUDA_DEVICE_ORDER`.
pub fn log_selected_cuda_device(device: &Device) {
    let Some(info) = cuda_device_selection_info(device) else {
        return;
    };
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let order = std::env::var("CUDA_DEVICE_ORDER").ok();
    let banner = info.format_banner(visible.as_deref(), order.as_deref());
    once_log_info(banner);
}

/// Returns `true` if the given device has integrated/unified memory where CPU and GPU
/// share the same physical memory. This includes:
/// - Metal (Apple Silicon)
/// - CUDA integrated GPUs (e.g. NVIDIA Grace Hopper, Grace Blackwell)
/// - ROCm unified-memory APUs (e.g. AMD Instinct MI300A, Ryzen AI Strix Halo `gfx1151`),
///   while returning `false` for discrete HBM Instinct cards (`MI210`/`MI250X`/`MI300X`/
///   `MI325X`/`MI350X`/`MI355X`) and discrete Radeon cards.
/// - Vulkan integrated GPUs / APUs (e.g. Intel Core Ultra Xe2/Xe3 iGPUs, AMD Radeon 8060S APU),
///   while returning `false` for discrete Vulkan cards (Intel Arc B580 / Arc Pro B50 / B60,
///   discrete AMD/NVIDIA Vulkan).
///
/// On such systems, loading tensors to CPU first provides no memory benefit.
pub fn is_integrated_gpu(device: &Device) -> bool {
    match device {
        #[cfg(feature = "metal")]
        Device::Metal(_) => true,
        #[cfg(feature = "rocm")]
        Device::Rocm(dev) => crate::rocm::device_info::rocm_device_info(device)
            .map(|info| info.is_unified_memory())
            .unwrap_or_else(|| dev.is_integrated()),
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => crate::vulkan::device_info::vulkan_device_is_unified(device),
        #[cfg(feature = "cuda")]
        Device::Cuda(dev) => {
            use hanzo_ml::cuda::cudarc::driver::{result, sys};
            let ordinal = dev.cuda_stream().context().ordinal();
            #[allow(clippy::cast_possible_truncation)]
            let cu_device = match result::device::get(ordinal as i32) {
                Ok(d) => d,
                Err(_) => return false,
            };
            unsafe {
                result::device::get_attribute(
                    cu_device,
                    sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_INTEGRATED,
                )
                .map(|v| v != 0)
                .unwrap_or(false)
            }
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_device_banner_formats_identity_and_env() {
        let info = CudaDeviceSelectionInfo {
            ordinal: 0,
            name: "NVIDIA RTX PRO 6000 Blackwell".to_string(),
            pci_bus_id: "0000:01:00.0".to_string(),
            compute_cap_major: 12,
            compute_cap_minor: 0,
        };
        assert_eq!(info.sm_number(), 120);
        let banner = info.format_banner(Some("GPU-abc123"), Some("PCI_BUS_ID"));
        assert_eq!(
            banner,
            "CUDA device selected: cuda:0 \"NVIDIA RTX PRO 6000 Blackwell\" (pci=0000:01:00.0, compute_cap=sm_120, CUDA_VISIBLE_DEVICES=GPU-abc123, CUDA_DEVICE_ORDER=PCI_BUS_ID)"
        );

        let unset = info.format_banner(None, None);
        assert!(unset.contains("CUDA_VISIBLE_DEVICES=<unset>"));
        assert!(unset.contains("CUDA_DEVICE_ORDER=FASTEST_FIRST (default)"));
    }
}
