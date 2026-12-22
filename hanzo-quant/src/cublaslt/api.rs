use float8::F8E4M3;
use hanzo_ml::cuda::cudarc::cublaslt::{result::CublasError, sys::cublasStatus_t};
use hanzo_ml::cuda::cudarc::driver::{DevicePtr, DeviceRepr};
use hanzo_ml::cuda::CudaDType;
use std::ffi::c_int;

use half::{bf16, f16};
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::cuda_backend::WrapErr;
use hanzo_ml::{CpuStorage, DType, Device, Layout, Result, Shape, Storage, Tensor, WithDType};
use std::sync::Arc;

use crate::cublaslt::matmul::MatmulShared;

use super::matmul::{Activation, CublasLTDType, CudaBlasLT, Matmul, MatmulConfig};

#[derive(Debug, Clone)]
pub struct CublasLt(Arc<CudaBlasLT>);

impl CublasLt {
    pub fn new(device: &Device) -> Result<Self> {
        let dev = match device {
            Device::Cuda(d) => d,
            _ => hanzo_ml::bail!("`device` must be a `cuda` device"),
        };

        let inner = CudaBlasLT::new(dev.cuda_stream()).unwrap();

        Ok(Self(Arc::new(inner)))
    }

    /// Apply a biased projection with FP32 accumulation, including for full-precision inputs.
    pub fn linear(&self, layer: &hanzo_nn::Linear, x: &Tensor) -> Result<Tensor> {
        use hanzo_ml::Module;

        let Some(bias) = layer.bias() else {
            return layer.forward(x);
        };
        let weight = layer.weight();
        let [batch, len, width] = *x.dims() else {
            return layer.forward(x);
        };
        if !x.device().is_cuda()
            || !Arc::ptr_eq(self.0.stream(), &x.device().as_cuda_device()?.cuda_stream())
            || !matches!(x.dtype(), DType::F32 | DType::BF16 | DType::F16)
            || [x, weight, bias]
                .iter()
                .any(|t| !t.is_contiguous() || t.track_op())
        {
            return layer.forward(x);
        }

        let op = CublasLTBatchMatmul {
            cublaslt: self.0.clone(),
            act: None,
            c: None,
            alpha: None,
            beta: None,
            allow_tf32: false,
        };
        let rows = x.reshape((1, batch * len, width))?;
        match weight.unsqueeze(0)?.apply_op3(&rows, bias, op) {
            Ok(y) => y.reshape((batch, len, ())),
            Err(hanzo_ml::Error::Cuda(err))
                if matches!(
                    err.downcast_ref::<CublasError>(),
                    Some(CublasError(cublasStatus_t::CUBLAS_STATUS_NOT_SUPPORTED))
                ) =>
            {
                layer.forward(x)
            }
            Err(err) => Err(err),
        }
    }
}

pub struct CublasLTBatchMatmulF8Scalar {
    pub cublaslt: Arc<CudaBlasLT>,
    pub act: Option<Activation>,
    pub c: Option<Tensor>,
    pub alpha: Option<f32>,
    pub beta: Option<f32>,
    // Dequantize
    pub a_scale: Tensor,
    pub b_scale: Tensor,
    // Quantize
    pub d_scale: Tensor,
}

impl CublasLTBatchMatmulF8Scalar {
    pub fn fwd_f8e4m3_scalar(
        &self,
        a: &hanzo_ml::CudaStorage,
        a_l: &Layout,
        b: &hanzo_ml::CudaStorage,
        b_l: &Layout,
        bias: Option<&hanzo_ml::CudaStorage>,
        bias_l: Option<&Layout>,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        let dev = a.device();

        // Assume TN
        let (batch_size, m, k) = a_l.shape().dims3()?;
        let (b_0, n, b_2) = b_l.shape().dims3()?;

        if b_2 != k {
            hanzo_ml::bail!("This layer only supports TN layout");
        }

        if b_0 != batch_size {
            hanzo_ml::bail!("`b` must have the same batch size as `a`")
        }

        if !self.a_scale.dims().is_empty() || self.a_scale.dtype() != DType::F32 {
            hanzo_ml::bail!("`a_scale` must be a f32 scalar.");
        }
        if !self.b_scale.dims().is_empty() || self.b_scale.dtype() != DType::F32 {
            hanzo_ml::bail!("`b_scale` must be a f32 scalar.");
        }
        if !self.d_scale.dims().is_empty() || self.d_scale.dtype() != DType::F32 {
            hanzo_ml::bail!("`d_scale` must be a f32 scalar.");
        }
        let (a_s, _) = self.a_scale.storage_and_layout();
        let (b_s, _) = self.b_scale.storage_and_layout();
        let (d_s, _) = self.d_scale.storage_and_layout();

        let a_scale = match &*a_s {
            Storage::Cuda(scale) => scale.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("`a_scale` must be a cuda tensor"),
        };
        let b_scale = match &*b_s {
            Storage::Cuda(scale) => scale.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("`b_scale` must be a cuda tensor"),
        };
        let d_scale = match &*d_s {
            Storage::Cuda(scale) => scale.as_cuda_slice::<f32>()?,
            _ => hanzo_ml::bail!("`d_scale` must be a cuda tensor"),
        };

        let lda = k;
        let ldb = k;
        let ldc = m;

        let out_shape = Shape::from((batch_size, n, m));

        let a = a.as_cuda_slice::<F8E4M3>()?.slice(a_l.start_offset()..);
        let b = b.as_cuda_slice::<F8E4M3>()?.slice(b_l.start_offset()..);

        let (bias, bias_stride) = if let (Some(bias), Some(bias_l)) = (bias, bias_l) {
            if bias_l.dims().len() == 1 {
                if bias_l.shape().dims1()? != m {
                    hanzo_ml::bail!("Bias does not have the correct shape");
                }
                (
                    Some(bias.as_cuda_slice::<bf16>()?.slice(bias_l.start_offset()..)),
                    None,
                )
            } else {
                if bias_l.shape().dims2()?.1 != m {
                    hanzo_ml::bail!("Bias does not have the correct shape");
                }
                if bias_l.shape().dims2()?.0 != batch_size {
                    hanzo_ml::bail!("Bias batch size must match batch size of `a`");
                }
                let bias_stride = bias_l.stride()[0] as i64;
                (
                    Some(bias.as_cuda_slice::<bf16>()?.slice(bias_l.start_offset()..)),
                    Some(bias_stride),
                )
            }
        } else {
            (None, None)
        };

        let (c, stride_c) = if let Some(c) = &self.c {
            let (c, c_l) = c.storage_and_layout();
            let c = match &*c {
                Storage::Cuda(storage) => storage.as_cuda_slice::<bf16>()?,
                _ => hanzo_ml::bail!("`c` must be a cuda tensor"),
            };
            match c_l.contiguous_offsets() {
                Some((o1, o2)) => {
                    if o1 != 0 {
                        hanzo_ml::bail!("`c` start offset must be 0");
                    }
                    if o2 != out_shape.elem_count() {
                        hanzo_ml::bail!("`c` end offset must be {}", out_shape.elem_count())
                    }
                }
                None => hanzo_ml::bail!("`c` has to be contiguous"),
            };

            if c_l.shape().dims3()? != (batch_size, n, m) {
                hanzo_ml::bail!("`c` does not have the correct shape");
            }

            // Set beta to 0.0 if it is not set
            (c.clone(), c_l.stride()[0])
        } else {
            // Allocate out tensor
            (
                unsafe { dev.alloc::<bf16>(out_shape.elem_count())? },
                (n * m),
            )
        };
        let (mut out, stride_c) = (
            unsafe { dev.alloc::<bf16>(out_shape.elem_count())? },
            (n * m),
        );

        let cases = [
            k * std::mem::size_of::<F8E4M3>(),
            k * std::mem::size_of::<F8E4M3>(),
            m * std::mem::size_of::<F8E4M3>(),   // C type size
            lda * std::mem::size_of::<F8E4M3>(), // A type size
            ldb * std::mem::size_of::<F8E4M3>(), // B type size
            ldc * std::mem::size_of::<F8E4M3>(), // C type size
            a.device_ptr(self.cublaslt.stream()).0 as usize,
            b.device_ptr(self.cublaslt.stream()).0 as usize,
            c.device_ptr(self.cublaslt.stream()).0 as usize,
            a_scale.device_ptr(self.cublaslt.stream()).0 as usize,
            b_scale.device_ptr(self.cublaslt.stream()).0 as usize,
            d_scale.device_ptr(self.cublaslt.stream()).0 as usize,
        ];

        for case in cases {
            if case % 16 != 0 {
                hanzo_ml::bail!("F8 cuBLASlt matmul must match all cases described here: https://docs.nvidia.com/cuda/cublas/#tensor-core-usage");
            }
        }

        let config = MatmulConfig {
            transa: true,
            transb: false,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            alpha: self.alpha.unwrap_or(1.0),
            lda: lda as i64,
            ldb: ldb as i64,
            beta: self.beta.unwrap_or(0.0),
            ldc: ldc as i64,
            stride_a: Some(a_l.stride()[0] as i64),
            stride_b: Some(b_l.stride()[0] as i64),
            stride_c: Some(stride_c as i64),
            stride_bias: bias_stride,
            allow_tf32: false,
            batch_size: Some(c_int::try_from(batch_size)?),
        };

        // let mut amaxd = unsafe { dev.alloc_zeros::<f32>(1).w()? };

        unsafe {
            self.cublaslt
                .matmul_fp8_like(
                    config,
                    &a,
                    &b,
                    a_scale,
                    b_scale,
                    d_scale,
                    &c,
                    &mut out,
                    // &mut amaxd,
                    bias.as_ref(),
                    self.act.as_ref(),
                )
                .map_err(|e| hanzo_ml::Error::Cuda(Box::new(e)))?;
        }

        let out = hanzo_ml::CudaStorage::wrap_cuda_slice(out, dev.clone());

        Ok((out, out_shape))
    }
}

/// Fused batch matmul + add + Relu/Gelu activation using CublasLt for F8 dtypes.
///
/// # Arguments
///
/// * `a` - Input tensor of size BxMxK
/// * `b` - Input tensor of size BxNxK
/// * `dequant_a_scale` - F32 scalar tensor, used to `a` the out tensor.
/// * `dequant_b_scale` - F32 scalar tensor, used to `b` the out tensor.
/// * `quantize_scale` - F32 scalar tensor, used to requantize.
/// * `out` - Optional Output tensor of size BxNxK.
///   If set and beta != 0, will be added to the end result of A*B before `act`
/// * `alpha` - Optional scaling factor for A*B
/// * `beta` - Optional scaling factor for C
/// * `bias` - Optional bias tensor of size M
/// * `act` - Optional Gelu or Relu activation. If set, will be added to the end result
/// * `cublaslt` - CublasLt handle
///
/// The resulting tensor is of shape NxM
#[allow(clippy::too_many_arguments)]
pub fn fused_batch_matmul_f8(
    a: &Tensor,
    b: &Tensor,
    dequant_a_scale: &Tensor,
    dequant_b_scale: &Tensor,
    quantize_scale: &Tensor,
    out: Option<&Tensor>,
    alpha: Option<f32>,
    beta: Option<f32>,
    bias: Option<&Tensor>,
    act: Option<Activation>,
    cublaslt: CublasLt,
) -> Result<Tensor> {
    let op = CublasLTBatchMatmulF8Scalar {
        act,
        cublaslt: cublaslt.0,
        c: out.cloned(),
        alpha,
        beta,
        a_scale: dequant_a_scale.clone(),
        b_scale: dequant_b_scale.clone(),
        d_scale: quantize_scale.clone(),
    };

    if let Some(bias) = bias {
        a.apply_op3(b, bias, op)
    } else {
        a.apply_op2(b, op)
    }
}

impl hanzo_ml::CustomOp2 for CublasLTBatchMatmulF8Scalar {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul-f8"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("no cpu support for cublaslt-batch-matmul-f8")
    }

    fn cuda_fwd(
        &self,
        a: &hanzo_ml::CudaStorage,
        a_l: &Layout,
        b: &hanzo_ml::CudaStorage,
        b_l: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        match a.dtype() {
            hanzo_ml::DType::F8E4M3 => self.fwd_f8e4m3_scalar(a, a_l, b, b_l, None, None),
            dt => {
                hanzo_ml::bail!("cublaslt-batch-matmul is only supported for f8e4m3 ({dt:?})")
            }
        }
    }
}

impl hanzo_ml::CustomOp3 for CublasLTBatchMatmulF8Scalar {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul-add-f8"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("no cpu support for cublaslt-batch-matmul-add-f8")
    }

    fn cuda_fwd(
        &self,
        a: &hanzo_ml::CudaStorage,
        a_l: &Layout,
        b: &hanzo_ml::CudaStorage,
        b_l: &Layout,
        bias: &hanzo_ml::CudaStorage,
        bias_l: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        match a.dtype() {
            hanzo_ml::DType::F8E4M3 => {
                self.fwd_f8e4m3_scalar(a, a_l, b, b_l, Some(bias), Some(bias_l))
            }
            dt => {
                hanzo_ml::bail!("cublaslt-batch-matmul-add is only supported for f8e4m3 ({dt:?})")
            }
        }
    }
}

pub struct CublasLTBatchMatmul {
    allow_tf32: bool,
    pub cublaslt: Arc<CudaBlasLT>,
    pub act: Option<Activation>,
    pub c: Option<Tensor>,
    pub alpha: Option<f32>,
    pub beta: Option<f32>,
}

impl CublasLTBatchMatmul {
    pub fn fwd<T: CublasLTDType>(
        &self,
        a: &hanzo_ml::CudaStorage,
        a_l: &Layout,
        b: &hanzo_ml::CudaStorage,
        b_l: &Layout,
        bias: Option<&hanzo_ml::CudaStorage>,
        bias_l: Option<&Layout>,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        let dev = a.device();

        // Assume TN
        let (batch_size, m, k) = a_l.shape().dims3()?;
        let (b_0, n, b_2) = b_l.shape().dims3()?;

        if b_2 != k {
            hanzo_ml::bail!("This layer only supports TN layout");
        }

        if b_0 != batch_size {
            hanzo_ml::bail!("`b` must have the same batch size as `a`")
        }

        let lda = k;
        let ldb = k;
        let ldc = m;

        let out_shape = Shape::from((batch_size, n, m));

        let a = a.as_cuda_slice::<T>()?.slice(a_l.start_offset()..);
        let b = b.as_cuda_slice::<T>()?.slice(b_l.start_offset()..);

        let bias = if let (Some(bias), Some(bias_l)) = (bias, bias_l) {
            if bias_l.shape().dims1()? != m {
                hanzo_ml::bail!("Bias does not have the correct shape");
            }

            Some(bias.as_cuda_slice::<T>()?.slice(bias_l.start_offset()..))
        } else {
            None
        };

        let (mut out, stride_c) = if let Some(c) = &self.c {
            let (c, c_l) = c.storage_and_layout();
            let c = match &*c {
                Storage::Cuda(storage) => storage.as_cuda_slice::<T>()?,
                _ => hanzo_ml::bail!("`c` must be a cuda tensor"),
            };
            match c_l.contiguous_offsets() {
                Some((o1, o2)) => {
                    if o1 != 0 {
                        hanzo_ml::bail!("`c` start offset must be 0");
                    }
                    if o2 != out_shape.elem_count() {
                        hanzo_ml::bail!("`c` end offset must be {}", out_shape.elem_count())
                    }
                }
                None => hanzo_ml::bail!("`c` has to be contiguous"),
            };

            if c_l.shape().dims3()? != (batch_size, n, m) {
                hanzo_ml::bail!("`c` does not have the correct shape");
            }

            // Set beta to 0.0 if it is not set
            (c.clone(), c_l.stride()[0])
        } else {
            // Allocate out tensor
            (unsafe { dev.alloc::<T>(out_shape.elem_count())? }, (n * m))
        };

        let config = MatmulConfig {
            transa: true,
            transb: false,
            m: m as u64,
            n: n as u64,
            k: k as u64,
            alpha: self.alpha.unwrap_or(1.0),
            lda: lda as i64,
            ldb: ldb as i64,
            beta: self.beta.unwrap_or(0.0),
            ldc: ldc as i64,
            stride_a: Some(a_l.stride()[0] as i64),
            stride_b: Some(b_l.stride()[0] as i64),
            stride_c: Some(stride_c as i64),
            stride_bias: None,
            allow_tf32: self.allow_tf32,
            batch_size: Some(c_int::try_from(batch_size)?),
        };

        unsafe {
            self.cublaslt
                .matmul(config, &a, &b, &mut out, bias.as_ref(), self.act.as_ref())
                .map_err(|e| hanzo_ml::Error::Cuda(Box::new(e)))?;
        }

        let out = hanzo_ml::CudaStorage::wrap_cuda_slice(out, dev.clone());

        Ok((out, out_shape))
    }
}

impl hanzo_ml::CustomOp2 for CublasLTBatchMatmul {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("no cpu support for cublaslt-batch-matmul")
    }

    fn cuda_fwd(
        &self,
        a: &hanzo_ml::CudaStorage,
        a_l: &Layout,
        b: &hanzo_ml::CudaStorage,
        b_l: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        match a.dtype() {
            hanzo_ml::DType::F16 => self.fwd::<f16>(a, a_l, b, b_l, None, None),
            hanzo_ml::DType::BF16 => self.fwd::<bf16>(a, a_l, b, b_l, None, None),
            hanzo_ml::DType::F32 => self.fwd::<f32>(a, a_l, b, b_l, None, None),
            dt => {
                hanzo_ml::bail!("cublaslt-batch-matmul is only supported for f16/bf16/f32 ({dt:?})")
            }
        }
    }
}

impl hanzo_ml::CustomOp3 for CublasLTBatchMatmul {
    fn name(&self) -> &'static str {
        "cublaslt-batch-matmul-add"
    }

    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("no cpu support for cublaslt-batch-matmul-add")
    }

    fn cuda_fwd(
        &self,
        a: &hanzo_ml::CudaStorage,
        a_l: &Layout,
        b: &hanzo_ml::CudaStorage,
        b_l: &Layout,
        bias: &hanzo_ml::CudaStorage,
        bias_l: &Layout,
    ) -> Result<(hanzo_ml::CudaStorage, Shape)> {
        match a.dtype() {
            hanzo_ml::DType::F16 => self.fwd::<f16>(a, a_l, b, b_l, Some(bias), Some(bias_l)),
            hanzo_ml::DType::BF16 => self.fwd::<bf16>(a, a_l, b, b_l, Some(bias), Some(bias_l)),
            hanzo_ml::DType::F32 => self.fwd::<f32>(a, a_l, b, b_l, Some(bias), Some(bias_l)),
            dt => hanzo_ml::bail!(
                "cublaslt-batch-matmul-add is only supported for f16/bf16/f32 ({dt:?})"
            ),
        }
    }
}

/// Fused batch matmul + add + Relu/Gelu activation using CublasLt
///
/// # Arguments
///
/// * `a` - Input tensor of size BxMxK
/// * `b` - Input tensor of size BxNxK
/// * `out` - Optional Output tensor of size BxNxK.
///   If set and beta != 0, will be added to the end result of A*B before `act`
/// * `alpha` - Optional scaling factor for A*B
/// * `beta` - Optional scaling factor for C
/// * `bias` - Optional bias tensor of size M
/// * `act` - Optional Gelu or Relu activation. If set, will be added to the end result
/// * `cublaslt` - CublasLt handle
///
/// The resulting tensor is of shape NxM
#[allow(clippy::too_many_arguments)]
pub fn fused_batch_matmul(
    a: &Tensor,
    b: &Tensor,
    out: Option<&Tensor>,
    alpha: Option<f32>,
    beta: Option<f32>,
    bias: Option<&Tensor>,
    act: Option<Activation>,
    cublaslt: CublasLt,
) -> Result<Tensor> {
    let op = CublasLTBatchMatmul {
        allow_tf32: true,
        act,
        cublaslt: cublaslt.0,
        c: out.cloned(),
        alpha,
        beta,
    };

    if let Some(bias) = bias {
        a.apply_op3(b, bias, op)
    } else {
        a.apply_op2(b, op)
    }
}
