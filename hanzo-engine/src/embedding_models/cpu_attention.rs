use gemm::{gemm, Parallelism};
use hanzo_ml::{DType, Device, Layout, Result, Storage, Tensor};
use rayon::prelude::*;

const QUERY_ROWS: usize = 64;

#[derive(Clone, Copy)]
pub(super) enum Mask<'a> {
    Bidirectional(Option<&'a Tensor>),
    Causal,
}

enum Product {
    Scores { scale: f32 },
    Context,
}

// The outer loop owns parallelism. Starting another Rayon job for every head and tile is expensive.
fn product(lhs: &[f32], rhs: &[f32], out: &mut [f32], depth: usize, op: Product) {
    let (m, n) = (lhs.len() / depth, rhs.len() / depth);
    assert_eq!(Some(out.len()), m.checked_mul(n));
    let (cs, rs, scale) = match op {
        Product::Scores { scale } => (depth as isize, 1, scale),
        Product::Context => (1, n as isize, 1.),
    };
    // SAFETY: lhs and rhs contain m*depth and n*depth elements, with K read transposed for scores.
    // The disjoint output holds exactly m*n row-major elements.
    unsafe {
        gemm(
            m,
            n,
            depth,
            out.as_mut_ptr(),
            1,
            n as isize,
            false,
            lhs.as_ptr(),
            1,
            depth as isize,
            rhs.as_ptr(),
            cs,
            rs,
            0.,
            scale,
            false,
            false,
            false,
            Parallelism::None,
        );
    }
}

fn softmax(row: &mut [f32]) {
    const LANES: usize = 16;
    // Independent lanes let the compiler vectorize the two reductions.
    let mut max = [f32::NEG_INFINITY; LANES];
    let chunks = row.chunks_exact(LANES);
    let rest = chunks.remainder();
    for chunk in chunks {
        for (m, &x) in max.iter_mut().zip(chunk) {
            *m = m.max(x);
        }
    }
    let max = max
        .iter()
        .chain(rest)
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    for x in row.iter_mut() {
        *x -= max;
    }
    hanzo_ml::cpu::vmath::exp_in_place(row);
    let mut sum = [0f32; LANES];
    let chunks = row.chunks_exact(LANES);
    let rest = chunks.remainder();
    for chunk in chunks {
        for (s, &x) in sum.iter_mut().zip(chunk) {
            *s += x;
        }
    }
    let inv = sum.iter().chain(rest).sum::<f32>().recip();
    for x in row {
        *x *= inv;
    }
}

fn data<'a>(storage: &'a Storage, layout: &Layout) -> Result<&'a [f32]> {
    let Storage::Cpu(cpu) = storage else {
        hanzo_ml::bail!("expected CPU attention inputs")
    };
    let Some((start, end)) = layout.contiguous_offsets() else {
        hanzo_ml::bail!("expected contiguous Q, K and V")
    };
    Ok(&cpu.as_slice::<f32>()?[start..end])
}

// Self-attention only. Grouped heads share K/V, and the only score buffer is a tile of one head.
pub(super) fn forward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    mask: Mask<'_>,
) -> Result<Tensor> {
    let (batch, heads, len, dim) = q.dims4()?;
    let kv_heads = k.dim(1)?;
    if kv_heads == 0
        || !heads.is_multiple_of(kv_heads)
        || len == 0
        || dim == 0
        || k.dims4()? != (batch, kv_heads, len, dim)
        || v.shape() != k.shape()
    {
        hanzo_ml::bail!(
            "incompatible self-attention shapes {:?} {:?} {:?}",
            q.shape(),
            k.shape(),
            v.shape()
        );
    }
    let groups = heads / kv_heads;
    let causal = matches!(mask, Mask::Causal);
    let bias = match mask {
        Mask::Bidirectional(Some(t)) => {
            if t.dims4()? != (batch, 1, 1, len) {
                hanzo_ml::bail!("expected a per-sequence key mask")
            }
            Some(t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
        }
        _ => None,
    };

    let dtype = q.dtype();
    let q = q.to_dtype(DType::F32)?.contiguous()?;
    let k = k.to_dtype(DType::F32)?.contiguous()?;
    let v = v.to_dtype(DType::F32)?.contiguous()?;
    let (qs, ql) = q.storage_and_layout();
    let (ks, kl) = k.storage_and_layout();
    let (vs, vl) = v.storage_and_layout();
    let q = data(&qs, ql)?;
    let k = data(&ks, kl)?;
    let v = data(&vs, vl)?;
    let mut out = vec![0f32; q.len()];
    let stride = len * dim;
    out.par_chunks_mut(stride)
        .enumerate()
        .for_each(|(head, output)| {
            let kv = head / groups * stride;
            let start = head / heads * len;
            let bias = bias.as_ref().map(|b| &b[start..start + len]);
            output
                .par_chunks_mut(QUERY_ROWS * dim)
                .enumerate()
                .for_each_init(Vec::new, |scores, (tile, dst)| {
                    let first = tile * QUERY_ROWS;
                    let rows = dst.len() / dim;
                    // A causal tile needs keys up to its last query row; each row then
                    // normalizes only its own visible prefix.
                    let keys = if causal { first + rows } else { len };
                    let offset = head * stride + first * dim;
                    let q = &q[offset..offset + dst.len()];
                    let k = &k[kv..kv + keys * dim];
                    let v = &v[kv..kv + keys * dim];
                    scores.resize(rows * keys, 0.);
                    product(q, k, scores, dim, Product::Scores { scale });
                    for (i, row) in scores.chunks_exact_mut(keys).enumerate() {
                        if let Some(bias) = bias {
                            for (score, bias) in row.iter_mut().zip(bias) {
                                *score += bias;
                            }
                        }
                        let valid = if causal { first + i + 1 } else { keys };
                        let (visible, future) = row.split_at_mut(valid);
                        softmax(visible);
                        future.fill(0.);
                    }
                    product(scores, v, dst, keys, Product::Context);
                });
        });
    Tensor::from_vec(out, (batch, heads, len, dim), &Device::Cpu)?.to_dtype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::repeat_kv;
    use hanzo_ml::D;

    #[test]
    fn tiled_embeddings_match_dense_attention_across_tile_boundary() -> Result<()> {
        let len = QUERY_ROWS + 3;
        let device = &Device::Cpu;
        let values = |heads, phase| {
            let data = (0..2 * len * heads * 8)
                .map(|i| f32::from(u8::try_from((i + phase) % 23).unwrap()) / 13. - 0.7)
                .collect::<Vec<_>>();
            Tensor::from_vec(data, (2, len, heads, 8), device)?.transpose(1, 2)
        };
        let pad = Tensor::from_vec(
            (0..2 * len)
                .map(|i| if i % 5 == 0 { -10000f32 } else { 0. })
                .collect::<Vec<_>>(),
            (2, 1, 1, len),
            device,
        )?;
        let causal = Tensor::from_vec(
            (0..len * len)
                .map(|i| {
                    if i % len > i / len {
                        f32::NEG_INFINITY
                    } else {
                        0.
                    }
                })
                .collect::<Vec<_>>(),
            (len, len),
            device,
        )?;
        for (groups, mask, bias) in [
            (1, Mask::Bidirectional(Some(&pad)), &pad),
            (2, Mask::Causal, &causal),
        ] {
            let q = values(4, 1)?;
            let k = values(4 / groups, 3)?;
            let v = values(4 / groups, 9)?;
            let kr = repeat_kv(k.contiguous()?, groups)?;
            let vr = repeat_kv(v.contiguous()?, groups)?;
            let scores = (q.contiguous()?.matmul(&kr.t()?)? * 0.25)?.broadcast_add(bias)?;
            let expected = hanzo_nn::ops::softmax(&scores, D::Minus1)?.matmul(&vr)?;
            for (dtype, tolerance) in [(DType::F32, 1e-5), (DType::F16, 1e-3), (DType::BF16, 1e-2)]
            {
                let got = forward(
                    &q.to_dtype(dtype)?,
                    &k.to_dtype(dtype)?,
                    &v.to_dtype(dtype)?,
                    0.25,
                    mask,
                )?;
                assert_eq!(got.dtype(), dtype);
                let error = (got.to_dtype(DType::F32)? - &expected)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(
                    error < tolerance,
                    "groups={groups} dtype={dtype:?} error={error}"
                );
            }
        }
        Ok(())
    }
}
