use anyhow::Result;

/// Compute cosine similarity between two vectors.
///
/// Vectors must have the same non-zero length; otherwise an error is returned.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() || a.is_empty() {
        anyhow::bail!("vectors must have the same non-zero length");
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for i in 0..a.len() {
        let x = f64::from(a[i]);
        let y = f64::from(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom == 0.0 {
        return Ok(0.0);
    }
    Ok(dot / denom)
}

/// Masked mean pooling over `[batch, seq, hidden]`.
///
/// Validates the shapes before touching any slice so a short or mismatched
/// executor output returns an error instead of panicking with an index-out-of-bounds.
pub fn masked_mean_pool(
    hidden: &[f32],
    batch: usize,
    seq: usize,
    hidden_dim: usize,
    mask: &[u8],
) -> Result<Vec<f32>> {
    let tokens = batch
        .checked_mul(seq)
        .ok_or_else(|| anyhow::anyhow!("shape overflow: batch={batch} seq={seq}"))?;
    let out_len = batch
        .checked_mul(hidden_dim)
        .ok_or_else(|| anyhow::anyhow!("shape overflow: batch={batch} hidden_dim={hidden_dim}"))?;
    let total = tokens.checked_mul(hidden_dim).ok_or_else(|| {
        anyhow::anyhow!("shape overflow: tokens={tokens} hidden_dim={hidden_dim}")
    })?;
    if hidden.len() < total {
        anyhow::bail!(
            "hidden states shorter than [batch, seq, hidden]: got {}, need {total} ({batch} x {seq} x {hidden_dim})",
            hidden.len()
        );
    }
    if mask.len() < tokens {
        anyhow::bail!(
            "attention mask shorter than batch * seq: got {}, need {tokens}",
            mask.len()
        );
    }

    let mut out = vec![0.0f32; out_len];
    let mut counts = vec![0.0f32; batch];
    for (b, count) in counts.iter_mut().enumerate() {
        let out_base = b * hidden_dim;
        for s in 0..seq {
            let idx = b * seq + s;
            if mask[idx] == 0 {
                continue;
            }
            let base = idx * hidden_dim;
            for h in 0..hidden_dim {
                out[out_base + h] += hidden[base + h];
            }
            *count += 1.0;
        }
    }
    for (b, count) in counts.iter().enumerate() {
        if *count > 0.0 {
            let inv = 1.0 / *count;
            let out_base = b * hidden_dim;
            for h in 0..hidden_dim {
                out[out_base + h] *= inv;
            }
        }
    }
    Ok(out)
}

/// L2-normalize each row of `[batch, hidden]` in place.
///
/// Returns an error if `vecs` is shorter than `batch * hidden_dim`.
pub fn l2_normalize_batch(vecs: &mut [f32], batch: usize, hidden_dim: usize) -> Result<()> {
    let need = batch
        .checked_mul(hidden_dim)
        .ok_or_else(|| anyhow::anyhow!("shape overflow: batch={batch} hidden_dim={hidden_dim}"))?;
    if vecs.len() < need {
        anyhow::bail!(
            "vector batch shorter than [batch, hidden]: got {}, need {need} ({batch} x {hidden_dim})",
            vecs.len()
        );
    }
    for b in 0..batch {
        let base = b * hidden_dim;
        let row = &mut vecs[base..base + hidden_dim];
        let mut sum = 0.0f32;
        for x in row.iter() {
            sum += x * x;
        }
        let norm = sum.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for x in row.iter_mut() {
                *x *= inv;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_similarity_identical_vectors() {
        let a = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &a).unwrap() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_orthogonal_vectors() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        assert!(cosine_similarity(&a, &b).unwrap().abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_rejects_differing_lengths() {
        let a = vec![1.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!(cosine_similarity(&a, &b).is_err());
    }

    #[test]
    fn masked_mean_pool_ignores_padding() {
        // seq=4, hidden_dim=2: rows are [1,2] [3,4] [5,6] [7,8]; only the first two
        // tokens are unmasked, so the mean is [2.0, 3.0] and padding is ignored.
        let hidden = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mask = vec![1, 1, 0, 0];
        let pooled = masked_mean_pool(&hidden, 1, 4, 2, &mask).unwrap();
        assert_eq!(pooled[0], 2.0);
        assert_eq!(pooled[1], 3.0);
    }

    #[test]
    fn masked_mean_pool_errors_on_short_hidden() {
        let hidden = vec![1.0, 2.0, 3.0];
        let mask = vec![1, 1, 0, 0];
        assert!(masked_mean_pool(&hidden, 1, 4, 2, &mask).is_err());
    }

    #[test]
    fn masked_mean_pool_errors_on_short_mask() {
        let hidden = vec![0.0; 8];
        let mask = vec![1, 1];
        assert!(masked_mean_pool(&hidden, 1, 4, 2, &mask).is_err());
    }

    #[test]
    fn l2_normalize_batch_scales_rows() {
        let mut vecs = vec![3.0, 4.0, 0.0, 5.0];
        l2_normalize_batch(&mut vecs, 2, 2).unwrap();
        assert!((vecs[0] - 0.6).abs() < 1e-6);
        assert!((vecs[1] - 0.8).abs() < 1e-6);
        assert!((vecs[2]).abs() < 1e-6);
        assert!((vecs[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn l2_normalize_batch_errors_on_short_input() {
        let mut vecs = vec![1.0, 2.0, 3.0];
        assert!(l2_normalize_batch(&mut vecs, 2, 2).is_err());
    }
}
