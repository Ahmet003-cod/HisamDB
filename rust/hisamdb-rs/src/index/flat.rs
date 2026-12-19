use crate::simd::{dot_f32, dot_f32_4rows, norm_sq_f32, normalize_vec};
use crate::types::Metric;
use crate::util::top_k_min_pairs;

/// Exact Flat scan engine using AVX2 4-row unrolled dots and cached `inv_norms`/`sq_norms`.
pub struct FlatIndex;

impl FlatIndex {
    /// Exact scan over contiguous row-major `f32` vectors `(n, dim)`.
    /// Returns top-`k` `(slot_idx, distance)` sorted ascending by distance.
    #[allow(clippy::too_many_arguments)]
    pub fn search_f32(
        query: &[f32],
        vectors: &[f32],
        n: usize,
        dim: usize,
        metric: Metric,
        inv_norms: Option<&[f32]>,
        sq_norms: Option<&[f32]>,
        k: usize,
        deleted_mask: Option<&[bool]>,
        allowed_mask: Option<&[bool]>,
    ) -> Vec<(usize, f32)> {
        if k == 0 || n == 0 || dim == 0 {
            return Vec::new();
        }
        let q_unit = if metric == Metric::Cosine {
            normalize_vec(query)
        } else {
            Vec::new()
        };
        let q_work = if metric == Metric::Cosine {
            q_unit.as_slice()
        } else {
            query
        };
        let q_sq = if metric == Metric::Euclidean {
            norm_sq_f32(query)
        } else {
            0.0
        };

        let mut cands = Vec::with_capacity(if allowed_mask.is_some() { n / 4 } else { n });
        let unfiltered = deleted_mask.is_none() && allowed_mask.is_none();

        if unfiltered {
            let mut i = 0usize;
            while i + 4 <= n {
                let dots = dot_f32_4rows(q_work, vectors, dim, i);
                for lane in 0..4 {
                    let row_i = i + lane;
                    let d = finish_dist(metric, dots[lane], q_sq, row_i, vectors, dim, inv_norms, sq_norms);
                    cands.push((row_i, d));
                }
                i += 4;
            }
            while i < n {
                let row = &vectors[i * dim..(i + 1) * dim];
                let dot = dot_f32(q_work, row);
                let d = finish_dist(metric, dot, q_sq, i, vectors, dim, inv_norms, sq_norms);
                cands.push((i, d));
                i += 1;
            }
        } else {
            for i in 0..n {
                if let Some(del) = deleted_mask {
                    if i < del.len() && del[i] {
                        continue;
                    }
                }
                if let Some(allow) = allowed_mask {
                    if i >= allow.len() || !allow[i] {
                        continue;
                    }
                }
                let row = &vectors[i * dim..(i + 1) * dim];
                let dot = dot_f32(q_work, row);
                let d = finish_dist(metric, dot, q_sq, i, vectors, dim, inv_norms, sq_norms);
                cands.push((i, d));
            }
        }

        top_k_min_pairs(&mut cands, k);
        cands
    }

    /// Exact scan over a pre-filtered list of candidate slot indices.
    #[allow(clippy::too_many_arguments)]
    pub fn search_f32_subset(
        query: &[f32],
        vectors: &[f32],
        dim: usize,
        metric: Metric,
        inv_norms: Option<&[f32]>,
        sq_norms: Option<&[f32]>,
        slots: &[usize],
        k: usize,
    ) -> Vec<(usize, f32)> {
        if k == 0 || slots.is_empty() || dim == 0 {
            return Vec::new();
        }
        let q_unit = if metric == Metric::Cosine {
            normalize_vec(query)
        } else {
            Vec::new()
        };
        let q_work = if metric == Metric::Cosine {
            q_unit.as_slice()
        } else {
            query
        };
        let q_sq = if metric == Metric::Euclidean {
            norm_sq_f32(query)
        } else {
            0.0
        };
        let mut cands = Vec::with_capacity(slots.len());
        for &slot in slots {
            let row = &vectors[slot * dim..(slot + 1) * dim];
            let dot = dot_f32(q_work, row);
            let d = finish_dist(metric, dot, q_sq, slot, vectors, dim, inv_norms, sq_norms);
            cands.push((slot, d));
        }
        top_k_min_pairs(&mut cands, k);
        cands
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn finish_dist(
    metric: Metric,
    dot: f32,
    q_sq: f32,
    row_i: usize,
    vectors: &[f32],
    dim: usize,
    inv_norms: Option<&[f32]>,
    sq_norms: Option<&[f32]>,
) -> f32 {
    match metric {
        Metric::Cosine => {
            let inv = inv_norms.map(|s| s[row_i]).unwrap_or_else(|| {
                let rn = norm_sq_f32(&vectors[row_i * dim..(row_i + 1) * dim]).sqrt();
                if rn > 0.0 { 1.0 / rn } else { 0.0 }
            });
            1.0 - (dot * inv).clamp(-1.0, 1.0)
        }
        Metric::DotProduct => -dot,
        Metric::Euclidean => {
            let r_sq = sq_norms
                .map(|s| s[row_i])
                .unwrap_or_else(|| norm_sq_f32(&vectors[row_i * dim..(row_i + 1) * dim]));
            (q_sq + r_sq - 2.0 * dot).max(0.0).sqrt()
        }
    }
}
