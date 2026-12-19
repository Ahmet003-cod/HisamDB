use crate::simd::{f16_dot_f32, norm_sq_f32};
use crate::types::Metric;
use crate::util::{f16_to_f32, f32_to_f16};

/// IEEE 754 binary16 quantizer (2x RAM savings, ~100% recall).
pub struct Float16Quantizer;

impl Float16Quantizer {
    pub fn encode(vectors: &[f32]) -> Vec<u16> {
        vectors.iter().map(|&v| f32_to_f16(v)).collect()
    }

    pub fn decode(encoded: &[u16]) -> Vec<f32> {
        encoded.iter().map(|&h| f16_to_f32(h)).collect()
    }

    /// Compute `(sq_norms, inv_norms)` from packed `f16` rows without allocating a full `f32` copy.
    pub fn compute_norms(db_f16: &[u16], n: usize, dim: usize) -> (Vec<f32>, Vec<f32>) {
        let mut sq = vec![0.0f32; n];
        let mut inv = vec![0.0f32; n];
        let mut scratch = vec![0.0f32; dim];
        for i in 0..n {
            let row = &db_f16[i * dim..(i + 1) * dim];
            for j in 0..dim {
                scratch[j] = f16_to_f32(row[j]);
            }
            let s = norm_sq_f32(&scratch);
            sq[i] = s;
            let nrm = s.sqrt();
            if nrm > 0.0 {
                inv[i] = 1.0 / nrm;
            }
        }
        (sq, inv)
    }

    /// Compute distance between a query and a single `f16` row using F16C+AVX2+FMA3 when available.
    #[inline]
    pub fn distance_row(
        q: &[f32],
        q_unit: &[f32],
        q_sq: f32,
        row_f16: &[u16],
        inv_norm: f32,
        sq_norm: f32,
        metric: Metric,
    ) -> f32 {
        match metric {
            Metric::Cosine => {
                let sim = (f16_dot_f32(q_unit, row_f16) * inv_norm).clamp(-1.0, 1.0);
                1.0 - sim
            }
            Metric::DotProduct => -f16_dot_f32(q, row_f16),
            Metric::Euclidean => {
                let dot = f16_dot_f32(q, row_f16);
                (q_sq + sq_norm - 2.0 * dot).max(0.0).sqrt()
            }
        }
    }
}
