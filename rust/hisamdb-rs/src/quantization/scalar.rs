use crate::error::{HisamError, Result};
use crate::simd::{dot_f32, int8_dot_f32_matrix, norm_sq_f32, normalize_vec};
use crate::types::Metric;
use crate::util::crc32;

const SQ_MAGIC: &[u8; 8] = b"HDBSQ001";

/// Overflow-free asymmetric INT8 scalar quantizer (4x memory reduction).
///
/// Reconstructed vector: `x_hat = scale * q + bias` where
/// `scale = (max - min) / 255.0` and `bias = min + 128.0 * scale`.
#[derive(Debug, Clone)]
pub struct ScalarQuantizer {
    pub percentile: Option<f32>,
    pub dimension: usize,
    pub min_vals: Vec<f32>,
    pub max_vals: Vec<f32>,
    pub range_vals: Vec<f32>,
    pub scale: Vec<f32>,
    pub bias: Vec<f32>,
    fitted: bool,
}

impl ScalarQuantizer {
    pub fn new(percentile: Option<f32>) -> Result<Self> {
        if let Some(p) = percentile {
            if !(p > 0.5 && p <= 1.0) {
                return Err(HisamError::InvalidConfig(
                    "percentile must be in (0.5, 1.0]".into(),
                ));
            }
        }
        Ok(Self {
            percentile,
            dimension: 0,
            min_vals: Vec::new(),
            max_vals: Vec::new(),
            range_vals: Vec::new(),
            scale: Vec::new(),
            bias: Vec::new(),
            fitted: false,
        })
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted
    }

    pub fn fit(&mut self, vectors: &[f32], n: usize, dim: usize) -> Result<()> {
        if n == 0 || dim == 0 || vectors.len() < n * dim {
            return Err(HisamError::InvalidVector(
                "ScalarQuantizer::fit requires non-empty matrix".into(),
            ));
        }

        let mut min_vals = vec![f32::INFINITY; dim];
        let mut max_vals = vec![f32::NEG_INFINITY; dim];

        if let Some(p) = self.percentile.filter(|&p| p < 1.0) {
            let low_q = ((1.0 - p) * 0.5) as f64;
            let high_q = 1.0 - low_q;
            let mut col = vec![0.0f32; n];
            for j in 0..dim {
                for i in 0..n {
                    col[i] = vectors[i * dim + j];
                }
                col.sort_unstable_by(|a, b| a.total_cmp(b));
                let lo_pos = low_q * (n.saturating_sub(1)) as f64;
                let hi_pos = high_q * (n.saturating_sub(1)) as f64;
                min_vals[j] = interp_sorted(&col, lo_pos);
                max_vals[j] = interp_sorted(&col, hi_pos);
            }
        } else {
            for i in 0..n {
                let row = &vectors[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    let v = row[j];
                    if v < min_vals[j] {
                        min_vals[j] = v;
                    }
                    if v > max_vals[j] {
                        max_vals[j] = v;
                    }
                }
            }
        }

        let mut range_vals = vec![0.0f32; dim];
        let mut scale = vec![0.0f32; dim];
        let mut bias = vec![0.0f32; dim];
        for j in 0..dim {
            let mut r = max_vals[j] - min_vals[j];
            if r == 0.0 || !r.is_finite() {
                r = 1.0;
            }
            range_vals[j] = r;
            let s = r / 255.0;
            scale[j] = s;
            bias[j] = min_vals[j] + 128.0 * s;
        }

        self.dimension = dim;
        self.min_vals = min_vals;
        self.max_vals = max_vals;
        self.range_vals = range_vals;
        self.scale = scale;
        self.bias = bias;
        self.fitted = true;
        Ok(())
    }

    pub fn encode(&self, vectors: &[f32], n: usize) -> Result<Vec<i8>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ScalarQuantizer".into()));
        }
        let d = self.dimension;
        if vectors.len() < n * d {
            return Err(HisamError::DimensionMismatch {
                expected: n * d,
                got: vectors.len(),
            });
        }
        let mut out = vec![0i8; n * d];
        for i in 0..n {
            let row = &vectors[i * d..(i + 1) * d];
            let dst = &mut out[i * d..(i + 1) * d];
            for j in 0..d {
                let norm = (row[j] - self.min_vals[j]) / self.range_vals[j];
                let q = (norm * 255.0 - 128.0).clamp(-128.0, 127.0).round_ties_even();
                dst[j] = q as i8;
            }
        }
        Ok(out)
    }

    pub fn decode(&self, quantized: &[i8], n: usize) -> Result<Vec<f32>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ScalarQuantizer".into()));
        }
        let d = self.dimension;
        let mut out = vec![0.0f32; n * d];
        for i in 0..n {
            let row = &quantized[i * d..(i + 1) * d];
            let dst = &mut out[i * d..(i + 1) * d];
            for j in 0..d {
                dst[j] = (row[j] as f32) * self.scale[j] + self.bias[j];
            }
        }
        Ok(out)
    }

    /// Precompute `(scaled_sq_norms, recon_inv_norms)` (8 bytes/vector).
    pub fn precompute_db_norms(&self, db_i8: &[i8], n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ScalarQuantizer".into()));
        }
        let d = self.dimension;
        let mut scaled_sq = vec![0.0f32; n];
        let mut recon_inv = vec![0.0f32; n];
        for i in 0..n {
            let row = &db_i8[i * d..(i + 1) * d];
            let mut s_sq = 0.0f32;
            let mut r_sq = 0.0f32;
            for j in 0..d {
                let sq = (row[j] as f32) * self.scale[j];
                s_sq += sq * sq;
                let r = sq + self.bias[j];
                r_sq += r * r;
            }
            scaled_sq[i] = s_sq;
            let rn = r_sq.sqrt();
            if rn > 0.0 {
                recon_inv[i] = 1.0 / rn;
            }
        }
        Ok((scaled_sq, recon_inv))
    }

    /// Compute asymmetric distances from `query` to all `n` quantized rows into `out`.
    pub fn compute_distances(
        &self,
        query: &[f32],
        db_i8: &[i8],
        n: usize,
        metric: Metric,
        scaled_sq: Option<&[f32]>,
        recon_inv: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<()> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ScalarQuantizer".into()));
        }
        if n == 0 {
            return Ok(());
        }
        let d = self.dimension;
        if query.len() != d {
            return Err(HisamError::DimensionMismatch {
                expected: d,
                got: query.len(),
            });
        }
        debug_assert!(out.len() >= n && db_i8.len() >= n * d);

        match metric {
            Metric::Euclidean => {
                let mut qp = vec![0.0f32; d];
                let mut w = vec![0.0f32; d];
                for j in 0..d {
                    let v = query[j] - self.bias[j];
                    qp[j] = v;
                    w[j] = v * self.scale[j];
                }
                let q_sq = norm_sq_f32(&qp);
                int8_dot_f32_matrix(&w, db_i8, n, d, out);
                if let Some(ssq) = scaled_sq {
                    for i in 0..n {
                        out[i] = (q_sq + ssq[i] - 2.0 * out[i]).max(0.0).sqrt();
                    }
                } else {
                    for i in 0..n {
                        let row = &db_i8[i * d..(i + 1) * d];
                        let mut c_sq = 0.0f32;
                        for j in 0..d {
                            let sq = (row[j] as f32) * self.scale[j];
                            c_sq += sq * sq;
                        }
                        out[i] = (q_sq + c_sq - 2.0 * out[i]).max(0.0).sqrt();
                    }
                }
            }
            Metric::DotProduct => {
                let mut w = vec![0.0f32; d];
                for j in 0..d {
                    w[j] = query[j] * self.scale[j];
                }
                let const_bias = dot_f32(query, &self.bias);
                int8_dot_f32_matrix(&w, db_i8, n, d, out);
                for v in &mut out[..n] {
                    *v = -(*v + const_bias);
                }
            }
            Metric::Cosine => {
                let q_unit = normalize_vec(query);
                let mut w = vec![0.0f32; d];
                for j in 0..d {
                    w[j] = q_unit[j] * self.scale[j];
                }
                let const_bias = dot_f32(&q_unit, &self.bias);
                let owned_inv;
                let inv_slice = match recon_inv {
                    Some(s) => s,
                    None => {
                        owned_inv = self.precompute_db_norms(db_i8, n)?.1;
                        &owned_inv
                    }
                };
                int8_dot_f32_matrix(&w, db_i8, n, d, out);
                for i in 0..n {
                    let sim = ((out[i] + const_bias) * inv_slice[i]).clamp(-1.0, 1.0);
                    out[i] = 1.0 - sim;
                }
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ScalarQuantizer".into()));
        }
        let d = self.dimension;
        let mut payload = Vec::with_capacity(d * 4 * 5);
        for arr in [
            &self.min_vals,
            &self.max_vals,
            &self.range_vals,
            &self.scale,
            &self.bias,
        ] {
            for &v in arr {
                payload.extend_from_slice(&v.to_le_bytes());
            }
        }
        let crc = crc32(&payload);
        let pct_bits = self.percentile.unwrap_or(-1.0).to_le_bytes();
        let mut buf = Vec::with_capacity(20 + payload.len());
        buf.extend_from_slice(SQ_MAGIC);
        buf.extend_from_slice(&(d as u32).to_le_bytes());
        buf.extend_from_slice(&pct_bits);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&payload);
        Ok(buf)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 20 || &data[0..8] != SQ_MAGIC {
            return Err(HisamError::DataCorruption(
                "invalid ScalarQuantizer header".into(),
            ));
        }
        let d = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let pct_raw = f32::from_le_bytes(data[12..16].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(data[16..20].try_into().unwrap());
        let payload = &data[20..];
        if crc32(payload) != expected_crc {
            return Err(HisamError::DataCorruption(
                "ScalarQuantizer CRC32 mismatch".into(),
            ));
        }
        if payload.len() != d * 4 * 5 {
            return Err(HisamError::DataCorruption(
                "ScalarQuantizer payload size mismatch".into(),
            ));
        }
        let read_vec = |offset: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(d);
            for j in 0..d {
                let s = offset + j * 4;
                v.push(f32::from_le_bytes(payload[s..s + 4].try_into().unwrap()));
            }
            v
        };
        let min_vals = read_vec(0);
        let max_vals = read_vec(d * 4);
        let range_vals = read_vec(d * 8);
        let scale = read_vec(d * 12);
        let bias = read_vec(d * 16);
        Ok(Self {
            percentile: if pct_raw >= 0.0 { Some(pct_raw) } else { None },
            dimension: d,
            min_vals,
            max_vals,
            range_vals,
            scale,
            bias,
            fitted: true,
        })
    }

    pub fn memory_bytes(&self, n_vectors: usize) -> usize {
        n_vectors * self.dimension + self.dimension * 4 * 5
    }
}

fn interp_sorted(sorted: &[f32], pos: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = (pos - lo as f64) as f32;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}
