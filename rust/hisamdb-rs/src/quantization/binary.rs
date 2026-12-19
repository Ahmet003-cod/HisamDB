use crate::error::{HisamError, Result};
use crate::simd::{binary_hamming_u64_matrix, dot_f32, norm_sq_f32, normalize_vec};
use crate::types::Metric;
use crate::util::{crc32, top_k_min_pairs};

const BQ_MAGIC: &[u8; 8] = b"HDBBQ001";

/// 1-Bit Binary Quantizer packed into 64-bit words for hardware `POPCNT` Hamming scan
/// (32x memory reduction), with optional two-stage Float32 exact rescoring.
#[derive(Debug, Clone)]
pub struct BinaryQuantizer {
    pub use_mean_threshold: bool,
    pub dimension: usize,
    pub words_per_vec: usize,
    pub thresholds: Vec<f32>,
    fitted: bool,
}

impl BinaryQuantizer {
    pub fn new(use_mean_threshold: bool) -> Self {
        Self {
            use_mean_threshold,
            dimension: 0,
            words_per_vec: 0,
            thresholds: Vec::new(),
            fitted: false,
        }
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted
    }

    pub fn fit(&mut self, vectors: &[f32], n: usize, dim: usize) -> Result<()> {
        if n == 0 || dim == 0 || vectors.len() < n * dim {
            return Err(HisamError::InvalidVector(
                "BinaryQuantizer::fit requires non-empty matrix".into(),
            ));
        }
        let mut thresholds = vec![0.0f32; dim];
        if self.use_mean_threshold {
            let mut sums = vec![0.0f64; dim];
            for i in 0..n {
                let row = &vectors[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    sums[j] += row[j] as f64;
                }
            }
            let inv_n = 1.0 / n as f64;
            for j in 0..dim {
                thresholds[j] = (sums[j] * inv_n) as f32;
            }
        }
        self.dimension = dim;
        self.words_per_vec = (dim + 63) / 64;
        self.thresholds = thresholds;
        self.fitted = true;
        Ok(())
    }

    pub fn encode(&self, vectors: &[f32], n: usize) -> Result<Vec<u64>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("BinaryQuantizer".into()));
        }
        let d = self.dimension;
        let w = self.words_per_vec;
        let mut out = vec![0u64; n * w];
        for i in 0..n {
            let row = &vectors[i * d..(i + 1) * d];
            let dst = &mut out[i * w..(i + 1) * w];
            self.encode_row_into(row, dst);
        }
        Ok(out)
    }

    pub fn encode_one(&self, vector: &[f32]) -> Result<Vec<u64>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("BinaryQuantizer".into()));
        }
        if vector.len() != self.dimension {
            return Err(HisamError::DimensionMismatch {
                expected: self.dimension,
                got: vector.len(),
            });
        }
        let mut dst = vec![0u64; self.words_per_vec];
        self.encode_row_into(vector, &mut dst);
        Ok(dst)
    }

    #[inline]
    fn encode_row_into(&self, row: &[f32], dst: &mut [u64]) {
        dst.fill(0);
        for (j, (&v, &thr)) in row.iter().zip(self.thresholds.iter()).enumerate() {
            if v > thr {
                dst[j >> 6] |= 1u64 << (j & 63);
            }
        }
    }

    pub fn hamming_distances(
        &self,
        query_words: &[u64],
        db_words: &[u64],
        n: usize,
        out: &mut [u32],
    ) {
        binary_hamming_u64_matrix(query_words, db_words, n, self.words_per_vec, out);
    }

    /// Two-stage Binary POPCNT candidate retrieval + optional Float32 exact rescoring.
    #[allow(clippy::too_many_arguments)]
    pub fn search_with_rescore(
        &self,
        query: &[f32],
        db_words: &[u64],
        raw_vectors: Option<&[f32]>,
        inv_norms: Option<&[f32]>,
        sq_norms: Option<&[f32]>,
        n: usize,
        metric: Metric,
        k: usize,
        rescore_multiplier: usize,
        deleted_mask: Option<&[bool]>,
        allowed_mask: Option<&[bool]>,
    ) -> Result<Vec<(usize, f32)>> {
        if k == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let q_words = self.encode_one(query)?;
        let mut ham = vec![0u32; n];
        self.hamming_distances(&q_words, db_words, n, &mut ham);

        let inv_dim = 1.0f32 / (self.dimension.max(1) as f32);
        let mult = if raw_vectors.is_some() {
            rescore_multiplier.max(1)
        } else {
            1
        };
        let cand_k = (k.saturating_mul(mult)).min(n);

        let mut cands = Vec::with_capacity(n);
        for (i, &hd) in ham.iter().enumerate() {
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
            cands.push((i, (hd as f32) * inv_dim));
        }

        if cands.is_empty() {
            return Ok(Vec::new());
        }

        if raw_vectors.is_none() || mult == 1 {
            top_k_min_pairs(&mut cands, k);
            return Ok(cands);
        }

        top_k_min_pairs(&mut cands, cand_k);
        let raw = raw_vectors.unwrap();
        let dim = self.dimension;
        let q_unit = if metric == Metric::Cosine {
            normalize_vec(query)
        } else {
            Vec::new()
        };
        let q_sq = if metric == Metric::Euclidean {
            norm_sq_f32(query)
        } else {
            0.0
        };

        for (slot, dist) in &mut cands {
            let row = &raw[*slot * dim..(*slot + 1) * dim];
            *dist = match metric {
                Metric::Cosine => {
                    let inv = inv_norms
                        .map(|s| s[*slot])
                        .unwrap_or_else(|| {
                            let rn = norm_sq_f32(row).sqrt();
                            if rn > 0.0 { 1.0 / rn } else { 0.0 }
                        });
                    1.0 - (dot_f32(&q_unit, row) * inv).clamp(-1.0, 1.0)
                }
                Metric::DotProduct => -dot_f32(query, row),
                Metric::Euclidean => {
                    let r_sq = sq_norms
                        .map(|s| s[*slot])
                        .unwrap_or_else(|| norm_sq_f32(row));
                    (q_sq + r_sq - 2.0 * dot_f32(query, row)).max(0.0).sqrt()
                }
            };
        }
        top_k_min_pairs(&mut cands, k);
        Ok(cands)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("BinaryQuantizer".into()));
        }
        let mut payload = Vec::with_capacity(self.thresholds.len() * 4);
        for &t in &self.thresholds {
            payload.extend_from_slice(&t.to_le_bytes());
        }
        let crc = crc32(&payload);
        let mut buf = Vec::with_capacity(20 + payload.len());
        buf.extend_from_slice(BQ_MAGIC);
        buf.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        buf.extend_from_slice(&[self.use_mean_threshold as u8, 0, 0, 0]);
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&payload);
        Ok(buf)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 20 || &data[0..8] != BQ_MAGIC {
            return Err(HisamError::DataCorruption(
                "invalid BinaryQuantizer header".into(),
            ));
        }
        let dim = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let use_mean = data[12] != 0;
        let expected_crc = u32::from_le_bytes(data[16..20].try_into().unwrap());
        let payload = &data[20..];
        if crc32(payload) != expected_crc || payload.len() != dim * 4 {
            return Err(HisamError::DataCorruption(
                "BinaryQuantizer CRC32 or size mismatch".into(),
            ));
        }
        let mut thresholds = Vec::with_capacity(dim);
        for j in 0..dim {
            let s = j * 4;
            thresholds.push(f32::from_le_bytes(payload[s..s + 4].try_into().unwrap()));
        }
        Ok(Self {
            use_mean_threshold: use_mean,
            dimension: dim,
            words_per_vec: (dim + 63) / 64,
            thresholds,
            fitted: true,
        })
    }

    pub fn memory_bytes(&self, n_vectors: usize) -> usize {
        n_vectors * self.words_per_vec * 8 + self.dimension * 4
    }
}
