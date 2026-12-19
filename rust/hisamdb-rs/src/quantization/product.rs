use crate::error::{HisamError, Result};
use crate::simd::{dot_f32, norm_sq_f32, normalize_into, pq_adc_u8};
use crate::types::Metric;
use crate::util::{crc32, Rng};

const PQ_MAGIC: &[u8; 8] = b"HDBPQ001";

/// Automatically pick a subvector count `M` matching Python HisamDB's heuristic.
pub fn choose_subvectors(dimension: usize, requested_m: Option<usize>) -> usize {
    if let Some(m) = requested_m {
        return m.max(1).min(dimension.max(1));
    }
    for cand in [64usize, 48, 32, 16, 8, 4, 2, 1] {
        if dimension % cand == 0 && dimension / cand >= 4 {
            return cand;
        }
    }
    dimension.clamp(1, 16)
}

/// Product Quantizer (PQ): subspace K-Means++ compression + L1-cache tiled ADC.
#[derive(Debug, Clone)]
pub struct ProductQuantizer {
    pub requested_subvectors: Option<usize>,
    pub n_subvectors: usize,
    pub n_centroids: usize,
    pub metric: Metric,
    pub n_iter: usize,
    pub seed: u64,
    pub dimension: usize,
    pub padded_dim: usize,
    pub sub_dim: usize,
    /// Flat codebooks `(M, K_s, sub_dim)` in row-major order.
    pub codebooks: Vec<f32>,
    /// Squared norms `(M, K_s)` of each codebook centroid.
    pub codebook_sq_norms: Vec<f32>,
    fitted: bool,
}

impl ProductQuantizer {
    pub fn new(
        n_subvectors: Option<usize>,
        n_centroids: usize,
        metric: Metric,
        n_iter: usize,
        seed: u64,
    ) -> Result<Self> {
        if !(1..=256).contains(&n_centroids) {
            return Err(HisamError::InvalidConfig(
                "pq_centroids must be in [1, 256]".into(),
            ));
        }
        Ok(Self {
            requested_subvectors: n_subvectors,
            n_subvectors: n_subvectors.unwrap_or(0),
            n_centroids,
            metric,
            n_iter: n_iter.max(1),
            seed,
            dimension: 0,
            padded_dim: 0,
            sub_dim: 0,
            codebooks: Vec::new(),
            codebook_sq_norms: Vec::new(),
            fitted: false,
        })
    }

    pub fn is_fitted(&self) -> bool {
        self.fitted
    }

    fn prepare_padded(&self, vectors: &[f32], n: usize) -> Vec<f32> {
        let d = self.dimension;
        let pd = self.padded_dim;
        let mut out = vec![0.0f32; n * pd];
        for i in 0..n {
            let src = &vectors[i * d..(i + 1) * d];
            let dst = &mut out[i * pd..i * pd + d];
            if self.metric == Metric::Cosine {
                normalize_into(src, dst);
            } else {
                dst.copy_from_slice(src);
            }
        }
        out
    }

    /// Train subspace codebooks using K-Means++ + Lloyd iterations (parallel across subspaces).
    pub fn fit(
        &mut self,
        vectors: &[f32],
        n: usize,
        dim: usize,
        sample_size: Option<usize>,
    ) -> Result<()> {
        if n == 0 || dim == 0 || vectors.len() < n * dim {
            return Err(HisamError::InvalidVector(
                "ProductQuantizer::fit requires non-empty matrix".into(),
            ));
        }

        self.dimension = dim;
        let m_cnt = choose_subvectors(dim, self.requested_subvectors);
        let sub_dim = (dim + m_cnt - 1) / m_cnt;
        let padded_dim = m_cnt * sub_dim;
        let actual_k = self.n_centroids.min(n);
        self.n_subvectors = m_cnt;
        self.sub_dim = sub_dim;
        self.padded_dim = padded_dim;
        self.n_centroids = actual_k;

        let mut rng = Rng::seed_from_u64(self.seed);
        let max_train = sample_size.unwrap_or_else(|| (actual_k * 64).max(16_384));
        let (train_n, train_pad) = if n > max_train {
            let idx = rng.sample_indices_without_replacement(n, max_train);
            let mut buf = vec![0.0f32; idx.len() * padded_dim];
            for (row_i, &src_i) in idx.iter().enumerate() {
                let src = &vectors[src_i * dim..(src_i + 1) * dim];
                let dst = &mut buf[row_i * padded_dim..row_i * padded_dim + dim];
                if self.metric == Metric::Cosine {
                    normalize_into(src, dst);
                } else {
                    dst.copy_from_slice(src);
                }
            }
            (idx.len(), buf)
        } else {
            (n, self.prepare_padded(vectors, n))
        };

        let n_iter = self.n_iter;
        let base_seed = self.seed;

        let mut cb_results: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(m_cnt);
        let num_threads = if train_n >= 2048 && m_cnt >= 4 {
            std::thread::available_parallelism()
                .map(|p| p.get().min(m_cnt).min(8))
                .unwrap_or(1)
        } else {
            1
        };

        if num_threads <= 1 {
            for m in 0..m_cnt {
                cb_results.push(fit_one_subspace(
                    &train_pad,
                    train_n,
                    padded_dim,
                    m,
                    sub_dim,
                    actual_k,
                    n_iter,
                    base_seed.wrapping_add((m as u64 + 1).wrapping_mul(0x9E37_79B9)),
                ));
            }
        } else {
            let mut slots: Vec<Option<(Vec<f32>, Vec<f32>)>> =
                (0..m_cnt).map(|_| None).collect();
            let chunk_size = (m_cnt + num_threads - 1) / num_threads;
            std::thread::scope(|s| {
                for (t_idx, slot_chunk) in slots.chunks_mut(chunk_size).enumerate() {
                    let start_m = t_idx * chunk_size;
                    let tp = &train_pad;
                    s.spawn(move || {
                        for (off, out_slot) in slot_chunk.iter_mut().enumerate() {
                            let m = start_m + off;
                            *out_slot = Some(fit_one_subspace(
                                tp,
                                train_n,
                                padded_dim,
                                m,
                                sub_dim,
                                actual_k,
                                n_iter,
                                base_seed.wrapping_add((m as u64 + 1).wrapping_mul(0x9E37_79B9)),
                            ));
                        }
                    });
                }
            });
            for item in slots {
                cb_results.push(item.unwrap());
            }
        }

        let mut codebooks = Vec::with_capacity(m_cnt * actual_k * sub_dim);
        let mut codebook_sq_norms = Vec::with_capacity(m_cnt * actual_k);
        for (cb, csq) in cb_results {
            codebooks.extend_from_slice(&cb);
            codebook_sq_norms.extend_from_slice(&csq);
        }

        self.codebooks = codebooks;
        self.codebook_sq_norms = codebook_sq_norms;
        self.fitted = true;
        Ok(())
    }

    #[inline]
    pub fn codebook_slice(&self, m: usize) -> &[f32] {
        let stride = self.n_centroids * self.sub_dim;
        &self.codebooks[m * stride..(m + 1) * stride]
    }

    #[inline]
    pub fn codebook_sq_slice(&self, m: usize) -> &[f32] {
        let stride = self.n_centroids;
        &self.codebook_sq_norms[m * stride..(m + 1) * stride]
    }

    /// Encode `(n, dim)` vectors to row-major `(n, M)` uint8 codes.
    pub fn encode(&self, vectors: &[f32], n: usize) -> Result<Vec<u8>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ProductQuantizer".into()));
        }
        let codes_t = self.encode_transposed(vectors, n)?;
        let m_cnt = self.n_subvectors;
        let mut out = vec![0u8; n * m_cnt];
        for m in 0..m_cnt {
            for i in 0..n {
                out[i * m_cnt + m] = codes_t[m * n + i];
            }
        }
        Ok(out)
    }

    /// Encode `(n, dim)` vectors directly to cache-friendly column-major `(M, n)` uint8 codes.
    pub fn encode_transposed(&self, vectors: &[f32], n: usize) -> Result<Vec<u8>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ProductQuantizer".into()));
        }
        let m_cnt = self.n_subvectors;
        let k_cnt = self.n_centroids;
        let sd = self.sub_dim;
        let pd = self.padded_dim;
        let v_pad = self.prepare_padded(vectors, n);

        let mut codes_t = vec![0u8; m_cnt * n];
        for m in 0..m_cnt {
            let cb = self.codebook_slice(m);
            let c_sq = self.codebook_sq_slice(m);
            let dst_m = &mut codes_t[m * n..(m + 1) * n];
            let s_off = m * sd;
            for i in 0..n {
                let sub = &v_pad[i * pd + s_off..i * pd + s_off + sd];
                let mut best_c = 0usize;
                let mut best_score = f32::INFINITY;
                for c in 0..k_cnt {
                    let crow = &cb[c * sd..(c + 1) * sd];
                    let score = c_sq[c] - 2.0 * dot_f32(sub, crow);
                    if score < best_score {
                        best_score = score;
                        best_c = c;
                    }
                }
                dst_m[i] = best_c as u8;
            }
        }
        Ok(codes_t)
    }

    /// Reconstruct approximate `(n, dim)` vectors from row-major `(n, M)` uint8 codes.
    pub fn decode(&self, codes_row: &[u8], n: usize) -> Result<Vec<f32>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ProductQuantizer".into()));
        }
        let m_cnt = self.n_subvectors;
        let sd = self.sub_dim;
        let d = self.dimension;
        let mut out = vec![0.0f32; n * d];
        for i in 0..n {
            for m in 0..m_cnt {
                let c = codes_row[i * m_cnt + m] as usize;
                let cb = self.codebook_slice(m);
                let src = &cb[c * sd..(c + 1) * sd];
                let start = m * sd;
                if start < d {
                    let copy_len = sd.min(d - start);
                    out[i * d + start..i * d + start + copy_len].copy_from_slice(&src[..copy_len]);
                }
            }
        }
        Ok(out)
    }

    /// Compute `(M, K_s)` ADC distance lookup table for a single query.
    pub fn compute_distance_table(&self, query: &[f32], metric: Metric) -> Result<Vec<f32>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ProductQuantizer".into()));
        }
        let d = self.dimension;
        let pd = self.padded_dim;
        let m_cnt = self.n_subvectors;
        let k_cnt = self.n_centroids;
        let sd = self.sub_dim;
        let mut q_pad = vec![0.0f32; pd];
        if metric == Metric::Cosine {
            normalize_into(query, &mut q_pad[..d]);
        } else {
            q_pad[..d].copy_from_slice(query);
        }

        let mut lut = vec![0.0f32; m_cnt * k_cnt];
        for m in 0..m_cnt {
            let qb = &q_pad[m * sd..(m + 1) * sd];
            let cb = self.codebook_slice(m);
            let c_sq = self.codebook_sq_slice(m);
            let q_sq = if metric == Metric::DotProduct {
                0.0
            } else {
                norm_sq_f32(qb)
            };
            let lut_m = &mut lut[m * k_cnt..(m + 1) * k_cnt];
            for c in 0..k_cnt {
                let dot = dot_f32(qb, &cb[c * sd..(c + 1) * sd]);
                lut_m[c] = match metric {
                    Metric::DotProduct => -dot,
                    Metric::Euclidean | Metric::Cosine => (q_sq + c_sq[c] - 2.0 * dot).max(0.0),
                };
            }
        }
        Ok(lut)
    }

    /// Compute distances for all `n` vectors stored as column-major `(M, n)` uint8 codes.
    pub fn compute_distances_adc(
        &self,
        query: &[f32],
        codes_t: &[u8],
        n: usize,
        metric: Metric,
        out: &mut [f32],
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let lut = self.compute_distance_table(query, metric)?;
        pq_adc_u8(&lut, codes_t, out, self.n_subvectors, self.n_centroids, n, 0.0);
        match metric {
            Metric::Cosine => {
                for v in &mut out[..n] {
                    *v = (*v * 0.5).clamp(0.0, 2.0);
                }
            }
            Metric::Euclidean => {
                for v in &mut out[..n] {
                    *v = v.max(0.0).sqrt();
                }
            }
            Metric::DotProduct => {}
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        if !self.fitted {
            return Err(HisamError::NotTrained("ProductQuantizer".into()));
        }
        let mut payload = Vec::with_capacity(self.codebooks.len() * 4);
        for &v in &self.codebooks {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let crc = crc32(&payload);
        let mut buf = Vec::with_capacity(28 + payload.len());
        buf.extend_from_slice(PQ_MAGIC);
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&(self.n_subvectors as u16).to_le_bytes());
        buf.extend_from_slice(&(self.n_centroids as u16).to_le_bytes());
        buf.extend_from_slice(&self.metric.to_u16().to_le_bytes());
        buf.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        buf.extend_from_slice(&(self.padded_dim as u32).to_le_bytes());
        buf.extend_from_slice(&crc.to_le_bytes());
        buf.extend_from_slice(&payload);
        Ok(buf)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 28 || &data[0..8] != PQ_MAGIC {
            return Err(HisamError::DataCorruption(
                "invalid ProductQuantizer header".into(),
            ));
        }
        let ver = u16::from_le_bytes(data[8..10].try_into().unwrap());
        let m_cnt = u16::from_le_bytes(data[10..12].try_into().unwrap()) as usize;
        let k_cnt = u16::from_le_bytes(data[12..14].try_into().unwrap()) as usize;
        let metric = Metric::from_u16(u16::from_le_bytes(data[14..16].try_into().unwrap()))?;
        let dim = u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
        let pad_dim = u32::from_le_bytes(data[20..24].try_into().unwrap()) as usize;
        let crc = u32::from_le_bytes(data[24..28].try_into().unwrap());
        if ver != 1 || m_cnt == 0 || k_cnt == 0 || pad_dim % m_cnt != 0 {
            return Err(HisamError::DataCorruption(
                "invalid ProductQuantizer parameters".into(),
            ));
        }
        let payload = &data[28..];
        if crc32(payload) != crc {
            return Err(HisamError::DataCorruption(
                "ProductQuantizer CRC32 mismatch".into(),
            ));
        }
        let sub_dim = pad_dim / m_cnt;
        let expected_len = m_cnt * k_cnt * sub_dim * 4;
        if payload.len() != expected_len {
            return Err(HisamError::DataCorruption(
                "ProductQuantizer payload length mismatch".into(),
            ));
        }
        let mut codebooks = Vec::with_capacity(m_cnt * k_cnt * sub_dim);
        for chunk in payload.chunks_exact(4) {
            codebooks.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        let mut codebook_sq_norms = Vec::with_capacity(m_cnt * k_cnt);
        for m in 0..m_cnt {
            for c in 0..k_cnt {
                let s = (m * k_cnt + c) * sub_dim;
                codebook_sq_norms.push(norm_sq_f32(&codebooks[s..s + sub_dim]));
            }
        }
        Ok(Self {
            requested_subvectors: Some(m_cnt),
            n_subvectors: m_cnt,
            n_centroids: k_cnt,
            metric,
            n_iter: 12,
            seed: 42,
            dimension: dim,
            padded_dim: pad_dim,
            sub_dim,
            codebooks,
            codebook_sq_norms,
            fitted: true,
        })
    }

    pub fn memory_bytes(&self, n_vectors: usize) -> usize {
        n_vectors * self.n_subvectors + self.codebooks.len() * 4 + self.codebook_sq_norms.len() * 4
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_one_subspace(
    train_pad: &[f32],
    n: usize,
    padded_dim: usize,
    m: usize,
    sub_dim: usize,
    k: usize,
    n_iter: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::seed_from_u64(seed);
    let s_off = m * sub_dim;

    // Extract contiguous subspace matrix (n, sub_dim)
    let mut sub = vec![0.0f32; n * sub_dim];
    let mut sub_sq = vec![0.0f32; n];
    for i in 0..n {
        let src = &train_pad[i * padded_dim + s_off..i * padded_dim + s_off + sub_dim];
        let dst = &mut sub[i * sub_dim..(i + 1) * sub_dim];
        dst.copy_from_slice(src);
        sub_sq[i] = norm_sq_f32(dst);
    }

    // K-Means++ initialization
    let mut centroids = vec![0.0f32; k * sub_dim];
    let first = rng.gen_usize(n);
    centroids[0..sub_dim].copy_from_slice(&sub[first * sub_dim..(first + 1) * sub_dim]);
    let c0_sq = norm_sq_f32(&centroids[0..sub_dim]);
    let mut min_d = vec![0.0f32; n];
    for i in 0..n {
        let row = &sub[i * sub_dim..(i + 1) * sub_dim];
        min_d[i] = (sub_sq[i] + c0_sq - 2.0 * dot_f32(row, &centroids[0..sub_dim])).max(0.0);
    }

    for c in 1..k {
        let total: f64 = min_d.iter().map(|&v| v as f64).sum();
        let pick = if total <= 1e-12 {
            rng.gen_usize(n)
        } else {
            let target = rng.gen_f64() * total;
            let mut acc = 0.0f64;
            let mut chosen = n - 1;
            for (i, &d) in min_d.iter().enumerate() {
                acc += d as f64;
                if acc >= target {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        centroids[c * sub_dim..(c + 1) * sub_dim]
            .copy_from_slice(&sub[pick * sub_dim..(pick + 1) * sub_dim]);
        let cc_sq = norm_sq_f32(&centroids[c * sub_dim..(c + 1) * sub_dim]);
        let crow = &centroids[c * sub_dim..(c + 1) * sub_dim];
        for i in 0..n {
            let row = &sub[i * sub_dim..(i + 1) * sub_dim];
            let dn = (sub_sq[i] + cc_sq - 2.0 * dot_f32(row, crow)).max(0.0);
            if dn < min_d[i] {
                min_d[i] = dn;
            }
        }
    }

    // Lloyd iterations
    let mut c_sq = vec![0.0f32; k];
    let mut sums = vec![0.0f32; k * sub_dim];
    let mut counts = vec![0u32; k];
    for _ in 0..n_iter {
        for c in 0..k {
            c_sq[c] = norm_sq_f32(&centroids[c * sub_dim..(c + 1) * sub_dim]);
        }
        sums.fill(0.0);
        counts.fill(0);
        for i in 0..n {
            let row = &sub[i * sub_dim..(i + 1) * sub_dim];
            let mut best_c = 0usize;
            let mut best_score = f32::INFINITY;
            for c in 0..k {
                let score = c_sq[c] - 2.0 * dot_f32(row, &centroids[c * sub_dim..(c + 1) * sub_dim]);
                if score < best_score {
                    best_score = score;
                    best_c = c;
                }
            }
            counts[best_c] += 1;
            let sum_row = &mut sums[best_c * sub_dim..(best_c + 1) * sub_dim];
            for j in 0..sub_dim {
                sum_row[j] += row[j];
            }
        }

        let mut shift_sq = 0.0f32;
        for c in 0..k {
            let dst = &mut centroids[c * sub_dim..(c + 1) * sub_dim];
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                let srow = &sums[c * sub_dim..(c + 1) * sub_dim];
                for j in 0..sub_dim {
                    let nv = srow[j] * inv;
                    let diff = nv - dst[j];
                    shift_sq += diff * diff;
                    dst[j] = nv;
                }
            } else {
                let pick = rng.gen_usize(n);
                dst.copy_from_slice(&sub[pick * sub_dim..(pick + 1) * sub_dim]);
            }
        }
        if shift_sq.sqrt() < 1e-5 {
            break;
        }
    }

    for c in 0..k {
        c_sq[c] = norm_sq_f32(&centroids[c * sub_dim..(c + 1) * sub_dim]);
    }
    (centroids, c_sq)
}
