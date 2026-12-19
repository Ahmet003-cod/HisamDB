use std::fs;
use std::path::Path;

use crate::error::{HisamError, Result};
use crate::index::ivf::{assign_coarse_parallel, train_kmeans_coarse};
use crate::quantization::ProductQuantizer;
use crate::simd::{dot_f32, norm_sq_f32, normalize_into, normalize_vec, pq_adc_u16, pq_adc_u8};
use crate::types::Metric;
use crate::util::{atomic_write, crc32, top_k_min_pairs, Rng};

const IVFPQ_MAGIC: &[u8; 8] = b"HDBIPQ01";

/// Inverted File + Residual Product Quantization (`IVF-PQ`) with precomputed
/// cluster-residual lookup tables and single-LUT L1-tiled `u16` ADC.
#[derive(Debug, Clone)]
pub struct IVFPQIndex {
    pub n_clusters: usize,
    pub nprobe: usize,
    pub n_subvectors: Option<usize>,
    pub n_centroids: usize,
    pub metric: Metric,
    pub seed: u64,
    dimension: usize,
    trained: bool,
    pub centroids: Vec<f32>,
    centroid_sq_norms: Vec<f32>,
    pub pq: Option<ProductQuantizer>,
    /// Pre-shifted `(M, n_c)` uint16 codes per cluster when `M * K_s <= 65536`.
    cluster_codes_u16: Vec<Vec<u16>>,
    /// Fallback `(M, n_c)` uint8 codes per cluster when `M * K_s > 65536`.
    cluster_codes_u8: Vec<Vec<u8>>,
    cluster_ids: Vec<Vec<u32>>,
    use_u16: bool,
    /// Precomputed table `P[c, m, k] = ||C[m, k]||^2 + 2 * (c[c, m] . C[m, k])` (<= 32 MB).
    precomp_flat_lut: Option<Vec<f32>>,
    total_items: usize,
}

impl IVFPQIndex {
    pub fn new(
        n_clusters: usize,
        nprobe: usize,
        n_subvectors: Option<usize>,
        n_centroids: usize,
        metric: Metric,
        seed: u64,
    ) -> Self {
        Self {
            n_clusters: n_clusters.max(1),
            nprobe: nprobe.max(1),
            n_subvectors,
            n_centroids,
            metric,
            seed,
            dimension: 0,
            trained: false,
            centroids: Vec::new(),
            centroid_sq_norms: Vec::new(),
            pq: None,
            cluster_codes_u16: Vec::new(),
            cluster_codes_u8: Vec::new(),
            cluster_ids: Vec::new(),
            use_u16: false,
            precomp_flat_lut: None,
            total_items: 0,
        }
    }

    pub fn is_trained(&self) -> bool {
        self.trained
    }

    pub fn total_items(&self) -> usize {
        self.total_items
    }

    fn build_precomputed_lut(&mut self) {
        let Some(ref pq) = self.pq else {
            self.precomp_flat_lut = None;
            return;
        };
        if self.metric == Metric::DotProduct {
            self.precomp_flat_lut = None;
            return;
        }
        let c_cnt = self.n_clusters;
        let m_cnt = pq.n_subvectors;
        let k_cnt = pq.n_centroids;
        let sd = pq.sub_dim;
        let pd = pq.padded_dim;
        let est_bytes = c_cnt * m_cnt * k_cnt * 4;
        if est_bytes > 32 * 1024 * 1024 {
            self.precomp_flat_lut = None;
            return;
        }

        let mut flat = vec![0.0f32; c_cnt * m_cnt * k_cnt];
        let d = self.dimension;
        let mut c_pad = vec![0.0f32; pd];
        for c in 0..c_cnt {
            c_pad.fill(0.0);
            c_pad[..d].copy_from_slice(&self.centroids[c * d..(c + 1) * d]);
            let dst_c = &mut flat[c * m_cnt * k_cnt..(c + 1) * m_cnt * k_cnt];
            for m in 0..m_cnt {
                let c_sub = &c_pad[m * sd..(m + 1) * sd];
                let cb = pq.codebook_slice(m);
                let c_sq = pq.codebook_sq_slice(m);
                let dst_m = &mut dst_c[m * k_cnt..(m + 1) * k_cnt];
                for j in 0..k_cnt {
                    let dot = dot_f32(c_sub, &cb[j * sd..(j + 1) * sd]);
                    dst_m[j] = c_sq[j] + 2.0 * dot;
                }
            }
        }
        self.precomp_flat_lut = Some(flat);
    }

    fn encode_cluster_u16(pq: &ProductQuantizer, codes_u8_t: &[u8], n_c: usize) -> Vec<u16> {
        let m_cnt = pq.n_subvectors;
        let k_cnt = pq.n_centroids;
        let mut out = vec![0u16; m_cnt * n_c];
        for m in 0..m_cnt {
            let off = (m * k_cnt) as u16;
            for i in 0..n_c {
                out[m * n_c + i] = codes_u8_t[m * n_c + i] as u16 + off;
            }
        }
        out
    }

    pub fn train(
        &mut self,
        vectors: &[f32],
        n: usize,
        dim: usize,
        n_iter: usize,
        pq_iter: usize,
    ) -> Result<()> {
        if n == 0 || dim == 0 || vectors.len() < n * dim {
            return Err(HisamError::InvalidVector(
                "IVFPQIndex::train requires non-empty matrix".into(),
            ));
        }
        let actual_c = self.n_clusters.min(n);
        self.n_clusters = actual_c;
        self.dimension = dim;

        let mut v_work = vec![0.0f32; n * dim];
        if self.metric == Metric::Cosine {
            for i in 0..n {
                normalize_into(
                    &vectors[i * dim..(i + 1) * dim],
                    &mut v_work[i * dim..(i + 1) * dim],
                );
            }
        } else {
            v_work.copy_from_slice(&vectors[..n * dim]);
        }

        let mut rng = Rng::seed_from_u64(self.seed);
        let max_train = (actual_c * 256).max(32_768);
        let (train_n, train_data) = if n > max_train {
            let idx = rng.sample_indices_without_replacement(n, max_train);
            let mut buf = vec![0.0f32; idx.len() * dim];
            for (ri, &si) in idx.iter().enumerate() {
                buf[ri * dim..(ri + 1) * dim].copy_from_slice(&v_work[si * dim..(si + 1) * dim]);
            }
            (idx.len(), buf)
        } else {
            (n, v_work.clone())
        };

        let (centroids, c_sq) =
            train_kmeans_coarse(&train_data, train_n, dim, actual_c, self.metric, n_iter, self.seed);

        // Compute residuals on training sample (always Euclidean PQ without re-normalizing!)
        let train_assign =
            assign_coarse_parallel(&train_data, train_n, dim, &centroids, &c_sq, actual_c, self.metric);
        let mut residuals = vec![0.0f32; train_n * dim];
        for i in 0..train_n {
            let cid = train_assign[i] as usize;
            let vrow = &train_data[i * dim..(i + 1) * dim];
            let crow = &centroids[cid * dim..(cid + 1) * dim];
            let rrow = &mut residuals[i * dim..(i + 1) * dim];
            for j in 0..dim {
                rrow[j] = vrow[j] - crow[j];
            }
        }

        let actual_k = self.n_centroids.min(train_n);
        let mut pq = ProductQuantizer::new(
            self.n_subvectors,
            actual_k,
            Metric::Euclidean,
            pq_iter,
            self.seed,
        )?;
        let pq_sample = train_n.min((actual_k * 64).max(16_384));
        pq.fit(&residuals, train_n, dim, Some(pq_sample))?;

        let use_u16 = (pq.n_subvectors * pq.n_centroids) <= 65_536;
        let full_assign =
            assign_coarse_parallel(&v_work, n, dim, &centroids, &c_sq, actual_c, self.metric);

        let mut cluster_ids: Vec<Vec<u32>> = (0..actual_c).map(|_| Vec::new()).collect();
        for (i, &cid) in full_assign.iter().enumerate() {
            cluster_ids[cid as usize].push(i as u32);
        }

        let mut cluster_codes_u16: Vec<Vec<u16>> = (0..actual_c).map(|_| Vec::new()).collect();
        let mut cluster_codes_u8: Vec<Vec<u8>> = (0..actual_c).map(|_| Vec::new()).collect();

        let num_threads = if n >= 4096 {
            std::thread::available_parallelism()
                .map(|p| p.get().min(8))
                .unwrap_or(1)
        } else {
            1
        };

        if num_threads <= 1 {
            for cid in 0..actual_c {
                let ids = &cluster_ids[cid];
                if ids.is_empty() {
                    continue;
                }
                let mut res_c = vec![0.0f32; ids.len() * dim];
                let crow = &centroids[cid * dim..(cid + 1) * dim];
                for (ri, &slot) in ids.iter().enumerate() {
                    let s = slot as usize;
                    let vrow = &v_work[s * dim..(s + 1) * dim];
                    let rrow = &mut res_c[ri * dim..(ri + 1) * dim];
                    for j in 0..dim {
                        rrow[j] = vrow[j] - crow[j];
                    }
                }
                let u8_t = pq.encode_transposed(&res_c, ids.len())?;
                if use_u16 {
                    cluster_codes_u16[cid] = Self::encode_cluster_u16(&pq, &u8_t, ids.len());
                } else {
                    cluster_codes_u8[cid] = u8_t;
                }
            }
        } else {
            let chunk = (actual_c + num_threads - 1) / num_threads;
            std::thread::scope(|s| {
                let u16_chunks = cluster_codes_u16.chunks_mut(chunk);
                let u8_chunks = cluster_codes_u8.chunks_mut(chunk);
                let id_chunks = cluster_ids.chunks(chunk);
                for (ti, ((u16c, u8c), idc)) in u16_chunks.zip(u8_chunks).zip(id_chunks).enumerate() {
                    let base_cid = ti * chunk;
                    let pq_ref = &pq;
                    let vw = &v_work;
                    let cents = &centroids;
                    s.spawn(move || {
                        for off in 0..idc.len() {
                            let cid = base_cid + off;
                            let ids = &idc[off];
                            if ids.is_empty() {
                                continue;
                            }
                            let mut res_c = vec![0.0f32; ids.len() * dim];
                            let crow = &cents[cid * dim..(cid + 1) * dim];
                            for (ri, &slot) in ids.iter().enumerate() {
                                let sv = slot as usize;
                                let vrow = &vw[sv * dim..(sv + 1) * dim];
                                let rrow = &mut res_c[ri * dim..(ri + 1) * dim];
                                for j in 0..dim {
                                    rrow[j] = vrow[j] - crow[j];
                                }
                            }
                            if let Ok(u8_t) = pq_ref.encode_transposed(&res_c, ids.len()) {
                                if use_u16 {
                                    u16c[off] = Self::encode_cluster_u16(pq_ref, &u8_t, ids.len());
                                } else {
                                    u8c[off] = u8_t;
                                }
                            }
                        }
                    });
                }
            });
        }

        self.centroids = centroids;
        self.centroid_sq_norms = c_sq;
        self.pq = Some(pq);
        self.cluster_ids = cluster_ids;
        self.cluster_codes_u16 = cluster_codes_u16;
        self.cluster_codes_u8 = cluster_codes_u8;
        self.use_u16 = use_u16;
        self.total_items = n;
        self.trained = true;
        self.build_precomputed_lut();
        Ok(())
    }

    pub fn add_vectors(&mut self, vectors: &[f32], n: usize, start_slot: u32) -> Result<()> {
        if !self.trained || self.pq.is_none() {
            return Err(HisamError::NotTrained("IVFPQIndex".into()));
        }
        let d = self.dimension;
        let mut v_work = vec![0.0f32; n * d];
        if self.metric == Metric::Cosine {
            for i in 0..n {
                normalize_into(&vectors[i * d..(i + 1) * d], &mut v_work[i * d..(i + 1) * d]);
            }
        } else {
            v_work.copy_from_slice(&vectors[..n * d]);
        }

        let assign = assign_coarse_parallel(
            &v_work,
            n,
            d,
            &self.centroids,
            &self.centroid_sq_norms,
            self.n_clusters,
            self.metric,
        );
        let pq = self.pq.as_ref().unwrap();
        let m_cnt = pq.n_subvectors;
        let k_cnt = pq.n_centroids;

        let mut grouped: Vec<Vec<usize>> = (0..self.n_clusters).map(|_| Vec::new()).collect();
        for (i, &cid) in assign.iter().enumerate() {
            grouped[cid as usize].push(i);
        }

        for (cid, rows) in grouped.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let add_n = rows.len();
            let mut res_c = vec![0.0f32; add_n * d];
            let crow = &self.centroids[cid * d..(cid + 1) * d];
            for (ri, &src_i) in rows.iter().enumerate() {
                self.cluster_ids[cid].push(start_slot + src_i as u32);
                let vrow = &v_work[src_i * d..(src_i + 1) * d];
                let rrow = &mut res_c[ri * d..(ri + 1) * d];
                for j in 0..d {
                    rrow[j] = vrow[j] - crow[j];
                }
            }
            let new_u8 = pq.encode_transposed(&res_c, add_n)?;
            let old_n = self.cluster_ids[cid].len() - add_n;
            let new_n = old_n + add_n;
            if self.use_u16 {
                let mut merged = vec![0u16; m_cnt * new_n];
                for m in 0..m_cnt {
                    if old_n > 0 {
                        merged[m * new_n..m * new_n + old_n]
                            .copy_from_slice(&self.cluster_codes_u16[cid][m * old_n..(m + 1) * old_n]);
                    }
                    let off = (m * k_cnt) as u16;
                    for i in 0..add_n {
                        merged[m * new_n + old_n + i] = new_u8[m * add_n + i] as u16 + off;
                    }
                }
                self.cluster_codes_u16[cid] = merged;
            } else {
                let mut merged = vec![0u8; m_cnt * new_n];
                for m in 0..m_cnt {
                    if old_n > 0 {
                        merged[m * new_n..m * new_n + old_n]
                            .copy_from_slice(&self.cluster_codes_u8[cid][m * old_n..(m + 1) * old_n]);
                    }
                    merged[m * new_n + old_n..(m + 1) * new_n]
                        .copy_from_slice(&new_u8[m * add_n..(m + 1) * add_n]);
                }
                self.cluster_codes_u8[cid] = merged;
            }
        }
        self.total_items += n;
        Ok(())
    }

    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        nprobe: Option<usize>,
        deleted_mask: Option<&[bool]>,
        allowed_mask: Option<&[bool]>,
    ) -> Result<Vec<(usize, f32)>> {
        if !self.trained || self.pq.is_none() {
            return Err(HisamError::NotTrained("IVFPQIndex".into()));
        }
        if k == 0 || self.total_items == 0 {
            return Ok(Vec::new());
        }
        let pq = self.pq.as_ref().unwrap();
        let d = self.dimension;
        let m_cnt = pq.n_subvectors;
        let k_cnt = pq.n_centroids;
        let sd = pq.sub_dim;
        let mk = m_cnt * k_cnt;

        let q_work = if self.metric == Metric::Cosine {
            normalize_vec(query)
        } else {
            query.to_vec()
        };
        let q_sq = norm_sq_f32(&q_work);

        // Compute coarse centroid dots once
        let probe = nprobe.unwrap_or(self.nprobe).min(self.n_clusters);
        let mut q_c_dots = vec![0.0f32; self.n_clusters];
        let mut cdists = Vec::with_capacity(self.n_clusters);
        for c in 0..self.n_clusters {
            let dot = dot_f32(&q_work, &self.centroids[c * d..(c + 1) * d]);
            q_c_dots[c] = dot;
            let dist = if self.metric == Metric::Cosine {
                1.0 - dot
            } else {
                self.centroid_sq_norms[c] - 2.0 * dot
            };
            cdists.push((c, dist));
        }
        if probe < self.n_clusters {
            top_k_min_pairs(&mut cdists, probe);
        }

        // Shared `-2 * (q_m . C[m, j])` table computed once per query
        let mut shared_term = vec![0.0f32; mk];
        if self.metric == Metric::DotProduct {
            shared_term = pq.compute_distance_table(&q_work, Metric::DotProduct)?;
        } else {
            let mut q_pad = vec![0.0f32; pq.padded_dim];
            q_pad[..d].copy_from_slice(&q_work);
            for m in 0..m_cnt {
                let qb = &q_pad[m * sd..(m + 1) * sd];
                let cb = pq.codebook_slice(m);
                let dst = &mut shared_term[m * k_cnt..(m + 1) * k_cnt];
                for j in 0..k_cnt {
                    dst[j] = -2.0 * dot_f32(qb, &cb[j * sd..(j + 1) * sd]);
                }
            }
        }

        let mut lut_buf = vec![0.0f32; mk];
        let mut dist_buf: Vec<f32> = Vec::new();
        let mut cands = Vec::with_capacity(cdists.len() * (self.total_items / self.n_clusters.max(1) + 1));

        for (cid, _) in cdists {
            let ids = &self.cluster_ids[cid];
            let n_c = ids.len();
            if n_c == 0 {
                continue;
            }
            if dist_buf.len() < n_c {
                dist_buf.resize(n_c, 0.0);
            }

            if self.metric == Metric::DotProduct {
                let bias = -q_c_dots[cid];
                if self.use_u16 {
                    pq_adc_u16(
                        &shared_term,
                        &self.cluster_codes_u16[cid],
                        &mut dist_buf[..n_c],
                        m_cnt,
                        n_c,
                        bias,
                    );
                } else {
                    pq_adc_u8(
                        &shared_term,
                        &self.cluster_codes_u8[cid],
                        &mut dist_buf[..n_c],
                        m_cnt,
                        k_cnt,
                        n_c,
                        bias,
                    );
                }
            } else if let Some(ref precomp) = self.precomp_flat_lut {
                let pc = &precomp[cid * mk..(cid + 1) * mk];
                for j in 0..mk {
                    lut_buf[j] = pc[j] + shared_term[j];
                }
                let bias = q_sq + self.centroid_sq_norms[cid] - 2.0 * q_c_dots[cid];
                if self.use_u16 {
                    pq_adc_u16(
                        &lut_buf,
                        &self.cluster_codes_u16[cid],
                        &mut dist_buf[..n_c],
                        m_cnt,
                        n_c,
                        bias,
                    );
                } else {
                    pq_adc_u8(
                        &lut_buf,
                        &self.cluster_codes_u8[cid],
                        &mut dist_buf[..n_c],
                        m_cnt,
                        k_cnt,
                        n_c,
                        bias,
                    );
                }
            } else {
                let mut q_res = vec![0.0f32; d];
                let crow = &self.centroids[cid * d..(cid + 1) * d];
                for j in 0..d {
                    q_res[j] = q_work[j] - crow[j];
                }
                let lut = pq.compute_distance_table(&q_res, Metric::Euclidean)?;
                if self.use_u16 {
                    pq_adc_u16(
                        &lut,
                        &self.cluster_codes_u16[cid],
                        &mut dist_buf[..n_c],
                        m_cnt,
                        n_c,
                        0.0,
                    );
                } else {
                    pq_adc_u8(
                        &lut,
                        &self.cluster_codes_u8[cid],
                        &mut dist_buf[..n_c],
                        m_cnt,
                        k_cnt,
                        n_c,
                        0.0,
                    );
                }
            }

            for i in 0..n_c {
                let slot = ids[i] as usize;
                if let Some(del) = deleted_mask {
                    if slot < del.len() && del[slot] {
                        continue;
                    }
                }
                if let Some(allow) = allowed_mask {
                    if slot >= allow.len() || !allow[slot] {
                        continue;
                    }
                }
                let raw = dist_buf[i];
                let dist = match self.metric {
                    Metric::Euclidean => raw.max(0.0).sqrt(),
                    Metric::Cosine => (raw * 0.5).clamp(0.0, 2.0),
                    Metric::DotProduct => raw,
                };
                cands.push((slot, dist));
            }
        }

        top_k_min_pairs(&mut cands, k);
        Ok(cands)
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = (self.centroids.len() + self.centroid_sq_norms.len()) * 4;
        if let Some(ref pq) = self.pq {
            total += (pq.codebooks.len() + pq.codebook_sq_norms.len()) * 4;
        }
        if let Some(ref p) = self.precomp_flat_lut {
            total += p.len() * 4;
        }
        for c in 0..self.cluster_ids.len() {
            total += self.cluster_ids[c].len() * 4;
        }
        for b in &self.cluster_codes_u16 {
            total += b.len() * 2;
        }
        for b in &self.cluster_codes_u8 {
            total += b.len();
        }
        total
    }

    pub fn save(&self, path: &Path, epoch: u64) -> Result<()> {
        if !self.trained || self.pq.is_none() {
            return Err(HisamError::NotTrained("IVFPQIndex".into()));
        }
        let pq = self.pq.as_ref().unwrap();
        let pq_bytes = pq.to_bytes()?;
        let mut body = Vec::new();
        body.extend_from_slice(&pq_bytes);
        for &v in &self.centroids {
            body.extend_from_slice(&v.to_le_bytes());
        }
        let k_cnt = pq.n_centroids;
        let m_cnt = pq.n_subvectors;
        for c in 0..self.n_clusters {
            let ids = &self.cluster_ids[c];
            let cnt = ids.len();
            body.extend_from_slice(&(cnt as u64).to_le_bytes());
            if cnt == 0 {
                continue;
            }
            for &id in ids {
                body.extend_from_slice(&id.to_le_bytes());
            }
            if self.use_u16 {
                let u16_c = &self.cluster_codes_u16[c];
                for m in 0..m_cnt {
                    let off = (m * k_cnt) as u16;
                    for i in 0..cnt {
                        body.push((u16_c[m * cnt + i] - off) as u8);
                    }
                }
            } else {
                body.extend_from_slice(&self.cluster_codes_u8[c]);
            }
        }

        let body_crc = crc32(&body);
        let mut hdr_prefix = Vec::with_capacity(52);
        hdr_prefix.extend_from_slice(IVFPQ_MAGIC);
        hdr_prefix.extend_from_slice(&1u16.to_le_bytes());
        hdr_prefix.extend_from_slice(&self.metric.to_u16().to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.n_clusters as u16).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.nprobe as u16).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(m_cnt as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(k_cnt as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.total_items as u64).to_le_bytes());
        hdr_prefix.extend_from_slice(&epoch.to_le_bytes());
        hdr_prefix.extend_from_slice(&(pq_bytes.len() as u64).to_le_bytes());
        let hdr_crc = crc32(&hdr_prefix);

        let mut out = Vec::with_capacity(60 + body.len());
        out.extend_from_slice(&hdr_prefix);
        out.extend_from_slice(&hdr_crc.to_le_bytes());
        out.extend_from_slice(&body_crc.to_le_bytes());
        out.extend_from_slice(&body);
        atomic_write(path, &out)
    }

    pub fn load(path: &Path) -> Result<(Self, u64)> {
        let raw = fs::read(path)?;
        if raw.len() < 60 || &raw[0..8] != IVFPQ_MAGIC {
            return Err(HisamError::DataCorruption(
                "invalid IVFPQIndex header".into(),
            ));
        }
        let hdr_crc = u32::from_le_bytes(raw[52..56].try_into().unwrap());
        let body_crc = u32::from_le_bytes(raw[56..60].try_into().unwrap());
        if crc32(&raw[0..52]) != hdr_crc {
            return Err(HisamError::DataCorruption(
                "IVFPQIndex header CRC32 mismatch".into(),
            ));
        }
        let body = &raw[60..];
        if crc32(body) != body_crc {
            return Err(HisamError::DataCorruption(
                "IVFPQIndex body CRC32 mismatch".into(),
            ));
        }
        let metric = Metric::from_u16(u16::from_le_bytes(raw[10..12].try_into().unwrap()))?;
        let n_clusters = u16::from_le_bytes(raw[12..14].try_into().unwrap()) as usize;
        let nprobe = u16::from_le_bytes(raw[14..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let m_cnt = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        let k_cnt = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let total_items = u64::from_le_bytes(raw[28..36].try_into().unwrap()) as usize;
        let epoch = u64::from_le_bytes(raw[36..44].try_into().unwrap());
        let pq_len = u64::from_le_bytes(raw[44..52].try_into().unwrap()) as usize;

        if pq_len > body.len() {
            return Err(HisamError::DataCorruption("IVFPQIndex PQ block truncated".into()));
        }
        let pq = ProductQuantizer::from_bytes(&body[0..pq_len])?;
        let mut pos = pq_len;
        let cent_bytes = n_clusters * dim * 4;
        if pos + cent_bytes > body.len() {
            return Err(HisamError::DataCorruption("IVFPQIndex centroids truncated".into()));
        }
        let centroids: Vec<f32> = body[pos..pos + cent_bytes]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        pos += cent_bytes;
        let use_u16 = (m_cnt * k_cnt) <= 65_536;

        let mut cluster_ids = Vec::with_capacity(n_clusters);
        let mut cluster_codes_u16 = Vec::with_capacity(n_clusters);
        let mut cluster_codes_u8 = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            if pos + 8 > body.len() {
                return Err(HisamError::DataCorruption("IVFPQIndex cluster count truncated".into()));
            }
            let cnt = u64::from_le_bytes(body[pos..pos + 8].try_into().unwrap()) as usize;
            pos += 8;
            if cnt == 0 {
                cluster_ids.push(Vec::new());
                cluster_codes_u16.push(Vec::new());
                cluster_codes_u8.push(Vec::new());
                continue;
            }
            let id_bytes = cnt * 4;
            let code_bytes = m_cnt * cnt;
            if pos + id_bytes + code_bytes > body.len() {
                return Err(HisamError::DataCorruption("IVFPQIndex cluster data truncated".into()));
            }
            let ids: Vec<u32> = body[pos..pos + id_bytes]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            pos += id_bytes;
            let codes_raw = &body[pos..pos + code_bytes];
            pos += code_bytes;
            if use_u16 {
                cluster_codes_u16.push(Self::encode_cluster_u16(&pq, codes_raw, cnt));
                cluster_codes_u8.push(Vec::new());
            } else {
                cluster_codes_u8.push(codes_raw.to_vec());
                cluster_codes_u16.push(Vec::new());
            }
            cluster_ids.push(ids);
        }

        let centroid_sq_norms: Vec<f32> = (0..n_clusters)
            .map(|c| norm_sq_f32(&centroids[c * dim..(c + 1) * dim]))
            .collect();

        let mut idx = Self {
            n_clusters,
            nprobe,
            n_subvectors: Some(m_cnt),
            n_centroids: k_cnt,
            metric,
            seed: 42,
            dimension: dim,
            trained: true,
            centroids,
            centroid_sq_norms,
            pq: Some(pq),
            cluster_codes_u16,
            cluster_codes_u8,
            cluster_ids,
            use_u16,
            precomp_flat_lut: None,
            total_items,
        };
        idx.build_precomputed_lut();
        Ok((idx, epoch))
    }
}
