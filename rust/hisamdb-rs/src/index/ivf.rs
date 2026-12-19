use std::fs;
use std::path::Path;

use crate::error::{HisamError, Result};
use crate::simd::{dot_f32, dot_f32_4rows, norm_sq_f32, normalize_into, normalize_vec};
use crate::types::Metric;
use crate::util::{atomic_write, crc32, top_k_min_pairs, Rng};

const IVF_MAGIC: &[u8; 8] = b"HDBIVF01";

/// Shared K-Means++ coarse quantizer training helper used by IVF, IVF-PQ, and DiskIndex.
pub(crate) fn train_kmeans_coarse(
    data: &[f32],
    n: usize,
    dim: usize,
    k: usize,
    metric: Metric,
    n_iter: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::seed_from_u64(seed);
    let init_cap = n.min((k * 32).max(4096));
    let (init_n, init_sample) = if n > init_cap {
        let idx = rng.sample_indices_without_replacement(n, init_cap);
        let mut buf = vec![0.0f32; idx.len() * dim];
        for (ri, &si) in idx.iter().enumerate() {
            buf[ri * dim..(ri + 1) * dim].copy_from_slice(&data[si * dim..(si + 1) * dim]);
        }
        (idx.len(), buf)
    } else {
        (n, data.to_vec())
    };

    let mut centroids = vec![0.0f32; k * dim];
    let first = rng.gen_usize(init_n);
    centroids[0..dim].copy_from_slice(&init_sample[first * dim..(first + 1) * dim]);

    let mut min_d = vec![0.0f32; init_n];
    let init_sq: Vec<f32> = if metric == Metric::Cosine {
        Vec::new()
    } else {
        (0..init_n)
            .map(|i| norm_sq_f32(&init_sample[i * dim..(i + 1) * dim]))
            .collect()
    };

    let c0_sq = if metric == Metric::Cosine {
        0.0
    } else {
        norm_sq_f32(&centroids[0..dim])
    };
    for i in 0..init_n {
        let row = &init_sample[i * dim..(i + 1) * dim];
        let dot = dot_f32(row, &centroids[0..dim]);
        min_d[i] = if metric == Metric::Cosine {
            (1.0 - dot).max(0.0)
        } else {
            (init_sq[i] + c0_sq - 2.0 * dot).max(0.0)
        };
    }

    for c in 1..k {
        let total: f64 = min_d.iter().map(|&v| v as f64).sum();
        let pick = if total <= 1e-12 {
            rng.gen_usize(init_n)
        } else {
            let target = rng.gen_f64() * total;
            let mut acc = 0.0f64;
            let mut chosen = init_n - 1;
            for (i, &d) in min_d.iter().enumerate() {
                acc += d as f64;
                if acc >= target {
                    chosen = i;
                    break;
                }
            }
            chosen
        };
        centroids[c * dim..(c + 1) * dim]
            .copy_from_slice(&init_sample[pick * dim..(pick + 1) * dim]);
        let crow = &centroids[c * dim..(c + 1) * dim];
        let cc_sq = if metric == Metric::Cosine {
            0.0
        } else {
            norm_sq_f32(crow)
        };
        for i in 0..init_n {
            let row = &init_sample[i * dim..(i + 1) * dim];
            let dot = dot_f32(row, crow);
            let dn = if metric == Metric::Cosine {
                (1.0 - dot).max(0.0)
            } else {
                (init_sq[i] + cc_sq - 2.0 * dot).max(0.0)
            };
            if dn < min_d[i] {
                min_d[i] = dn;
            }
        }
    }

    let mut c_sq = vec![0.0f32; k];
    for _ in 0..n_iter.max(1) {
        for c in 0..k {
            c_sq[c] = norm_sq_f32(&centroids[c * dim..(c + 1) * dim]);
        }
        let assign = assign_coarse_parallel(data, n, dim, &centroids, &c_sq, k, metric);
        let mut sums = vec![0.0f32; k * dim];
        let mut counts = vec![0u32; k];
        for i in 0..n {
            let cid = assign[i] as usize;
            counts[cid] += 1;
            let row = &data[i * dim..(i + 1) * dim];
            let dst = &mut sums[cid * dim..(cid + 1) * dim];
            for j in 0..dim {
                dst[j] += row[j];
            }
        }

        let mut shift_sq = 0.0f32;
        for c in 0..k {
            let dst = &mut centroids[c * dim..(c + 1) * dim];
            if counts[c] > 0 {
                let inv = 1.0 / counts[c] as f32;
                let srow = &sums[c * dim..(c + 1) * dim];
                let mut tmp = vec![0.0f32; dim];
                for j in 0..dim {
                    tmp[j] = srow[j] * inv;
                }
                if metric == Metric::Cosine {
                    let mut normed = vec![0.0f32; dim];
                    normalize_into(&tmp, &mut normed);
                    tmp = normed;
                }
                for j in 0..dim {
                    let diff = tmp[j] - dst[j];
                    shift_sq += diff * diff;
                    dst[j] = tmp[j];
                }
            } else {
                let pick = rng.gen_usize(n);
                dst.copy_from_slice(&data[pick * dim..(pick + 1) * dim]);
            }
        }
        if shift_sq.sqrt() < 1e-5 {
            break;
        }
    }

    for c in 0..k {
        c_sq[c] = norm_sq_f32(&centroids[c * dim..(c + 1) * dim]);
    }
    (centroids, c_sq)
}

/// Assign each vector in `data` `(n, dim)` to its nearest centroid (parallelized when `n >= 4096`).
pub(crate) fn assign_coarse_parallel(
    data: &[f32],
    n: usize,
    dim: usize,
    centroids: &[f32],
    centroid_sq: &[f32],
    k: usize,
    metric: Metric,
) -> Vec<u32> {
    let mut out = vec![0u32; n];
    let num_threads = if n >= 4096 {
        std::thread::available_parallelism()
            .map(|p| p.get().min(8))
            .unwrap_or(1)
    } else {
        1
    };

    let assign_row = |row: &[f32]| -> u32 {
        let mut best_c = 0u32;
        if metric == Metric::Cosine {
            let qn = normalize_vec(row);
            let mut best_sim = f32::NEG_INFINITY;
            for c in 0..k {
                let sim = dot_f32(&qn, &centroids[c * dim..(c + 1) * dim]);
                if sim > best_sim {
                    best_sim = sim;
                    best_c = c as u32;
                }
            }
        } else {
            let mut best_score = f32::INFINITY;
            for c in 0..k {
                let score = centroid_sq[c] - 2.0 * dot_f32(row, &centroids[c * dim..(c + 1) * dim]);
                if score < best_score {
                    best_score = score;
                    best_c = c as u32;
                }
            }
        }
        best_c
    };

    if num_threads <= 1 {
        for i in 0..n {
            out[i] = assign_row(&data[i * dim..(i + 1) * dim]);
        }
    } else {
        let chunk = (n + num_threads - 1) / num_threads;
        std::thread::scope(|s| {
            for (ti, out_chunk) in out.chunks_mut(chunk).enumerate() {
                let start = ti * chunk;
                s.spawn(move || {
                    for (off, slot) in out_chunk.iter_mut().enumerate() {
                        let i = start + off;
                        *slot = assign_row(&data[i * dim..(i + 1) * dim]);
                    }
                });
            }
        });
    }
    out
}

/// Inverted File Index (IVF) with K-Means++ training and contiguous AVX2 cluster blocks.
#[derive(Debug, Clone)]
pub struct IVFIndex {
    pub n_clusters: usize,
    pub nprobe: usize,
    pub metric: Metric,
    pub seed: u64,
    dimension: usize,
    trained: bool,
    pub centroids: Vec<f32>,
    centroid_sq_norms: Vec<f32>,
    packed_vectors: Vec<f32>,
    packed_ids: Vec<u32>,
    packed_sq_norms: Vec<f32>,
    packed_inv_norms: Vec<f32>,
    cluster_starts: Vec<usize>,
    cluster_ends: Vec<usize>,
    total_items: usize,
    extra_ids: Vec<Vec<u32>>,
    extra_vecs: Vec<Vec<f32>>,
    extra_sq: Vec<Vec<f32>>,
    extra_inv: Vec<Vec<f32>>,
}

impl IVFIndex {
    pub fn new(n_clusters: usize, nprobe: usize, metric: Metric, seed: u64) -> Self {
        Self {
            n_clusters: n_clusters.max(1),
            nprobe: nprobe.max(1),
            metric,
            seed,
            dimension: 0,
            trained: false,
            centroids: Vec::new(),
            centroid_sq_norms: Vec::new(),
            packed_vectors: Vec::new(),
            packed_ids: Vec::new(),
            packed_sq_norms: Vec::new(),
            packed_inv_norms: Vec::new(),
            cluster_starts: Vec::new(),
            cluster_ends: Vec::new(),
            total_items: 0,
            extra_ids: Vec::new(),
            extra_vecs: Vec::new(),
            extra_sq: Vec::new(),
            extra_inv: Vec::new(),
        }
    }

    pub fn is_trained(&self) -> bool {
        self.trained
    }

    pub fn total_items(&self) -> usize {
        self.total_items
    }

    pub fn train(&mut self, vectors: &[f32], n: usize, dim: usize, n_iter: usize) -> Result<()> {
        if n == 0 || dim == 0 || vectors.len() < n * dim {
            return Err(HisamError::InvalidVector(
                "IVFIndex::train requires non-empty vectors".into(),
            ));
        }
        let actual_c = self.n_clusters.min(n);
        self.n_clusters = actual_c;
        self.dimension = dim;

        let mut rng = Rng::seed_from_u64(self.seed);
        let max_train = n.min((actual_c * 256).max(32_768));
        let (train_n, train_data) = if n > max_train {
            let idx = rng.sample_indices_without_replacement(n, max_train);
            let mut buf = vec![0.0f32; idx.len() * dim];
            for (ri, &si) in idx.iter().enumerate() {
                let src = &vectors[si * dim..(si + 1) * dim];
                let dst = &mut buf[ri * dim..(ri + 1) * dim];
                if self.metric == Metric::Cosine {
                    normalize_into(src, dst);
                } else {
                    dst.copy_from_slice(src);
                }
            }
            (idx.len(), buf)
        } else if self.metric == Metric::Cosine {
            let mut buf = vec![0.0f32; n * dim];
            for i in 0..n {
                normalize_into(
                    &vectors[i * dim..(i + 1) * dim],
                    &mut buf[i * dim..(i + 1) * dim],
                );
            }
            (n, buf)
        } else {
            (n, vectors[..n * dim].to_vec())
        };

        let (centroids, c_sq) =
            train_kmeans_coarse(&train_data, train_n, dim, actual_c, self.metric, n_iter, self.seed);

        let assign =
            assign_coarse_parallel(vectors, n, dim, &centroids, &c_sq, actual_c, self.metric);

        let mut counts = vec![0usize; actual_c];
        for &cid in &assign {
            counts[cid as usize] += 1;
        }
        let mut starts = vec![0usize; actual_c];
        let mut ends = vec![0usize; actual_c];
        let mut acc = 0usize;
        for c in 0..actual_c {
            starts[c] = acc;
            acc += counts[c];
            ends[c] = acc;
        }

        let mut cursor = starts.clone();
        let mut packed_vectors = vec![0.0f32; n * dim];
        let mut packed_ids = vec![0u32; n];
        let mut packed_sq_norms = vec![0.0f32; n];
        let mut packed_inv_norms = vec![0.0f32; n];

        for i in 0..n {
            let cid = assign[i] as usize;
            let pos = cursor[cid];
            cursor[cid] += 1;
            let src = &vectors[i * dim..(i + 1) * dim];
            packed_vectors[pos * dim..(pos + 1) * dim].copy_from_slice(src);
            packed_ids[pos] = i as u32;
            let sq = norm_sq_f32(src);
            packed_sq_norms[pos] = sq;
            let nrm = sq.sqrt();
            if nrm > 0.0 {
                packed_inv_norms[pos] = 1.0 / nrm;
            }
        }

        self.centroids = centroids;
        self.centroid_sq_norms = c_sq;
        self.packed_vectors = packed_vectors;
        self.packed_ids = packed_ids;
        self.packed_sq_norms = packed_sq_norms;
        self.packed_inv_norms = packed_inv_norms;
        self.cluster_starts = starts;
        self.cluster_ends = ends;
        self.total_items = n;
        self.extra_ids = (0..actual_c).map(|_| Vec::new()).collect();
        self.extra_vecs = (0..actual_c).map(|_| Vec::new()).collect();
        self.extra_sq = (0..actual_c).map(|_| Vec::new()).collect();
        self.extra_inv = (0..actual_c).map(|_| Vec::new()).collect();
        self.trained = true;
        Ok(())
    }

    pub fn add_vectors(&mut self, vectors: &[f32], n: usize, start_slot: u32) -> Result<()> {
        if !self.trained {
            return Err(HisamError::NotTrained("IVFIndex".into()));
        }
        let d = self.dimension;
        let assign = assign_coarse_parallel(
            vectors,
            n,
            d,
            &self.centroids,
            &self.centroid_sq_norms,
            self.n_clusters,
            self.metric,
        );
        for i in 0..n {
            let cid = assign[i] as usize;
            let row = &vectors[i * d..(i + 1) * d];
            let sq = norm_sq_f32(row);
            let nrm = sq.sqrt();
            let inv = if nrm > 0.0 { 1.0 / nrm } else { 0.0 };
            self.extra_ids[cid].push(start_slot + i as u32);
            self.extra_vecs[cid].extend_from_slice(row);
            self.extra_sq[cid].push(sq);
            self.extra_inv[cid].push(inv);
        }
        self.total_items += n;
        Ok(())
    }

    pub(crate) fn nearest_clusters(&self, q_work: &[f32], nprobe: usize) -> Vec<usize> {
        let probe = nprobe.min(self.n_clusters);
        if probe >= self.n_clusters {
            return (0..self.n_clusters).collect();
        }
        let d = self.dimension;
        let mut cdists: Vec<(usize, f32)> = (0..self.n_clusters)
            .map(|c| {
                let dot = dot_f32(q_work, &self.centroids[c * d..(c + 1) * d]);
                let dist = if self.metric == Metric::Cosine {
                    1.0 - dot
                } else {
                    self.centroid_sq_norms[c] - 2.0 * dot
                };
                (c, dist)
            })
            .collect();
        top_k_min_pairs(&mut cdists, probe);
        cdists.into_iter().map(|(c, _)| c).collect()
    }

    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        nprobe: Option<usize>,
        deleted_mask: Option<&[bool]>,
        allowed_mask: Option<&[bool]>,
    ) -> Result<Vec<(usize, f32)>> {
        if !self.trained {
            return Err(HisamError::NotTrained("IVFIndex".into()));
        }
        if k == 0 || self.total_items == 0 {
            return Ok(Vec::new());
        }
        let d = self.dimension;
        let q_unit = if self.metric == Metric::Cosine {
            normalize_vec(query)
        } else {
            Vec::new()
        };
        let q_work = if self.metric == Metric::Cosine {
            q_unit.as_slice()
        } else {
            query
        };
        let q_sq = if self.metric == Metric::Euclidean {
            norm_sq_f32(query)
        } else {
            0.0
        };

        let clusters = self.nearest_clusters(q_work, nprobe.unwrap_or(self.nprobe));
        let mut cands = Vec::with_capacity(clusters.len() * (self.total_items / self.n_clusters.max(1) + 1));
        let unfiltered = deleted_mask.is_none() && allowed_mask.is_none();

        for cid in clusters {
            let s = self.cluster_starts[cid];
            let e = self.cluster_ends[cid];
            if e > s {
                let len = e - s;
                let block = &self.packed_vectors[s * d..e * d];
                if unfiltered {
                    let mut i = 0usize;
                    while i + 4 <= len {
                        let dots = dot_f32_4rows(q_work, block, d, i);
                        for lane in 0..4 {
                            let p = s + i + lane;
                            let slot = self.packed_ids[p] as usize;
                            let dist = match self.metric {
                                Metric::Cosine => {
                                    1.0 - (dots[lane] * self.packed_inv_norms[p]).clamp(-1.0, 1.0)
                                }
                                Metric::DotProduct => -dots[lane],
                                Metric::Euclidean => {
                                    (q_sq + self.packed_sq_norms[p] - 2.0 * dots[lane])
                                        .max(0.0)
                                        .sqrt()
                                }
                            };
                            cands.push((slot, dist));
                        }
                        i += 4;
                    }
                    while i < len {
                        let p = s + i;
                        let slot = self.packed_ids[p] as usize;
                        let dot = dot_f32(q_work, &block[i * d..(i + 1) * d]);
                        let dist = match self.metric {
                            Metric::Cosine => {
                                1.0 - (dot * self.packed_inv_norms[p]).clamp(-1.0, 1.0)
                            }
                            Metric::DotProduct => -dot,
                            Metric::Euclidean => {
                                (q_sq + self.packed_sq_norms[p] - 2.0 * dot).max(0.0).sqrt()
                            }
                        };
                        cands.push((slot, dist));
                        i += 1;
                    }
                } else {
                    for i in 0..len {
                        let p = s + i;
                        let slot = self.packed_ids[p] as usize;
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
                        let dot = dot_f32(q_work, &block[i * d..(i + 1) * d]);
                        let dist = match self.metric {
                            Metric::Cosine => {
                                1.0 - (dot * self.packed_inv_norms[p]).clamp(-1.0, 1.0)
                            }
                            Metric::DotProduct => -dot,
                            Metric::Euclidean => {
                                (q_sq + self.packed_sq_norms[p] - 2.0 * dot).max(0.0).sqrt()
                            }
                        };
                        cands.push((slot, dist));
                    }
                }
            }

            // Extra incrementally added vectors
            let ex_ids = &self.extra_ids[cid];
            if !ex_ids.is_empty() {
                let ex_v = &self.extra_vecs[cid];
                for (i, &sid) in ex_ids.iter().enumerate() {
                    let slot = sid as usize;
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
                    let dot = dot_f32(q_work, &ex_v[i * d..(i + 1) * d]);
                    let dist = match self.metric {
                        Metric::Cosine => {
                            1.0 - (dot * self.extra_inv[cid][i]).clamp(-1.0, 1.0)
                        }
                        Metric::DotProduct => -dot,
                        Metric::Euclidean => {
                            (q_sq + self.extra_sq[cid][i] - 2.0 * dot).max(0.0).sqrt()
                        }
                    };
                    cands.push((slot, dist));
                }
            }
        }

        top_k_min_pairs(&mut cands, k);
        Ok(cands)
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = (self.centroids.len()
            + self.centroid_sq_norms.len()
            + self.packed_vectors.len()
            + self.packed_sq_norms.len()
            + self.packed_inv_norms.len())
            * 4
            + self.packed_ids.len() * 4
            + (self.cluster_starts.len() + self.cluster_ends.len()) * 8;
        for c in 0..self.extra_ids.len() {
            total += (self.extra_ids[c].len()
                + self.extra_vecs[c].len()
                + self.extra_sq[c].len()
                + self.extra_inv[c].len())
                * 4;
        }
        total
    }

    pub fn save(&self, path: &Path, epoch: u64) -> Result<()> {
        if !self.trained {
            return Err(HisamError::NotTrained("IVFIndex".into()));
        }
        let mut body = Vec::new();
        for &v in &self.centroids {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &s in &self.cluster_starts {
            body.extend_from_slice(&(s as u64).to_le_bytes());
        }
        for &e in &self.cluster_ends {
            body.extend_from_slice(&(e as u64).to_le_bytes());
        }
        for &id in &self.packed_ids {
            body.extend_from_slice(&id.to_le_bytes());
        }
        for &v in &self.packed_vectors {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.packed_sq_norms {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.packed_inv_norms {
            body.extend_from_slice(&v.to_le_bytes());
        }
        // Save any incremental extra vectors
        for c in 0..self.n_clusters {
            let ex_len = self.extra_ids[c].len() as u64;
            body.extend_from_slice(&ex_len.to_le_bytes());
            for &id in &self.extra_ids[c] {
                body.extend_from_slice(&id.to_le_bytes());
            }
            for &v in &self.extra_vecs[c] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &self.extra_sq[c] {
                body.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &self.extra_inv[c] {
                body.extend_from_slice(&v.to_le_bytes());
            }
        }

        let body_crc = crc32(&body);
        let mut hdr_prefix = Vec::with_capacity(36);
        hdr_prefix.extend_from_slice(IVF_MAGIC);
        hdr_prefix.extend_from_slice(&1u16.to_le_bytes());
        hdr_prefix.extend_from_slice(&self.metric.to_u16().to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.n_clusters as u16).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.nprobe as u16).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.total_items as u64).to_le_bytes());
        hdr_prefix.extend_from_slice(&epoch.to_le_bytes());
        let hdr_crc = crc32(&hdr_prefix);

        let mut out = Vec::with_capacity(44 + body.len());
        out.extend_from_slice(&hdr_prefix);
        out.extend_from_slice(&hdr_crc.to_le_bytes());
        out.extend_from_slice(&body_crc.to_le_bytes());
        out.extend_from_slice(&body);
        atomic_write(path, &out)
    }

    pub fn load(path: &Path) -> Result<(Self, u64)> {
        let raw = fs::read(path)?;
        if raw.len() < 44 || &raw[0..8] != IVF_MAGIC {
            return Err(HisamError::DataCorruption("invalid IVFIndex header".into()));
        }
        let hdr_crc = u32::from_le_bytes(raw[36..40].try_into().unwrap());
        let body_crc = u32::from_le_bytes(raw[40..44].try_into().unwrap());
        if crc32(&raw[0..36]) != hdr_crc {
            return Err(HisamError::DataCorruption(
                "IVFIndex header CRC32 mismatch".into(),
            ));
        }
        let body = &raw[44..];
        if crc32(body) != body_crc {
            return Err(HisamError::DataCorruption(
                "IVFIndex body CRC32 mismatch".into(),
            ));
        }
        let ver = u16::from_le_bytes(raw[8..10].try_into().unwrap());
        let metric = Metric::from_u16(u16::from_le_bytes(raw[10..12].try_into().unwrap()))?;
        let n_clusters = u16::from_le_bytes(raw[12..14].try_into().unwrap()) as usize;
        let nprobe = u16::from_le_bytes(raw[14..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let total_items = u64::from_le_bytes(raw[20..28].try_into().unwrap()) as usize;
        let epoch = u64::from_le_bytes(raw[28..36].try_into().unwrap());
        if ver != 1 {
            return Err(HisamError::DataCorruption("unsupported IVFIndex version".into()));
        }

        let mut pos = 0usize;
        let read_f32s = |pos: &mut usize, count: usize| -> Result<Vec<f32>> {
            let bytes = count * 4;
            if *pos + bytes > body.len() {
                return Err(HisamError::DataCorruption("IVFIndex truncated f32 block".into()));
            }
            let v: Vec<f32> = body[*pos..*pos + bytes]
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            *pos += bytes;
            Ok(v)
        };
        let read_u32s = |pos: &mut usize, count: usize| -> Result<Vec<u32>> {
            let bytes = count * 4;
            if *pos + bytes > body.len() {
                return Err(HisamError::DataCorruption("IVFIndex truncated u32 block".into()));
            }
            let v: Vec<u32> = body[*pos..*pos + bytes]
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            *pos += bytes;
            Ok(v)
        };
        let read_u64s = |pos: &mut usize, count: usize| -> Result<Vec<usize>> {
            let bytes = count * 8;
            if *pos + bytes > body.len() {
                return Err(HisamError::DataCorruption("IVFIndex truncated u64 block".into()));
            }
            let v: Vec<usize> = body[*pos..*pos + bytes]
                .chunks_exact(8)
                .map(|b| u64::from_le_bytes(b.try_into().unwrap()) as usize)
                .collect();
            *pos += bytes;
            Ok(v)
        };

        let centroids = read_f32s(&mut pos, n_clusters * dim)?;
        let cluster_starts = read_u64s(&mut pos, n_clusters)?;
        let cluster_ends = read_u64s(&mut pos, n_clusters)?;
        let packed_len = cluster_ends.last().copied().unwrap_or(0);
        let packed_ids = read_u32s(&mut pos, packed_len)?;
        let packed_vectors = read_f32s(&mut pos, packed_len * dim)?;
        let packed_sq_norms = read_f32s(&mut pos, packed_len)?;
        let packed_inv_norms = read_f32s(&mut pos, packed_len)?;

        let mut extra_ids = Vec::with_capacity(n_clusters);
        let mut extra_vecs = Vec::with_capacity(n_clusters);
        let mut extra_sq = Vec::with_capacity(n_clusters);
        let mut extra_inv = Vec::with_capacity(n_clusters);
        for _ in 0..n_clusters {
            let ex_len = read_u64s(&mut pos, 1)?[0];
            extra_ids.push(read_u32s(&mut pos, ex_len)?);
            extra_vecs.push(read_f32s(&mut pos, ex_len * dim)?);
            extra_sq.push(read_f32s(&mut pos, ex_len)?);
            extra_inv.push(read_f32s(&mut pos, ex_len)?);
        }

        let centroid_sq_norms: Vec<f32> = (0..n_clusters)
            .map(|c| norm_sq_f32(&centroids[c * dim..(c + 1) * dim]))
            .collect();

        Ok((
            Self {
                n_clusters,
                nprobe,
                metric,
                seed: 42,
                dimension: dim,
                trained: true,
                centroids,
                centroid_sq_norms,
                packed_vectors,
                packed_ids,
                packed_sq_norms,
                packed_inv_norms,
                cluster_starts,
                cluster_ends,
                total_items,
                extra_ids,
                extra_vecs,
                extra_sq,
                extra_inv,
            },
            epoch,
        ))
    }
}
