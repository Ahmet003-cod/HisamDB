use std::cell::RefCell;
use std::fs::{self, File};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::error::{HisamError, Result};
use crate::index::ivf::{assign_coarse_parallel, train_kmeans_coarse};
use crate::simd::{dot_f32, dot_f32_4rows, f16_dot_f32, norm_sq_f32, normalize_into, normalize_vec};
use crate::storage::binary::{load_vectors_header, write_vectors_atomic_aligned, VEC_HEADER_SIZE};
use crate::types::{Metric, StorageDType};
use crate::util::{
    atomic_write, crc32, f32_to_f16, open_file_direct_io, read_exact_at, read_exact_at_direct,
    top_k_min_pairs, AlignedBuf, Rng, DIRECT_IO_ALIGN,
};

const DISK_META_MAGIC: &[u8; 8] = b"HDBDSK01";

thread_local! {
    static DISK_READ_BUF: RefCell<Vec<u8>> = RefCell::new(Vec::new());
    static DISK_ALIGNED_BUF: RefCell<AlignedBuf> = const { RefCell::new(AlignedBuf::new()) };
}

/// Fixed-RAM-budget streaming exact scanner over a `.hdbvec` file on disk.
pub struct DiskStreamingScanner {
    pub block_rows: usize,
}

impl DiskStreamingScanner {
    pub fn new(block_rows: usize) -> Self {
        Self {
            block_rows: block_rows.max(256),
        }
    }

    pub fn search(
        &self,
        query: &[f32],
        vec_path: &Path,
        metric: Metric,
        k: usize,
        deleted_mask: Option<&[bool]>,
        allowed_mask: Option<&[bool]>,
    ) -> Result<Vec<(usize, f32)>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let (dtype, dim, count, _data_crc) = load_vectors_header(vec_path)?;
        if count == 0 || dim == 0 {
            return Ok(Vec::new());
        }
        if query.len() != dim {
            return Err(HisamError::DimensionMismatch {
                expected: dim,
                got: query.len(),
            });
        }
        let file = File::open(vec_path)?;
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
        let item_bytes = match dtype {
            StorageDType::Float32 => 4usize,
            StorageDType::Float16 => 2usize,
        };
        let row_bytes = dim * item_bytes;
        let mut raw_buf = vec![0u8; self.block_rows.min(count) * row_bytes];
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(k * 2);

        let mut start = 0usize;
        while start < count {
            let rows = self.block_rows.min(count - start);
            let nbytes = rows * row_bytes;
            let offset = VEC_HEADER_SIZE as u64 + (start * row_bytes) as u64;
            read_exact_at(&file, offset, &mut raw_buf[..nbytes])?;

            for r in 0..rows {
                let slot = start + r;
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
                let rbuf = &raw_buf[r * row_bytes..(r + 1) * row_bytes];
                let d = match dtype {
                    StorageDType::Float32 => {
                        let f32_slice = unsafe {
                            std::slice::from_raw_parts(rbuf.as_ptr() as *const f32, dim)
                        };
                        match metric {
                            Metric::Cosine => {
                                let nrm = norm_sq_f32(f32_slice).sqrt();
                                let inv = if nrm > 0.0 { 1.0 / nrm } else { 0.0 };
                                1.0 - (dot_f32(q_work, f32_slice) * inv).clamp(-1.0, 1.0)
                            }
                            Metric::DotProduct => -dot_f32(q_work, f32_slice),
                            Metric::Euclidean => {
                                let rsq = norm_sq_f32(f32_slice);
                                (q_sq + rsq - 2.0 * dot_f32(q_work, f32_slice)).max(0.0).sqrt()
                            }
                        }
                    }
                    StorageDType::Float16 => {
                        let u16_slice = unsafe {
                            std::slice::from_raw_parts(rbuf.as_ptr() as *const u16, dim)
                        };
                        match metric {
                            Metric::Cosine => {
                                let mut rsq = 0.0f32;
                                for &h in u16_slice {
                                    let v = crate::util::f16_to_f32(h);
                                    rsq += v * v;
                                }
                                let inv = if rsq > 0.0 { 1.0 / rsq.sqrt() } else { 0.0 };
                                1.0 - (f16_dot_f32(q_work, u16_slice) * inv).clamp(-1.0, 1.0)
                            }
                            Metric::DotProduct => -f16_dot_f32(q_work, u16_slice),
                            Metric::Euclidean => {
                                let mut rsq = 0.0f32;
                                for &h in u16_slice {
                                    let v = crate::util::f16_to_f32(h);
                                    rsq += v * v;
                                }
                                (q_sq + rsq - 2.0 * f16_dot_f32(q_work, u16_slice))
                                    .max(0.0)
                                    .sqrt()
                            }
                        }
                    }
                };
                best.push((slot, d));
            }
            if best.len() > k * 2 {
                top_k_min_pairs(&mut best, k);
            }
            start += rows;
        }
        top_k_min_pairs(&mut best, k);
        Ok(best)
    }
}

/// Partitioned Out-of-Core Disk Index (Disk-Resident IVF).
///
/// RAM keeps ONLY coarse centroids, cluster offsets, packed slot IDs, and cached norms.
/// Cluster-ordered vectors reside in `.hdbdisk` and are read via lock-free positional I/O
/// (`seek_read` on Windows, `read_at` on Unix) for only the `nprobe` nearest clusters.
#[derive(Debug)]
pub struct DiskIndex {
    pub n_clusters: usize,
    pub nprobe: usize,
    pub metric: Metric,
    pub storage_dtype: StorageDType,
    pub seed: u64,
    dimension: usize,
    total_items: usize,
    trained: bool,
    pub centroids: Vec<f32>,
    centroid_sq_norms: Vec<f32>,
    cluster_starts: Vec<usize>,
    cluster_ends: Vec<usize>,
    packed_ids: Vec<u32>,
    packed_sq_norms: Vec<f32>,
    packed_inv_norms: Vec<f32>,
    disk_file: Option<Arc<File>>,
    direct_io: bool,
    bytes_read_total: AtomicU64,
    in_memory_f32: Option<Vec<f32>>,
    in_memory_f16: Option<Vec<u16>>,
}

impl DiskIndex {
    pub fn new(
        n_clusters: usize,
        nprobe: usize,
        metric: Metric,
        storage_dtype: StorageDType,
        seed: u64,
    ) -> Self {
        Self {
            n_clusters: n_clusters.max(1),
            nprobe: nprobe.max(1),
            metric,
            storage_dtype,
            seed,
            dimension: 0,
            total_items: 0,
            trained: false,
            centroids: Vec::new(),
            centroid_sq_norms: Vec::new(),
            cluster_starts: Vec::new(),
            cluster_ends: Vec::new(),
            packed_ids: Vec::new(),
            packed_sq_norms: Vec::new(),
            packed_inv_norms: Vec::new(),
            disk_file: None,
            direct_io: false,
            bytes_read_total: AtomicU64::new(0),
            in_memory_f32: None,
            in_memory_f16: None,
        }
    }

    pub fn is_trained(&self) -> bool {
        self.trained
    }

    pub fn is_disk_backed(&self) -> bool {
        self.disk_file.is_some()
    }

    pub fn is_direct_io(&self) -> bool {
        self.direct_io
    }

    pub fn bytes_read_total(&self) -> u64 {
        self.bytes_read_total.load(Ordering::Relaxed)
    }

    pub fn reset_bytes_read(&self) {
        self.bytes_read_total.store(0, Ordering::Relaxed);
    }

    pub fn total_items(&self) -> usize {
        self.total_items
    }

    /// Build cluster-ordered disk partitions; writes `.hdbdisk` (and optional `.hdbdisk.meta`)
    /// when `disk_vec_path` is provided, releasing raw vector RAM immediately.
    pub fn build(
        &mut self,
        vectors: &[f32],
        n: usize,
        dim: usize,
        disk_vec_path: Option<&Path>,
        meta_path: Option<&Path>,
        epoch: u64,
        n_iter: usize,
    ) -> Result<()> {
        if n == 0 || dim == 0 || vectors.len() < n * dim {
            return Err(HisamError::InvalidVector(
                "DiskIndex::build requires non-empty matrix".into(),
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
        let mut packed_ids = vec![0u32; n];
        let mut packed_sq_norms = vec![0.0f32; n];
        let mut packed_inv_norms = vec![0.0f32; n];

        let mut reordered_f32 = vec![0.0f32; n * dim];
        for i in 0..n {
            let cid = assign[i] as usize;
            let pos = cursor[cid];
            cursor[cid] += 1;
            let src = &vectors[i * dim..(i + 1) * dim];
            reordered_f32[pos * dim..(pos + 1) * dim].copy_from_slice(src);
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
        self.cluster_starts = starts;
        self.cluster_ends = ends;
        self.packed_ids = packed_ids;
        self.packed_sq_norms = packed_sq_norms;
        self.packed_inv_norms = packed_inv_norms;
        self.total_items = n;
        self.trained = true;
        self.disk_file = None;
        self.in_memory_f32 = None;
        self.in_memory_f16 = None;

        if let Some(vec_path) = disk_vec_path {
            match self.storage_dtype {
                StorageDType::Float32 => {
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            reordered_f32.as_ptr() as *const u8,
                            reordered_f32.len() * 4,
                        )
                    };
                    write_vectors_atomic_aligned(
                        vec_path,
                        StorageDType::Float32,
                        dim,
                        n,
                        bytes,
                        true,
                        DIRECT_IO_ALIGN,
                    )?;
                }
                StorageDType::Float16 => {
                    let f16_data: Vec<u16> = reordered_f32.iter().map(|&v| f32_to_f16(v)).collect();
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            f16_data.as_ptr() as *const u8,
                            f16_data.len() * 2,
                        )
                    };
                    write_vectors_atomic_aligned(
                        vec_path,
                        StorageDType::Float16,
                        dim,
                        n,
                        bytes,
                        true,
                        DIRECT_IO_ALIGN,
                    )?;
                }
            }
            drop(reordered_f32);
            self.disk_file = Some(Arc::new(File::open(vec_path)?));
            self.direct_io = false;
            self.bytes_read_total.store(0, Ordering::Relaxed);
            if let Some(mp) = meta_path {
                self.save_meta(mp, epoch)?;
            }
        } else {
            match self.storage_dtype {
                StorageDType::Float32 => self.in_memory_f32 = Some(reordered_f32),
                StorageDType::Float16 => {
                    let f16_data: Vec<u16> = reordered_f32.iter().map(|&v| f32_to_f16(v)).collect();
                    self.in_memory_f16 = Some(f16_data);
                }
            }
        }
        Ok(())
    }

    pub fn save_meta(&self, meta_path: &Path, epoch: u64) -> Result<()> {
        if !self.trained {
            return Err(HisamError::NotTrained("DiskIndex".into()));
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
        for &v in &self.packed_sq_norms {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.packed_inv_norms {
            body.extend_from_slice(&v.to_le_bytes());
        }

        let body_crc = crc32(&body);
        let mut hdr_prefix = Vec::with_capacity(40);
        hdr_prefix.extend_from_slice(DISK_META_MAGIC);
        hdr_prefix.extend_from_slice(&1u16.to_le_bytes());
        hdr_prefix.extend_from_slice(&self.metric.to_u16().to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.n_clusters as u16).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.nprobe as u16).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.storage_dtype.to_u16() as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.total_items as u64).to_le_bytes());
        hdr_prefix.extend_from_slice(&epoch.to_le_bytes());
        let hdr_crc = crc32(&hdr_prefix);

        let mut out = Vec::with_capacity(48 + body.len());
        out.extend_from_slice(&hdr_prefix);
        out.extend_from_slice(&hdr_crc.to_le_bytes());
        out.extend_from_slice(&body_crc.to_le_bytes());
        out.extend_from_slice(&body);
        atomic_write(meta_path, &out)
    }

    pub fn load(disk_vec_path: &Path, meta_path: &Path) -> Result<(Self, u64)> {
        Self::load_inner(disk_vec_path, meta_path, false)
    }

    /// Open a `DiskIndex` using unbuffered Direct I/O (`FILE_FLAG_NO_BUFFERING` on Windows,
    /// `O_DIRECT` on Linux) so every cluster read bypasses the OS page cache.
    pub fn load_direct(disk_vec_path: &Path, meta_path: &Path) -> Result<(Self, u64)> {
        Self::load_inner(disk_vec_path, meta_path, true)
    }

    fn load_inner(disk_vec_path: &Path, meta_path: &Path, direct_io: bool) -> Result<(Self, u64)> {
        let raw = fs::read(meta_path)?;
        if raw.len() < 48 || &raw[0..8] != DISK_META_MAGIC {
            return Err(HisamError::DataCorruption(
                "invalid DiskIndex meta header".into(),
            ));
        }
        let hdr_crc = u32::from_le_bytes(raw[40..44].try_into().unwrap());
        let body_crc = u32::from_le_bytes(raw[44..48].try_into().unwrap());
        if crc32(&raw[0..40]) != hdr_crc {
            return Err(HisamError::DataCorruption(
                "DiskIndex header CRC32 mismatch".into(),
            ));
        }
        let body = &raw[48..];
        if crc32(body) != body_crc {
            return Err(HisamError::DataCorruption(
                "DiskIndex body CRC32 mismatch".into(),
            ));
        }
        let metric = Metric::from_u16(u16::from_le_bytes(raw[10..12].try_into().unwrap()))?;
        let n_clusters = u16::from_le_bytes(raw[12..14].try_into().unwrap()) as usize;
        let nprobe = u16::from_le_bytes(raw[14..16].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let dtype_code = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as u16;
        let storage_dtype = StorageDType::from_u16(dtype_code)?;
        let total_items = u64::from_le_bytes(raw[24..32].try_into().unwrap()) as usize;
        let epoch = u64::from_le_bytes(raw[32..40].try_into().unwrap());

        let mut pos = 0usize;
        let read_f32s = |pos: &mut usize, count: usize| -> Result<Vec<f32>> {
            let bytes = count * 4;
            if *pos + bytes > body.len() {
                return Err(HisamError::DataCorruption("DiskIndex truncated f32 block".into()));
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
                return Err(HisamError::DataCorruption("DiskIndex truncated u32 block".into()));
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
                return Err(HisamError::DataCorruption("DiskIndex truncated u64 block".into()));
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
        let packed_ids = read_u32s(&mut pos, total_items)?;
        let packed_sq_norms = read_f32s(&mut pos, total_items)?;
        let packed_inv_norms = read_f32s(&mut pos, total_items)?;

        let (v_dtype, v_dim, v_count, _) = load_vectors_header(disk_vec_path)?;
        if v_dtype != storage_dtype || v_dim != dim || v_count != total_items {
            return Err(HisamError::DataCorruption(
                "DiskIndex vector file metadata mismatch".into(),
            ));
        }

        let centroid_sq_norms: Vec<f32> = (0..n_clusters)
            .map(|c| norm_sq_f32(&centroids[c * dim..(c + 1) * dim]))
            .collect();

        let disk_file = if direct_io {
            open_file_direct_io(disk_vec_path)?
        } else {
            File::open(disk_vec_path)?
        };

        Ok((
            Self {
                n_clusters,
                nprobe,
                metric,
                storage_dtype,
                seed: 42,
                dimension: dim,
                total_items,
                trained: true,
                centroids,
                centroid_sq_norms,
                cluster_starts,
                cluster_ends,
                packed_ids,
                packed_sq_norms,
                packed_inv_norms,
                disk_file: Some(Arc::new(disk_file)),
                direct_io,
                bytes_read_total: AtomicU64::new(0),
                in_memory_f32: None,
                in_memory_f16: None,
            },
            epoch,
        ))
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
            return Err(HisamError::NotTrained("DiskIndex".into()));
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

        let probe = nprobe.unwrap_or(self.nprobe).min(self.n_clusters);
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
        if probe < self.n_clusters {
            top_k_min_pairs(&mut cdists, probe);
        }

        let unfiltered = deleted_mask.is_none() && allowed_mask.is_none();
        let mut cands = Vec::with_capacity(cdists.len() * (self.total_items / self.n_clusters.max(1) + 1));

        let score_f32_block = |block: &[f32], s: usize, e: usize, cands: &mut Vec<(usize, f32)>| {
            let len = e - s;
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
                        Metric::Cosine => 1.0 - (dot * self.packed_inv_norms[p]).clamp(-1.0, 1.0),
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
                        Metric::Cosine => 1.0 - (dot * self.packed_inv_norms[p]).clamp(-1.0, 1.0),
                        Metric::DotProduct => -dot,
                        Metric::Euclidean => {
                            (q_sq + self.packed_sq_norms[p] - 2.0 * dot).max(0.0).sqrt()
                        }
                    };
                    cands.push((slot, dist));
                }
            }
        };

        let score_f16_block = |block: &[u16], s: usize, e: usize, cands: &mut Vec<(usize, f32)>| {
            let len = e - s;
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
                let dot = f16_dot_f32(q_work, &block[i * d..(i + 1) * d]);
                let dist = match self.metric {
                    Metric::Cosine => 1.0 - (dot * self.packed_inv_norms[p]).clamp(-1.0, 1.0),
                    Metric::DotProduct => -dot,
                    Metric::Euclidean => (q_sq + self.packed_sq_norms[p] - 2.0 * dot).max(0.0).sqrt(),
                };
                cands.push((slot, dist));
            }
        };

        if let Some(ref file) = self.disk_file {
            let item_bytes = match self.storage_dtype {
                StorageDType::Float32 => 4usize,
                StorageDType::Float16 => 2usize,
            };
            let row_bytes = d * item_bytes;
            DISK_READ_BUF.with(|cell| -> Result<()> {
                let mut buf = cell.borrow_mut();
                for &(cid, _) in &cdists {
                    let s = self.cluster_starts[cid];
                    let e = self.cluster_ends[cid];
                    if e <= s {
                        continue;
                    }
                    let nbytes = (e - s) * row_bytes;
                    // Align buffer capacity by allocating extra 4 bytes if needed
                    if buf.len() < nbytes {
                        buf.resize(nbytes, 0);
                    }
                    let offset = VEC_HEADER_SIZE as u64 + (s * row_bytes) as u64;
                    let bytes_fetched = if self.direct_io {
                        DISK_ALIGNED_BUF.with(|acell| {
                            let mut aligned = acell.borrow_mut();
                            read_exact_at_direct(file, offset, &mut buf[..nbytes], &mut aligned)
                        })?
                    } else {
                        read_exact_at(file, offset, &mut buf[..nbytes])?;
                        nbytes as u64
                    };
                    self.bytes_read_total
                        .fetch_add(bytes_fetched, Ordering::Relaxed);
                    match self.storage_dtype {
                        StorageDType::Float32 => {
                            let aligned_f32 = buf.as_ptr() as usize % std::mem::align_of::<f32>() == 0;
                            if aligned_f32 {
                                let slice = unsafe {
                                    std::slice::from_raw_parts(buf.as_ptr() as *const f32, (e - s) * d)
                                };
                                score_f32_block(slice, s, e, &mut cands);
                            } else {
                                let tmp: Vec<f32> = buf[..nbytes]
                                    .chunks_exact(4)
                                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                                    .collect();
                                score_f32_block(&tmp, s, e, &mut cands);
                            }
                        }
                        StorageDType::Float16 => {
                            let aligned_u16 = buf.as_ptr() as usize % std::mem::align_of::<u16>() == 0;
                            if aligned_u16 {
                                let slice = unsafe {
                                    std::slice::from_raw_parts(buf.as_ptr() as *const u16, (e - s) * d)
                                };
                                score_f16_block(slice, s, e, &mut cands);
                            } else {
                                let tmp: Vec<u16> = buf[..nbytes]
                                    .chunks_exact(2)
                                    .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
                                    .collect();
                                score_f16_block(&tmp, s, e, &mut cands);
                            }
                        }
                    }
                }
                Ok(())
            })?;
        } else if let Some(ref f32s) = self.in_memory_f32 {
            for &(cid, _) in &cdists {
                let s = self.cluster_starts[cid];
                let e = self.cluster_ends[cid];
                if e > s {
                    score_f32_block(&f32s[s * d..e * d], s, e, &mut cands);
                }
            }
        } else if let Some(ref f16s) = self.in_memory_f16 {
            for &(cid, _) in &cdists {
                let s = self.cluster_starts[cid];
                let e = self.cluster_ends[cid];
                if e > s {
                    score_f16_block(&f16s[s * d..e * d], s, e, &mut cands);
                }
            }
        }

        top_k_min_pairs(&mut cands, k);
        Ok(cands)
    }

    /// Bytes kept in RAM (excludes on-disk `.hdbdisk` vector pages).
    pub fn ram_bytes(&self) -> usize {
        let mut total = (self.centroids.len()
            + self.centroid_sq_norms.len()
            + self.packed_sq_norms.len()
            + self.packed_inv_norms.len())
            * 4
            + self.packed_ids.len() * 4
            + (self.cluster_starts.len() + self.cluster_ends.len()) * 8;
        if let Some(ref v) = self.in_memory_f32 {
            total += v.len() * 4;
        }
        if let Some(ref v) = self.in_memory_f16 {
            total += v.len() * 2;
        }
        total
    }
}
