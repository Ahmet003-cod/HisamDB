use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::error::{HisamError, Result};
use crate::filtering::{Filter, MetadataIndex};
use crate::index::{DiskIndex, FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex};
use crate::quantization::{BinaryQuantizer, Float16Quantizer, ProductQuantizer, ScalarQuantizer};
use crate::search::{
    fuse_min_max, fuse_rrf, fuse_z_score, BM25Index, FusionMethod, SparseVectorIndex,
};
use crate::simd::{dot_f32, norm_sq_f32, normalize_vec};
use crate::storage::{
    load_collection_meta, load_vectors_f16, load_vectors_f32, save_collection_meta,
    write_vectors_atomic, CollectionSnapshot, WalOp, WriteAheadLog,
};
use crate::types::{
    CollectionConfig, CollectionStats, IndexType, Metadata, Metric, QuantizationType,
    SearchResult, SparseVector, StorageDType, StoredItem,
};
use crate::util::{f16_to_f32, f32_to_f16, top_k_min_pairs, validate_vector};

struct CollectionInner {
    name: String,
    config: CollectionConfig,
    dir: Option<PathBuf>,
    epoch: u64,
    wal: Option<WriteAheadLog>,

    // Slot-aligned parallel storage
    ids: Vec<String>,
    id_to_idx: HashMap<String, usize>,
    documents: Vec<Option<String>>,
    metadatas: Vec<Option<Metadata>>,
    sparse_vectors: Vec<Option<SparseVector>>,
    deleted_mask: Vec<bool>,
    deleted_count: usize,

    // Raw contiguous vectors & norm caches
    vectors_f32: Vec<f32>,
    vectors_f16: Vec<u16>,
    sq_norms: Vec<f32>,
    inv_norms: Vec<f32>,

    // Auxiliary search indexes
    meta_index: MetadataIndex,
    bm25_index: BM25Index,
    sparse_index: SparseVectorIndex,

    // Quantizers & compressed buffers
    scalar_q: Option<ScalarQuantizer>,
    quantized_i8: Vec<i8>,
    sq_scaled_sq: Vec<f32>,
    sq_recon_inv: Vec<f32>,

    binary_q: Option<BinaryQuantizer>,
    quantized_bin: Vec<u64>,

    pq_q: Option<ProductQuantizer>,
    quantized_pq_t: Vec<u8>,

    // ANN / Disk indexes
    ivf_index: Option<IVFIndex>,
    ivf_pq_index: Option<IVFPQIndex>,
    hnsw_index: Option<HNSWIndex>,
    disk_index: Option<DiskIndex>,
    index_dirty: bool,
}

impl CollectionInner {
    fn new(name: String, config: CollectionConfig, dir: Option<PathBuf>) -> Result<Self> {
        if config.dimension == 0 {
            return Err(HisamError::InvalidConfig(
                "collection dimension must be > 0".into(),
            ));
        }
        let wal = if let Some(ref d) = dir {
            std::fs::create_dir_all(d)?;
            let wal_path = d.join(format!("{name}.hdbwal"));
            Some(WriteAheadLog::open(wal_path, config.index_params.wal_sync)?)
        } else {
            None
        };
        let bm25_k1 = config.index_params.bm25_k1;
        let bm25_b = config.index_params.bm25_b;
        Ok(Self {
            name,
            config,
            dir,
            epoch: 0,
            wal,
            ids: Vec::new(),
            id_to_idx: HashMap::new(),
            documents: Vec::new(),
            metadatas: Vec::new(),
            sparse_vectors: Vec::new(),
            deleted_mask: Vec::new(),
            deleted_count: 0,
            vectors_f32: Vec::new(),
            vectors_f16: Vec::new(),
            sq_norms: Vec::new(),
            inv_norms: Vec::new(),
            meta_index: MetadataIndex::new(),
            bm25_index: BM25Index::new(bm25_k1, bm25_b),
            sparse_index: SparseVectorIndex::new(),
            scalar_q: None,
            quantized_i8: Vec::new(),
            sq_scaled_sq: Vec::new(),
            sq_recon_inv: Vec::new(),
            binary_q: None,
            quantized_bin: Vec::new(),
            pq_q: None,
            quantized_pq_t: Vec::new(),
            ivf_index: None,
            ivf_pq_index: None,
            hnsw_index: None,
            disk_index: None,
            index_dirty: false,
        })
    }

    fn path_for(&self, ext: &str) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(format!("{}{ext}", self.name)))
    }

    fn dim(&self) -> usize {
        self.config.dimension
    }

    fn alive_count(&self) -> usize {
        self.ids.len().saturating_sub(self.deleted_count)
    }

    fn push_raw_vector(&mut self, vec: &[f32]) {
        let sq = norm_sq_f32(vec);
        let nrm = sq.sqrt();
        let inv = if nrm > 0.0 { 1.0 / nrm } else { 0.0 };
        self.sq_norms.push(sq);
        self.inv_norms.push(inv);
        match self.config.storage_dtype {
            StorageDType::Float32 => {
                self.vectors_f32.extend_from_slice(vec);
            }
            StorageDType::Float16 => {
                for &v in vec {
                    self.vectors_f16.push(f32_to_f16(v));
                }
            }
        }
    }

    fn overwrite_raw_vector(&mut self, slot: usize, vec: &[f32]) {
        let d = self.dim();
        let sq = norm_sq_f32(vec);
        let nrm = sq.sqrt();
        let inv = if nrm > 0.0 { 1.0 / nrm } else { 0.0 };
        if slot < self.sq_norms.len() {
            self.sq_norms[slot] = sq;
            self.inv_norms[slot] = inv;
        }
        match self.config.storage_dtype {
            StorageDType::Float32 => {
                if (slot + 1) * d <= self.vectors_f32.len() {
                    self.vectors_f32[slot * d..(slot + 1) * d].copy_from_slice(vec);
                }
            }
            StorageDType::Float16 => {
                if (slot + 1) * d <= self.vectors_f16.len() {
                    let dst = &mut self.vectors_f16[slot * d..(slot + 1) * d];
                    for (o, &v) in dst.iter_mut().zip(vec.iter()) {
                        *o = f32_to_f16(v);
                    }
                }
            }
        }
    }

    fn get_row_f32(&self, slot: usize) -> Option<Vec<f32>> {
        let d = self.dim();
        match self.config.storage_dtype {
            StorageDType::Float32 => {
                if (slot + 1) * d <= self.vectors_f32.len() {
                    Some(self.vectors_f32[slot * d..(slot + 1) * d].to_vec())
                } else {
                    None
                }
            }
            StorageDType::Float16 => {
                if (slot + 1) * d <= self.vectors_f16.len() {
                    Some(
                        self.vectors_f16[slot * d..(slot + 1) * d]
                            .iter()
                            .map(|&h| f16_to_f32(h))
                            .collect(),
                    )
                } else {
                    None
                }
            }
        }
    }

    fn rebuild_quantizers(&mut self) -> Result<()> {
        let n = self.ids.len();
        let d = self.dim();
        if n == 0 || self.vectors_f32.len() < n * d {
            return Ok(());
        }
        match self.config.quantization {
            QuantizationType::None | QuantizationType::Float16 => {}
            QuantizationType::Int8 => {
                let mut sq = ScalarQuantizer::new(None)?;
                sq.fit(&self.vectors_f32, n, d)?;
                let codes = sq.encode(&self.vectors_f32, n)?;
                let (ssq, rinv) = sq.precompute_db_norms(&codes, n)?;
                self.scalar_q = Some(sq);
                self.quantized_i8 = codes;
                self.sq_scaled_sq = ssq;
                self.sq_recon_inv = rinv;
            }
            QuantizationType::Binary => {
                let mut bq = BinaryQuantizer::new(self.config.index_params.binary_use_mean_threshold);
                bq.fit(&self.vectors_f32, n, d)?;
                let codes = bq.encode(&self.vectors_f32, n)?;
                self.binary_q = Some(bq);
                self.quantized_bin = codes;
            }
            QuantizationType::Pq => {
                let mut pq = ProductQuantizer::new(
                    self.config.index_params.pq_subvectors,
                    self.config.index_params.pq_centroids,
                    self.config.metric,
                    self.config.index_params.pq_iter,
                    self.config.index_params.seed,
                )?;
                pq.fit(&self.vectors_f32, n, d, None)?;
                let codes_t = pq.encode_transposed(&self.vectors_f32, n)?;
                self.pq_q = Some(pq);
                self.quantized_pq_t = codes_t;
            }
        }
        Ok(())
    }

    fn rebuild_index(&mut self) -> Result<()> {
        let n = self.ids.len();
        let d = self.dim();
        let params = self.config.index_params.clone();
        self.rebuild_quantizers()?;

        if n == 0 {
            self.ivf_index = None;
            self.ivf_pq_index = None;
            self.hnsw_index = None;
            self.disk_index = None;
            self.index_dirty = false;
            return Ok(());
        }

        // Materialize f32 view if storage is f16
        let f32_owned: Vec<f32>;
        let vec_slice: &[f32] = if self.config.storage_dtype == StorageDType::Float32
            && self.vectors_f32.len() >= n * d
        {
            &self.vectors_f32[..n * d]
        } else if self.config.storage_dtype == StorageDType::Float16
            && self.vectors_f16.len() >= n * d
        {
            f32_owned = Float16Quantizer::decode(&self.vectors_f16[..n * d]);
            &f32_owned
        } else {
            return Err(HisamError::NotTrained(
                "raw vectors unavailable in RAM to rebuild index".into(),
            ));
        };

        match self.config.index_type {
            IndexType::Flat => {
                self.ivf_index = None;
                self.ivf_pq_index = None;
                self.hnsw_index = None;
                self.disk_index = None;
            }
            IndexType::Ivf => {
                let mut ivf = IVFIndex::new(
                    params.n_clusters,
                    params.nprobe,
                    self.config.metric,
                    params.seed,
                );
                ivf.train(vec_slice, n, d, params.ivf_iter)?;
                self.ivf_index = Some(ivf);
            }
            IndexType::IvfPq => {
                let mut ivfpq = IVFPQIndex::new(
                    params.n_clusters,
                    params.nprobe,
                    params.pq_subvectors,
                    params.pq_centroids,
                    self.config.metric,
                    params.seed,
                );
                ivfpq.train(vec_slice, n, d, params.ivf_iter, params.pq_iter)?;
                self.ivf_pq_index = Some(ivfpq);
            }
            IndexType::Hnsw => {
                let mut hnsw = HNSWIndex::new(
                    d,
                    self.config.metric,
                    params.hnsw_m,
                    params.hnsw_ef_construction,
                    params.hnsw_ef_search,
                    params.seed,
                )?;
                hnsw.add_batch(vec_slice, n, 0)?;
                for (slot, &del) in self.deleted_mask.iter().enumerate() {
                    if del {
                        hnsw.mark_deleted(slot as u32);
                    }
                }
                self.hnsw_index = Some(hnsw);
            }
            IndexType::Disk => {
                let disk_vec_path = self.path_for(".hdbdisk");
                let disk_meta_path = self.path_for(".hdbdisk.meta");
                let mut disk = DiskIndex::new(
                    params.n_clusters,
                    params.nprobe,
                    self.config.metric,
                    self.config.storage_dtype,
                    params.seed,
                );
                disk.build(
                    vec_slice,
                    n,
                    d,
                    disk_vec_path.as_deref(),
                    disk_meta_path.as_deref(),
                    self.epoch,
                    params.ivf_iter,
                )?;
                self.disk_index = Some(disk);
            }
        }
        self.index_dirty = false;
        Ok(())
    }

    fn save(&mut self) -> Result<()> {
        if self.dir.is_none() {
            return Ok(());
        }
        let d = self.dim();
        let n = self.ids.len();

        // Build/refresh ANN or Disk index before writing snapshot so epoch matches.
        if self.index_dirty || self.needs_initial_build() {
            self.rebuild_index()?;
        }

        // Write raw vector file `.hdbvec` (unless raw vectors have already been dropped).
        if let Some(vec_path) = self.path_for(".hdbvec") {
            match self.config.storage_dtype {
                StorageDType::Float32 if self.vectors_f32.len() >= n * d => {
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            self.vectors_f32.as_ptr() as *const u8,
                            n * d * 4,
                        )
                    };
                    write_vectors_atomic(&vec_path, StorageDType::Float32, d, n, raw, true)?;
                }
                StorageDType::Float16 if self.vectors_f16.len() >= n * d => {
                    let raw = unsafe {
                        std::slice::from_raw_parts(
                            self.vectors_f16.as_ptr() as *const u8,
                            n * d * 2,
                        )
                    };
                    write_vectors_atomic(&vec_path, StorageDType::Float16, d, n, raw, true)?;
                }
                _ => {}
            }
        }

        // Save active index with matching epoch
        match self.config.index_type {
            IndexType::Ivf => {
                if let (Some(ref idx), Some(p)) = (&self.ivf_index, self.path_for(".hdbivf")) {
                    idx.save(&p, self.epoch)?;
                }
            }
            IndexType::IvfPq => {
                if let (Some(ref idx), Some(p)) = (&self.ivf_pq_index, self.path_for(".hdbivfpq")) {
                    idx.save(&p, self.epoch)?;
                }
            }
            IndexType::Hnsw => {
                if let (Some(ref idx), Some(p)) = (&self.hnsw_index, self.path_for(".hdbhnsw")) {
                    idx.save(&p, self.epoch)?;
                }
            }
            IndexType::Disk => {
                if let (Some(ref idx), Some(p)) = (&self.disk_index, self.path_for(".hdbdisk.meta")) {
                    idx.save_meta(&p, self.epoch)?;
                }
            }
            IndexType::Flat => {}
        }

        // Write collection snapshot `.hdbcol`
        if let Some(col_path) = self.path_for(".hdbcol") {
            let snap = CollectionSnapshot {
                name: self.name.clone(),
                config: self.config.clone(),
                epoch: self.epoch,
                ids: self.ids.clone(),
                documents: self.documents.clone(),
                metadatas: self.metadatas.clone(),
                sparse_vectors: self.sparse_vectors.clone(),
                deleted_mask: self.deleted_mask.clone(),
            };
            save_collection_meta(&col_path, &snap)?;
        }

        // Truncate WAL now that everything is durably persisted
        if let Some(ref wal) = self.wal {
            wal.truncate()?;
            wal.append_checkpoint(self.epoch, self.alive_count())?;
        }
        Ok(())
    }

    fn needs_initial_build(&self) -> bool {
        if self.ids.is_empty() {
            return false;
        }
        match self.config.index_type {
            IndexType::Flat => false,
            IndexType::Ivf => self.ivf_index.is_none(),
            IndexType::IvfPq => self.ivf_pq_index.is_none(),
            IndexType::Hnsw => self.hnsw_index.is_none(),
            IndexType::Disk => self.disk_index.is_none(),
        }
    }

    fn ensure_bm25_compiled(&mut self) {
        if !self.bm25_index.is_compiled() {
            self.bm25_index.compile();
        }
    }

    fn compact(&mut self) -> Result<usize> {
        let removed = self.deleted_count;
        if removed == 0 {
            return Ok(0);
        }
        let d = self.dim();
        let old_n = self.ids.len();

        let mut new_ids = Vec::with_capacity(old_n - removed);
        let mut new_id_map = HashMap::with_capacity(old_n - removed);
        let mut new_docs = Vec::with_capacity(old_n - removed);
        let mut new_metas = Vec::with_capacity(old_n - removed);
        let mut new_sparse = Vec::with_capacity(old_n - removed);
        let mut new_sq = Vec::with_capacity(old_n - removed);
        let mut new_inv = Vec::with_capacity(old_n - removed);
        let mut new_f32 = if !self.vectors_f32.is_empty() {
            Vec::with_capacity((old_n - removed) * d)
        } else {
            Vec::new()
        };
        let mut new_f16 = if !self.vectors_f16.is_empty() {
            Vec::with_capacity((old_n - removed) * d)
        } else {
            Vec::new()
        };

        for slot in 0..old_n {
            if self.deleted_mask[slot] {
                continue;
            }
            let new_slot = new_ids.len();
            let id = self.ids[slot].clone();
            new_id_map.insert(id.clone(), new_slot);
            new_ids.push(id);
            new_docs.push(self.documents[slot].clone());
            new_metas.push(self.metadatas[slot].clone());
            new_sparse.push(self.sparse_vectors[slot].clone());
            if slot < self.sq_norms.len() {
                new_sq.push(self.sq_norms[slot]);
                new_inv.push(self.inv_norms[slot]);
            }
            if !self.vectors_f32.is_empty() && (slot + 1) * d <= self.vectors_f32.len() {
                new_f32.extend_from_slice(&self.vectors_f32[slot * d..(slot + 1) * d]);
            }
            if !self.vectors_f16.is_empty() && (slot + 1) * d <= self.vectors_f16.len() {
                new_f16.extend_from_slice(&self.vectors_f16[slot * d..(slot + 1) * d]);
            }
        }

        // If DiskIndex dropped raw RAM vectors, reload them from `.hdbvec` for compaction
        if self.config.storage_dtype == StorageDType::Float32
            && new_f32.is_empty()
            && !new_ids.is_empty()
        {
            if let Some(vp) = self.path_for(".hdbvec") {
                if vp.exists() {
                    let (disk_vecs, cnt, vd) = load_vectors_f32(&vp, false)?;
                    if vd == d && cnt == old_n {
                        new_f32.reserve(new_ids.len() * d);
                        for slot in 0..old_n {
                            if !self.deleted_mask[slot] {
                                new_f32.extend_from_slice(&disk_vecs[slot * d..(slot + 1) * d]);
                            }
                        }
                    }
                }
            }
        }

        self.ids = new_ids;
        self.id_to_idx = new_id_map;
        self.documents = new_docs;
        self.metadatas = new_metas;
        self.sparse_vectors = new_sparse;
        self.deleted_mask = vec![false; self.ids.len()];
        self.deleted_count = 0;
        self.sq_norms = new_sq;
        self.inv_norms = new_inv;
        self.vectors_f32 = new_f32;
        self.vectors_f16 = new_f16;

        self.meta_index.rebuild(&self.metadatas, &self.deleted_mask);
        self.bm25_index.rebuild(&self.documents, &self.deleted_mask);
        self.sparse_index.rebuild(&self.sparse_vectors, &self.deleted_mask);

        self.epoch += 1;
        self.rebuild_index()?;
        if self.dir.is_some() {
            self.save()?;
            if self.config.index_type == IndexType::Disk && self.disk_index.is_some() {
                self.vectors_f32.clear();
                self.vectors_f32.shrink_to_fit();
            }
        }
        Ok(removed)
    }

    fn search_candidates_readonly(
        &self,
        query: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<(usize, f32)>> {
        if k == 0 || self.ids.is_empty() || self.alive_count() == 0 {
            return Ok(Vec::new());
        }
        let d = self.dim();
        validate_vector(query, d)?;

        let allowed_mask: Option<Vec<bool>> =
            filter.map(|f| self.meta_index.query_mask_readonly(f, self.ids.len()));
        if let Some(ref m) = allowed_mask {
            if !m.iter().any(|&v| v) {
                return Ok(Vec::new());
            }
        }
        let del_opt = if self.deleted_count > 0 {
            Some(self.deleted_mask.as_slice())
        } else {
            None
        };
        let allow_opt = allowed_mask.as_deref();

        // Dispatch by active index engine or quantizer
        match self.config.index_type {
            IndexType::Hnsw => {
                if let Some(ref hnsw) = self.hnsw_index {
                    return hnsw.search(query, k, None, allow_opt);
                }
            }
            IndexType::Ivf => {
                if let Some(ref ivf) = self.ivf_index {
                    return ivf.search(query, k, None, del_opt, allow_opt);
                }
            }
            IndexType::IvfPq => {
                if let Some(ref ivfpq) = self.ivf_pq_index {
                    return ivfpq.search(query, k, None, del_opt, allow_opt);
                }
            }
            IndexType::Disk => {
                if let Some(ref disk) = self.disk_index {
                    return disk.search(query, k, None, del_opt, allow_opt);
                }
            }
            IndexType::Flat => {}
        }

        // Flat / Quantized fallback
        match self.config.quantization {
            QuantizationType::Int8 => {
                if let Some(ref sq) = self.scalar_q {
                    let n = self.ids.len();
                    let mut dists = vec![0.0f32; n];
                    sq.compute_distances(
                        query,
                        &self.quantized_i8,
                        n,
                        self.config.metric,
                        Some(&self.sq_scaled_sq),
                        Some(&self.sq_recon_inv),
                        &mut dists,
                    )?;
                    let mut cands = Vec::with_capacity(n);
                    for (i, &dist) in dists.iter().enumerate() {
                        if let Some(del) = del_opt {
                            if del[i] {
                                continue;
                            }
                        }
                        if let Some(al) = allow_opt {
                            if !al[i] {
                                continue;
                            }
                        }
                        cands.push((i, dist));
                    }
                    top_k_min_pairs(&mut cands, k);
                    return Ok(cands);
                }
            }
            QuantizationType::Binary => {
                if let Some(ref bq) = self.binary_q {
                    let raw = if self.config.keep_raw_vectors && !self.vectors_f32.is_empty() {
                        Some(self.vectors_f32.as_slice())
                    } else {
                        None
                    };
                    return bq.search_with_rescore(
                        query,
                        &self.quantized_bin,
                        raw,
                        Some(&self.inv_norms),
                        Some(&self.sq_norms),
                        self.ids.len(),
                        self.config.metric,
                        k,
                        self.config.index_params.binary_rescore_multiplier,
                        del_opt,
                        allow_opt,
                    );
                }
            }
            QuantizationType::Pq => {
                if let Some(ref pq) = self.pq_q {
                    let n = self.ids.len();
                    let mut dists = vec![0.0f32; n];
                    pq.compute_distances_adc(
                        query,
                        &self.quantized_pq_t,
                        n,
                        self.config.metric,
                        &mut dists,
                    )?;
                    let mut cands = Vec::with_capacity(n);
                    for (i, &dist) in dists.iter().enumerate() {
                        if let Some(del) = del_opt {
                            if del[i] {
                                continue;
                            }
                        }
                        if let Some(al) = allow_opt {
                            if !al[i] {
                                continue;
                            }
                        }
                        cands.push((i, dist));
                    }
                    top_k_min_pairs(&mut cands, k);
                    return Ok(cands);
                }
            }
            QuantizationType::Float16 => {
                if !self.vectors_f16.is_empty() {
                    let n = self.ids.len();
                    let q_unit = if self.config.metric == Metric::Cosine {
                        normalize_vec(query)
                    } else {
                        Vec::new()
                    };
                    let q_sq = if self.config.metric == Metric::Euclidean {
                        norm_sq_f32(query)
                    } else {
                        0.0
                    };
                    let mut cands = Vec::with_capacity(n);
                    for i in 0..n {
                        if let Some(del) = del_opt {
                            if del[i] {
                                continue;
                            }
                        }
                        if let Some(al) = allow_opt {
                            if !al[i] {
                                continue;
                            }
                        }
                        let row = &self.vectors_f16[i * d..(i + 1) * d];
                        let dist = Float16Quantizer::distance_row(
                            query,
                            &q_unit,
                            q_sq,
                            row,
                            self.inv_norms[i],
                            self.sq_norms[i],
                            self.config.metric,
                        );
                        cands.push((i, dist));
                    }
                    top_k_min_pairs(&mut cands, k);
                    return Ok(cands);
                }
            }
            QuantizationType::None => {}
        }

        if let Some(al) = allow_opt {
            // Fast path when filter is selective
            let slots: Vec<usize> = al
                .iter()
                .enumerate()
                .filter_map(|(i, &ok)| {
                    if ok && !del_opt.map(|d| d[i]).unwrap_or(false) {
                        Some(i)
                    } else {
                        None
                    }
                })
                .collect();
            return Ok(FlatIndex::search_f32_subset(
                query,
                &self.vectors_f32,
                d,
                self.config.metric,
                Some(&self.inv_norms),
                Some(&self.sq_norms),
                &slots,
                k,
            ));
        }

        Ok(FlatIndex::search_f32(
            query,
            &self.vectors_f32,
            self.ids.len(),
            d,
            self.config.metric,
            Some(&self.inv_norms),
            Some(&self.sq_norms),
            k,
            del_opt,
            None,
        ))
    }

    fn materialize_results(&self, pairs: Vec<(usize, f32)>, score_is_distance: bool) -> Vec<SearchResult> {
        pairs
            .into_iter()
            .filter_map(|(slot, val)| {
                if slot >= self.ids.len() || self.deleted_mask[slot] {
                    return None;
                }
                let (score, distance) = if score_is_distance {
                    (self.config.metric.distance_to_similarity(val), val)
                } else {
                    (val, 0.0)
                };
                Some(SearchResult {
                    id: self.ids[slot].clone(),
                    score,
                    distance,
                    document: self.documents[slot].clone(),
                    metadata: self.metadatas[slot].clone(),
                })
            })
            .collect()
    }

    fn allowed_set_from_filter(&self, filter: Option<&Filter>) -> Option<HashSet<usize>> {
        filter.map(|f| {
            self.meta_index
                .query_slots_readonly(f)
                .into_iter()
                .collect()
        })
    }

    fn hybrid_search_readonly(
        &self,
        query_vector: Option<&[f32]>,
        query_text: Option<&str>,
        query_sparse: Option<&SparseVector>,
        limit: usize,
        alpha: f32,
        beta: f32,
        fusion: FusionMethod,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        if limit == 0 || self.alive_count() == 0 {
            return Ok(Vec::new());
        }
        let fetch_k = (limit * 4).max(50).min(self.ids.len());
        let allowed_set = self.allowed_set_from_filter(filter);
        let del_opt = if self.deleted_count > 0 {
            Some(self.deleted_mask.as_slice())
        } else {
            None
        };

        let mut ranked_lists: Vec<Vec<usize>> = Vec::new();
        let mut scored_lists: Vec<Vec<(usize, f32)>> = Vec::new();
        let mut weights: Vec<f32> = Vec::new();

        if let Some(qv) = query_vector {
            let dense = self.search_candidates_readonly(qv, fetch_k, filter)?;
            let ranked: Vec<usize> = dense.iter().map(|&(s, _)| s).collect();
            let scored: Vec<(usize, f32)> = dense
                .into_iter()
                .map(|(s, d)| (s, self.config.metric.distance_to_similarity(d)))
                .collect();
            ranked_lists.push(ranked);
            scored_lists.push(scored);
            weights.push(alpha);
        }
        if let Some(qt) = query_text {
            let bm25 = self.bm25_index.search(qt, fetch_k, del_opt, allowed_set.as_ref());
            ranked_lists.push(bm25.iter().map(|&(s, _)| s).collect());
            scored_lists.push(bm25);
            weights.push(beta);
        }
        if let Some(qs) = query_sparse {
            let sp = self.sparse_index.search(qs, fetch_k, del_opt, allowed_set.as_ref());
            ranked_lists.push(sp.iter().map(|&(s, _)| s).collect());
            scored_lists.push(sp);
            weights.push(beta);
        }

        if ranked_lists.is_empty() {
            return Ok(Vec::new());
        }

        let fused = match fusion {
            FusionMethod::Rrf { k } => fuse_rrf(&ranked_lists, &weights, k, limit),
            FusionMethod::MinMax => fuse_min_max(&scored_lists, &weights, limit),
            FusionMethod::ZScore => fuse_z_score(&scored_lists, &weights, limit),
        };
        Ok(self.materialize_results(fused, false))
    }

    fn apply_wal_replay(&mut self) -> Result<()> {
        let Some(ref wal) = self.wal else {
            return Ok(());
        };
        let (records, _truncated) = wal.replay(true)?;
        for rec in records {
            match rec.op {
                WalOp::Checkpoint { .. } | WalOp::Compact { .. } => {}
                WalOp::Delete { ids, .. } => {
                    for id in ids {
                        if let Some(slot) = self.id_to_idx.remove(&id) {
                            if !self.deleted_mask[slot] {
                                self.deleted_mask[slot] = true;
                                self.deleted_count += 1;
                                self.meta_index.remove(slot);
                                self.bm25_index.remove_document(slot as u32);
                                self.sparse_index.remove(slot as u32);
                                if let Some(ref mut hnsw) = self.hnsw_index {
                                    hnsw.mark_deleted(slot as u32);
                                }
                            }
                        }
                    }
                }
                WalOp::Add {
                    id,
                    vector,
                    document,
                    metadata,
                    sparse,
                    ..
                }
                | WalOp::Upsert {
                    id,
                    vector,
                    document,
                    metadata,
                    sparse,
                    ..
                } => {
                    if vector.len() != self.dim() {
                        continue;
                    }
                    if let Some(&slot) = self.id_to_idx.get(&id) {
                        self.overwrite_raw_vector(slot, &vector);
                        self.documents[slot] = document.clone();
                        self.metadatas[slot] = metadata.clone();
                        self.sparse_vectors[slot] = sparse.clone();
                        self.meta_index.update(slot, metadata);
                        self.bm25_index.update_document(slot as u32, document.as_deref());
                        self.sparse_index.update(slot as u32, sparse.as_ref());
                        self.index_dirty = true;
                    } else {
                        let slot = self.ids.len();
                        self.id_to_idx.insert(id.clone(), slot);
                        self.ids.push(id);
                        self.push_raw_vector(&vector);
                        self.documents.push(document.clone());
                        self.metadatas.push(metadata.clone());
                        self.sparse_vectors.push(sparse.clone());
                        self.deleted_mask.push(false);
                        self.meta_index.add(metadata);
                        self.bm25_index.add_document(slot as u32, document.as_deref());
                        self.sparse_index.add(slot as u32, sparse.as_ref());
                        self.index_dirty = true;
                    }
                }
            }
        }
        if !self.bm25_index.is_compiled() {
            self.bm25_index.compile();
        }
        Ok(())
    }
}

/// Thread-safe, GIL-free Rust Vector Collection supporting Flat, IVF, IVF-PQ, HNSW, DiskIndex,
/// quantization, Turkish Okapi BM25, Sparse, Hybrid RAG, Tombstone+WAL, and parallel batch search.
#[derive(Clone)]
pub struct Collection {
    inner: Arc<RwLock<CollectionInner>>,
}

impl Collection {
    pub fn in_memory(name: impl Into<String>, config: CollectionConfig) -> Result<Self> {
        let inner = CollectionInner::new(name.into(), config, None)?;
        Ok(Self {
            inner: Arc::new(RwLock::new(inner)),
        })
    }

    pub fn open_or_create(
        name: impl Into<String>,
        dir: impl Into<PathBuf>,
        config: CollectionConfig,
    ) -> Result<Self> {
        let name = name.into();
        let dir = dir.into();
        let col_path = dir.join(format!("{name}.hdbcol"));
        if col_path.exists() {
            return Self::open_existing(&name, &dir);
        }
        let inner = CollectionInner::new(name, config, Some(dir))?;
        Ok(Self {
            inner: Arc::new(RwLock::new(inner)),
        })
    }

    /// Cold-load an existing persisted collection from disk with CRC32 verification and WAL replay.
    pub fn open_existing(name: &str, dir: &Path) -> Result<Self> {
        let col_path = dir.join(format!("{name}.hdbcol"));
        let snap = load_collection_meta(&col_path)?;
        let mut inner = CollectionInner::new(name.to_owned(), snap.config, Some(dir.to_path_buf()))?;
        inner.epoch = snap.epoch;
        inner.ids = snap.ids;
        inner.documents = snap.documents;
        inner.metadatas = snap.metadatas;
        inner.sparse_vectors = snap.sparse_vectors;
        inner.deleted_mask = snap.deleted_mask;
        inner.deleted_count = inner.deleted_mask.iter().filter(|&&d| d).count();

        inner.id_to_idx.reserve(inner.ids.len());
        for (slot, id) in inner.ids.iter().enumerate() {
            if !inner.deleted_mask[slot] {
                inner.id_to_idx.insert(id.clone(), slot);
            }
        }

        // Load persisted ANN/Disk index if epoch matches
        let mut loaded_index = false;
        match inner.config.index_type {
            IndexType::Disk => {
                if let (Some(dp), Some(mp)) = (inner.path_for(".hdbdisk"), inner.path_for(".hdbdisk.meta")) {
                    if dp.exists() && mp.exists() {
                        if let Ok((disk, idx_epoch)) = DiskIndex::load(&dp, &mp) {
                            if idx_epoch == inner.epoch {
                                inner.disk_index = Some(disk);
                                loaded_index = true;
                            }
                        }
                    }
                }
            }
            IndexType::Hnsw => {
                if let Some(hp) = inner.path_for(".hdbhnsw") {
                    if hp.exists() {
                        if let Ok((hnsw, idx_epoch)) = HNSWIndex::load(&hp) {
                            if idx_epoch == inner.epoch {
                                inner.hnsw_index = Some(hnsw);
                                loaded_index = true;
                            }
                        }
                    }
                }
            }
            IndexType::Ivf => {
                if let Some(ip) = inner.path_for(".hdbivf") {
                    if ip.exists() {
                        if let Ok((ivf, idx_epoch)) = IVFIndex::load(&ip) {
                            if idx_epoch == inner.epoch {
                                inner.ivf_index = Some(ivf);
                                loaded_index = true;
                            }
                        }
                    }
                }
            }
            IndexType::IvfPq => {
                if let Some(ip) = inner.path_for(".hdbivfpq") {
                    if ip.exists() {
                        if let Ok((ivfpq, idx_epoch)) = IVFPQIndex::load(&ip) {
                            if idx_epoch == inner.epoch {
                                inner.ivf_pq_index = Some(ivfpq);
                                loaded_index = true;
                            }
                        }
                    }
                }
            }
            IndexType::Flat => {}
        }

        // For DiskIndex loaded cleanly from disk, skip loading raw `.hdbvec` into RAM!
        let skip_raw = loaded_index && inner.config.index_type == IndexType::Disk;
        if !skip_raw {
            if let Some(vp) = inner.path_for(".hdbvec") {
                if vp.exists() {
                    let d = inner.dim();
                    match inner.config.storage_dtype {
                        StorageDType::Float32 => {
                            let (vecs, cnt, vd) = load_vectors_f32(&vp, true)?;
                            if vd != d || cnt != inner.ids.len() {
                                return Err(HisamError::DataCorruption(
                                    "vector file count/dim mismatch with snapshot".into(),
                                ));
                            }
                            let mut sq = Vec::with_capacity(cnt);
                            let mut inv = Vec::with_capacity(cnt);
                            for i in 0..cnt {
                                let s = norm_sq_f32(&vecs[i * d..(i + 1) * d]);
                                sq.push(s);
                                let nrm = s.sqrt();
                                inv.push(if nrm > 0.0 { 1.0 / nrm } else { 0.0 });
                            }
                            inner.vectors_f32 = vecs;
                            inner.sq_norms = sq;
                            inner.inv_norms = inv;
                        }
                        StorageDType::Float16 => {
                            let (vecs, cnt, vd) = load_vectors_f16(&vp, true)?;
                            if vd != d || cnt != inner.ids.len() {
                                return Err(HisamError::DataCorruption(
                                    "f16 vector file count/dim mismatch with snapshot".into(),
                                ));
                            }
                            let (sq, inv) = Float16Quantizer::compute_norms(&vecs, cnt, d);
                            inner.vectors_f16 = vecs;
                            inner.sq_norms = sq;
                            inner.inv_norms = inv;
                        }
                    }
                }
            }
        }

        if inner.metadatas.iter().any(|m| m.is_some()) {
            inner.meta_index.rebuild(&inner.metadatas, &inner.deleted_mask);
        }
        if inner.documents.iter().any(|d| d.is_some()) {
            inner.bm25_index.rebuild(&inner.documents, &inner.deleted_mask);
        }
        if inner.sparse_vectors.iter().any(|s| s.is_some()) {
            inner.sparse_index.rebuild(&inner.sparse_vectors, &inner.deleted_mask);
        }

        if !loaded_index && inner.config.index_type != IndexType::Flat && !inner.ids.is_empty() {
            inner.rebuild_index()?;
        }

        inner.apply_wal_replay()?;

        Ok(Self {
            inner: Arc::new(RwLock::new(inner)),
        })
    }

    pub fn name(&self) -> String {
        self.inner.read().unwrap().name.clone()
    }

    pub fn count(&self) -> usize {
        self.inner.read().unwrap().alive_count()
    }

    pub fn count_where(&self, filter: &Filter) -> Result<usize> {
        let mut g = self.inner.write().unwrap();
        let slots = g.meta_index.query_slots(filter);
        Ok(slots.into_iter().filter(|&s| s < g.deleted_mask.len() && !g.deleted_mask[s]).count())
    }

    pub fn stats(&self) -> CollectionStats {
        let g = self.inner.read().unwrap();
        let vector_ram_bytes = g.vectors_f32.len() * 4
            + g.vectors_f16.len() * 2
            + g.sq_norms.len() * 4
            + g.inv_norms.len() * 4;
        let index_ram_bytes = g.ivf_index.as_ref().map(|i| i.memory_bytes()).unwrap_or(0)
            + g.ivf_pq_index.as_ref().map(|i| i.memory_bytes()).unwrap_or(0)
            + g.hnsw_index.as_ref().map(|i| i.memory_bytes()).unwrap_or(0)
            + g.disk_index.as_ref().map(|i| i.ram_bytes()).unwrap_or(0);
        let quantized_ram_bytes = g.quantized_i8.len()
            + g.sq_scaled_sq.len() * 4
            + g.sq_recon_inv.len() * 4
            + g.quantized_bin.len() * 8
            + g.quantized_pq_t.len();
        let wal_size_bytes = g.wal.as_ref().map(|w| w.size_bytes()).unwrap_or(0);

        CollectionStats {
            name: g.name.clone(),
            count: g.alive_count(),
            total_slots: g.ids.len(),
            deleted_count: g.deleted_count,
            dimension: g.dim(),
            metric: g.config.metric,
            index_type: g.config.index_type,
            quantization: g.config.quantization,
            vector_ram_bytes,
            index_ram_bytes,
            quantized_ram_bytes,
            wal_size_bytes,
        }
    }

    pub fn add(
        &self,
        id: impl Into<String>,
        vector: &[f32],
        document: Option<String>,
        metadata: Option<Metadata>,
        sparse: Option<SparseVector>,
    ) -> Result<()> {
        let id = id.into();
        let mut g = self.inner.write().unwrap();
        validate_vector(vector, g.dim())?;
        if g.id_to_idx.contains_key(&id) {
            return Err(HisamError::InvalidConfig(format!("duplicate id: '{id}'")));
        }
        let slot = g.ids.len();
        if let Some(ref wal) = g.wal {
            wal.append_add(
                g.epoch,
                &id,
                vector,
                document.as_deref(),
                metadata.as_ref(),
                sparse.as_ref(),
            )?;
        }
        g.id_to_idx.insert(id.clone(), slot);
        g.ids.push(id);
        g.push_raw_vector(vector);
        g.documents.push(document.clone());
        g.metadatas.push(metadata.clone());
        g.sparse_vectors.push(sparse.clone());
        g.deleted_mask.push(false);
        g.meta_index.add(metadata);
        if document.is_some() {
            g.bm25_index.add_document(slot as u32, document.as_deref());
        }
        if sparse.is_some() {
            g.sparse_index.add(slot as u32, sparse.as_ref());
        }

        if let Some(ref mut hnsw) = g.hnsw_index {
            hnsw.add_point(slot as u32, vector)?;
        } else if g.config.index_type != IndexType::Flat {
            g.index_dirty = true;
        }
        Ok(())
    }

    /// High-throughput bulk insert of contiguous row-major vectors `(ids.len(), dim)`.
    pub fn add_batch(
        &self,
        ids: Vec<String>,
        vectors: &[f32],
        documents: Option<Vec<Option<String>>>,
        metadatas: Option<Vec<Option<Metadata>>>,
        sparse_vectors: Option<Vec<Option<SparseVector>>>,
    ) -> Result<()> {
        let n = ids.len();
        if n == 0 {
            return Ok(());
        }
        let mut g = self.inner.write().unwrap();
        let d = g.dim();
        if vectors.len() != n * d {
            return Err(HisamError::DimensionMismatch {
                expected: n * d,
                got: vectors.len(),
            });
        }
        for i in 0..n {
            validate_vector(&vectors[i * d..(i + 1) * d], d)?;
        }

        let start_slot = g.ids.len();
        g.ids.reserve(n);
        g.id_to_idx.reserve(n);
        g.documents.reserve(n);
        g.metadatas.reserve(n);
        g.sparse_vectors.reserve(n);
        g.deleted_mask.reserve(n);
        g.sq_norms.reserve(n);
        g.inv_norms.reserve(n);
        if g.config.storage_dtype == StorageDType::Float32 {
            g.vectors_f32.reserve(n * d);
        } else {
            g.vectors_f16.reserve(n * d);
        }

        let mut docs_iter = documents.map(|v| v.into_iter());
        let mut metas_iter = metadatas.map(|v| v.into_iter());
        let mut sp_iter = sparse_vectors.map(|v| v.into_iter());

        for (i, id) in ids.into_iter().enumerate() {
            let slot = start_slot + i;
            let row = &vectors[i * d..(i + 1) * d];
            g.id_to_idx.insert(id.clone(), slot);
            g.ids.push(id);
            g.push_raw_vector(row);
            let doc = docs_iter.as_mut().and_then(|it| it.next()).flatten();
            let meta = metas_iter.as_mut().and_then(|it| it.next()).flatten();
            let sp = sp_iter.as_mut().and_then(|it| it.next()).flatten();
            if doc.is_some() {
                g.bm25_index.add_document(slot as u32, doc.as_deref());
            }
            if sp.is_some() {
                g.sparse_index.add(slot as u32, sp.as_ref());
            }
            g.meta_index.add(meta.clone());
            g.documents.push(doc);
            g.metadatas.push(meta);
            g.sparse_vectors.push(sp);
            g.deleted_mask.push(false);
        }

        if !g.bm25_index.is_compiled() {
            g.bm25_index.compile();
        }
        g.index_dirty = true;
        Ok(())
    }

    pub fn upsert(
        &self,
        id: impl Into<String>,
        vector: &[f32],
        document: Option<String>,
        metadata: Option<Metadata>,
        sparse: Option<SparseVector>,
    ) -> Result<()> {
        let id = id.into();
        let mut g = self.inner.write().unwrap();
        validate_vector(vector, g.dim())?;
        if let Some(&slot) = g.id_to_idx.get(&id) {
            if let Some(ref wal) = g.wal {
                wal.append_upsert(
                    g.epoch,
                    &id,
                    vector,
                    document.as_deref(),
                    metadata.as_ref(),
                    sparse.as_ref(),
                )?;
            }
            g.overwrite_raw_vector(slot, vector);
            g.documents[slot] = document.clone();
            g.metadatas[slot] = metadata.clone();
            g.sparse_vectors[slot] = sparse.clone();
            g.meta_index.update(slot, metadata);
            g.bm25_index.update_document(slot as u32, document.as_deref());
            g.sparse_index.update(slot as u32, sparse.as_ref());
            if let Some(ref mut hnsw) = g.hnsw_index {
                hnsw.add_point(slot as u32, vector)?;
            } else if g.config.index_type != IndexType::Flat {
                g.index_dirty = true;
            }
            return Ok(());
        }
        drop(g);
        self.add(id, vector, document, metadata, sparse)
    }

    /// O(deleted) Tombstone deletion with CRC32 WAL persistence (no full file rewrite).
    pub fn delete(&self, ids: &[&str]) -> Result<usize> {
        if ids.is_empty() {
            return Ok(0);
        }
        let mut g = self.inner.write().unwrap();
        let mut deleted_ids = Vec::new();
        let mut deleted_slots = Vec::new();
        for &id in ids {
            if let Some(slot) = g.id_to_idx.remove(id) {
                if !g.deleted_mask[slot] {
                    g.deleted_mask[slot] = true;
                    g.deleted_count += 1;
                    g.meta_index.remove(slot);
                    g.bm25_index.remove_document(slot as u32);
                    g.sparse_index.remove(slot as u32);
                    if let Some(ref mut hnsw) = g.hnsw_index {
                        hnsw.mark_deleted(slot as u32);
                    }
                    deleted_ids.push(id.to_owned());
                    deleted_slots.push(slot as u32);
                }
            }
        }
        if !deleted_ids.is_empty() {
            if let Some(ref wal) = g.wal {
                wal.append_delete(g.epoch, &deleted_ids, &deleted_slots)?;
            }
        }
        Ok(deleted_ids.len())
    }

    pub fn delete_where(&self, filter: &Filter) -> Result<usize> {
        let ids_to_delete: Vec<String> = {
            let mut g = self.inner.write().unwrap();
            let slots = g.meta_index.query_slots(filter);
            slots
                .into_iter()
                .filter(|&s| s < g.ids.len() && !g.deleted_mask[s])
                .map(|s| g.ids[s].clone())
                .collect()
        };
        let refs: Vec<&str> = ids_to_delete.iter().map(|s| s.as_str()).collect();
        self.delete(&refs)
    }

    pub fn get(&self, ids: &[&str]) -> Result<Vec<StoredItem>> {
        let g = self.inner.read().unwrap();
        let mut out = Vec::new();
        for &id in ids {
            if let Some(&slot) = g.id_to_idx.get(id) {
                if !g.deleted_mask[slot] {
                    out.push(StoredItem {
                        id: g.ids[slot].clone(),
                        vector: g.get_row_f32(slot),
                        document: g.documents[slot].clone(),
                        metadata: g.metadatas[slot].clone(),
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn compact(&self) -> Result<usize> {
        self.inner.write().unwrap().compact()
    }

    pub fn rebuild_index(&self) -> Result<()> {
        let mut g = self.inner.write().unwrap();
        g.epoch += 1;
        g.rebuild_index()
    }

    pub fn save(&self) -> Result<()> {
        self.inner.write().unwrap().save()
    }

    pub fn compile_bm25(&self) {
        self.inner.write().unwrap().ensure_bm25_compiled();
    }

    /// Unfiltered dense vector search.
    pub fn search(&self, query: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        self.search_with_filter(query, limit, None)
    }

    /// Dense vector search with optional inverted-index metadata filter.
    pub fn search_with_filter(
        &self,
        query: &[f32],
        limit: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        if let Some(f) = filter {
            let mut g = self.inner.write().unwrap();
            g.meta_index.query_slots(f);
            drop(g);
        }
        let g = self.inner.read().unwrap();
        let pairs = g.search_candidates_readonly(query, limit, filter)?;
        Ok(g.materialize_results(pairs, true))
    }

    /// GIL-free multi-threaded parallel batch search using `std::thread::scope`.
    pub fn batch_search(
        &self,
        queries: &[&[f32]],
        limit: usize,
        filter: Option<&Filter>,
        num_threads: usize,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(f) = filter {
            let mut g = self.inner.write().unwrap();
            g.meta_index.query_slots(f);
            drop(g);
        }
        let g = self.inner.read().unwrap();
        let threads = num_threads.max(1).min(queries.len());
        if threads == 1 {
            let mut out = Vec::with_capacity(queries.len());
            for q in queries {
                let pairs = g.search_candidates_readonly(q, limit, filter)?;
                out.push(g.materialize_results(pairs, true));
            }
            return Ok(out);
        }

        let mut results: Vec<Result<Vec<SearchResult>>> =
            (0..queries.len()).map(|_| Ok(Vec::new())).collect();
        let chunk_size = (queries.len() + threads - 1) / threads;
        let inner_ref: &CollectionInner = &g;
        std::thread::scope(|s| {
            for (ti, out_chunk) in results.chunks_mut(chunk_size).enumerate() {
                let start = ti * chunk_size;
                let end = (start + out_chunk.len()).min(queries.len());
                let q_slice = &queries[start..end];
                s.spawn(move || {
                    for (slot, q) in out_chunk.iter_mut().zip(q_slice.iter()) {
                        *slot = inner_ref
                            .search_candidates_readonly(q, limit, filter)
                            .map(|p| inner_ref.materialize_results(p, true));
                    }
                });
            }
        });
        results.into_iter().collect()
    }

    /// Turkish/Unicode Okapi BM25 text search.
    pub fn bm25_search(
        &self,
        query_text: &str,
        limit: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        {
            let mut g = self.inner.write().unwrap();
            g.ensure_bm25_compiled();
            if let Some(f) = filter {
                g.meta_index.query_slots(f);
            }
        }
        let g = self.inner.read().unwrap();
        let allowed = g.allowed_set_from_filter(filter);
        let del_opt = if g.deleted_count > 0 {
            Some(g.deleted_mask.as_slice())
        } else {
            None
        };
        let hits = g
            .bm25_index
            .search(query_text, limit, del_opt, allowed.as_ref());
        Ok(g.materialize_results(hits, false))
    }

    /// Sparse embedding dot-product search.
    pub fn sparse_search(
        &self,
        query_sparse: &SparseVector,
        limit: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        if let Some(f) = filter {
            let mut g = self.inner.write().unwrap();
            g.meta_index.query_slots(f);
        }
        let g = self.inner.read().unwrap();
        let allowed = g.allowed_set_from_filter(filter);
        let del_opt = if g.deleted_count > 0 {
            Some(g.deleted_mask.as_slice())
        } else {
            None
        };
        let hits = g
            .sparse_index
            .search(query_sparse, limit, del_opt, allowed.as_ref());
        Ok(g.materialize_results(hits, false))
    }

    /// Hybrid Search combining Dense Vector + Okapi BM25 + Sparse Vector via RRF, Min-Max, or Z-Score.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_search(
        &self,
        query_vector: Option<&[f32]>,
        query_text: Option<&str>,
        query_sparse: Option<&SparseVector>,
        limit: usize,
        alpha: f32,
        beta: f32,
        fusion: FusionMethod,
        filter: Option<&Filter>,
    ) -> Result<Vec<SearchResult>> {
        if query_text.is_some() || filter.is_some() {
            let mut g = self.inner.write().unwrap();
            if query_text.is_some() {
                g.ensure_bm25_compiled();
            }
            if let Some(f) = filter {
                g.meta_index.query_slots(f);
            }
        }
        let g = self.inner.read().unwrap();
        g.hybrid_search_readonly(
            query_vector,
            query_text,
            query_sparse,
            limit,
            alpha,
            beta,
            fusion,
            filter,
        )
    }

    /// Parallel batch Hybrid Search using `std::thread::scope`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_hybrid_search(
        &self,
        queries: &[(Option<&[f32]>, Option<&str>)],
        limit: usize,
        alpha: f32,
        beta: f32,
        fusion: FusionMethod,
        num_threads: usize,
    ) -> Result<Vec<Vec<SearchResult>>> {
        if queries.is_empty() {
            return Ok(Vec::new());
        }
        self.compile_bm25();
        let g = self.inner.read().unwrap();
        let threads = num_threads.max(1).min(queries.len());
        if threads == 1 {
            return queries
                .iter()
                .map(|&(qv, qt)| {
                    g.hybrid_search_readonly(qv, qt, None, limit, alpha, beta, fusion, None)
                })
                .collect();
        }
        let mut results: Vec<Result<Vec<SearchResult>>> =
            (0..queries.len()).map(|_| Ok(Vec::new())).collect();
        let chunk_size = (queries.len() + threads - 1) / threads;
        let inner_ref: &CollectionInner = &g;
        std::thread::scope(|s| {
            for (ti, out_chunk) in results.chunks_mut(chunk_size).enumerate() {
                let start = ti * chunk_size;
                let end = (start + out_chunk.len()).min(queries.len());
                let q_slice = &queries[start..end];
                s.spawn(move || {
                    for (slot, &(qv, qt)) in out_chunk.iter_mut().zip(q_slice.iter()) {
                        *slot = inner_ref.hybrid_search_readonly(
                            qv, qt, None, limit, alpha, beta, fusion, None,
                        );
                    }
                });
            }
        });
        results.into_iter().collect()
    }

    /// Low-level helper returning raw `(slot_idx, distance)` tuples for benchmarking.
    pub fn search_raw_slots(&self, query: &[f32], limit: usize) -> Result<Vec<(usize, f32)>> {
        self.inner.read().unwrap().search_candidates_readonly(query, limit, None)
    }

    /// Low-level helper returning raw `(slot_idx, score)` tuples from hybrid RRF search.
    pub fn hybrid_raw_slots(
        &self,
        query_vector: &[f32],
        query_text: &str,
        limit: usize,
        rrf_k: usize,
    ) -> Result<Vec<(usize, f32)>> {
        let g = self.inner.read().unwrap();
        let fetch_k = (limit * 4).max(50).min(g.ids.len());
        let del_opt = if g.deleted_count > 0 {
            Some(g.deleted_mask.as_slice())
        } else {
            None
        };
        let dense = g.search_candidates_readonly(query_vector, fetch_k, None)?;
        let bm25 = g.bm25_index.search(query_text, fetch_k, del_opt, None);
        let d_ranked: Vec<usize> = dense.into_iter().map(|(s, _)| s).collect();
        let b_ranked: Vec<usize> = bm25.into_iter().map(|(s, _)| s).collect();
        Ok(fuse_rrf(&[d_ranked, b_ranked], &[0.5, 0.5], rrf_k, limit))
    }

    /// Low-level cosine similarity helper between query and raw stored vector (for unit tests).
    pub fn cosine_sim_stored(&self, query: &[f32], id: &str) -> Option<f32> {
        let g = self.inner.read().unwrap();
        let &slot = g.id_to_idx.get(id)?;
        let v = g.get_row_f32(slot)?;
        let qn = normalize_vec(query);
        Some(dot_f32(&qn, &v) * g.inv_norms[slot])
    }
}
