use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

use crate::error::{HisamError, Result};
use crate::simd::{dot_f32, l2_sq_f32, normalize_into, prefetch_f32};
use crate::types::Metric;
use crate::util::{atomic_write, crc32, OrdF32, Rng};

const HNSW_MAGIC: &[u8; 8] = b"HDBHNSW1";

/// Thread-local reusable scratch buffers for zero-allocation HNSW search.
struct SearchScratch {
    marks: Vec<u32>,
    epoch: u32,
    candidates: BinaryHeap<Reverse<(OrdF32, u32)>>,
    results: BinaryHeap<(OrdF32, u32)>,
    q_buf: Vec<f32>,
}

impl SearchScratch {
    fn new() -> Self {
        Self {
            marks: Vec::new(),
            epoch: 0,
            candidates: BinaryHeap::with_capacity(256),
            results: BinaryHeap::with_capacity(256),
            q_buf: Vec::new(),
        }
    }

    #[inline]
    fn reset_visited(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
        self.candidates.clear();
        self.results.clear();
    }

    #[inline]
    fn visit(&mut self, node: usize) -> bool {
        let m = unsafe { self.marks.get_unchecked_mut(node) };
        if *m == self.epoch {
            return false;
        }
        *m = self.epoch;
        true
    }
}

thread_local! {
    static HNSW_SCRATCH: RefCell<SearchScratch> = RefCell::new(SearchScratch::new());
}

/// Pure-Rust multi-layer HNSW (Hierarchical Navigable Small World) graph index.
///
/// Zero C++ dependencies, AVX2+FMA3 distance evaluation, L1 prefetch hints,
/// Malkov & Yashunin heuristic neighbor selection, tombstone deletion, and
/// CRC32-verified binary persistence.
#[derive(Debug, Clone)]
pub struct HNSWIndex {
    pub dimension: usize,
    pub metric: Metric,
    pub m: usize,
    pub m0: usize,
    pub ef_construction: usize,
    pub ef_search: usize,
    ml: f64,
    rng: Rng,
    /// Flat row-major vectors `(num_nodes, dim)` (unit-normalized when `metric == Cosine`).
    vectors: Vec<f32>,
    /// Flat fixed-stride layer-0 adjacency list `(num_nodes * m0)`.
    layer0: Vec<u32>,
    layer0_len: Vec<u16>,
    /// Upper layers per node: `upper_links[node]` has length `levels[node]` (level 1..=L).
    upper_links: Vec<Vec<Vec<u32>>>,
    levels: Vec<u8>,
    slot_ids: Vec<u32>,
    slot_to_node: HashMap<u32, u32>,
    deleted: Vec<u8>,
    deleted_count: usize,
    entry_point: Option<u32>,
    max_level: usize,
}

impl HNSWIndex {
    pub fn new(
        dimension: usize,
        metric: Metric,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        seed: u64,
    ) -> Result<Self> {
        if dimension == 0 {
            return Err(HisamError::InvalidConfig("dimension must be > 0".into()));
        }
        let m = m.max(4);
        let m0 = m * 2;
        let ml = 1.0 / (m as f64).ln();
        Ok(Self {
            dimension,
            metric,
            m,
            m0,
            ef_construction: ef_construction.max(m),
            ef_search: ef_search.max(1),
            ml,
            rng: Rng::seed_from_u64(seed),
            vectors: Vec::new(),
            layer0: Vec::new(),
            layer0_len: Vec::new(),
            upper_links: Vec::new(),
            levels: Vec::new(),
            slot_ids: Vec::new(),
            slot_to_node: HashMap::new(),
            deleted: Vec::new(),
            deleted_count: 0,
            entry_point: None,
            max_level: 0,
        })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slot_ids.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slot_ids.is_empty()
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.slot_ids.len().saturating_sub(self.deleted_count)
    }

    #[inline]
    pub fn deleted_count(&self) -> usize {
        self.deleted_count
    }

    pub fn reserve(&mut self, additional: usize) {
        self.vectors.reserve(additional * self.dimension);
        self.layer0.reserve(additional * self.m0);
        self.layer0_len.reserve(additional);
        self.upper_links.reserve(additional);
        self.levels.reserve(additional);
        self.slot_ids.reserve(additional);
        self.slot_to_node.reserve(additional);
        self.deleted.reserve(additional);
    }

    #[inline]
    fn node_vec(&self, node: u32) -> &[f32] {
        let s = (node as usize) * self.dimension;
        unsafe { self.vectors.get_unchecked(s..s + self.dimension) }
    }

    #[inline]
    fn dist_vecs(&self, a: &[f32], b: &[f32]) -> f32 {
        match self.metric {
            // Vectors in HNSW are pre-normalized for Cosine
            Metric::Cosine => (1.0 - dot_f32(a, b)).max(0.0),
            Metric::DotProduct => -dot_f32(a, b),
            Metric::Euclidean => l2_sq_f32(a, b),
        }
    }

    #[inline]
    fn dist_nodes(&self, a: u32, b: u32) -> f32 {
        self.dist_vecs(self.node_vec(a), self.node_vec(b))
    }

    #[inline]
    fn finish_distance(&self, internal_d: f32) -> f32 {
        match self.metric {
            Metric::Euclidean => internal_d.max(0.0).sqrt(),
            _ => internal_d,
        }
    }

    #[inline]
    fn sample_level(&mut self) -> usize {
        let r = self.rng.gen_f64().max(1e-15);
        ((-r.ln()) * self.ml).floor() as usize
    }

    #[inline]
    fn neighbors(&self, node: u32, level: usize) -> &[u32] {
        if level == 0 {
            let n = node as usize;
            let len = unsafe { *self.layer0_len.get_unchecked(n) } as usize;
            let base = n * self.m0;
            unsafe { self.layer0.get_unchecked(base..base + len) }
        } else {
            &self.upper_links[node as usize][level - 1]
        }
    }

    #[inline]
    fn set_neighbors(&mut self, node: u32, level: usize, nbrs: &[u32]) {
        if level == 0 {
            let n = node as usize;
            let max_l = self.m0;
            let copy_n = nbrs.len().min(max_l);
            let base = n * max_l;
            self.layer0[base..base + copy_n].copy_from_slice(&nbrs[..copy_n]);
            self.layer0_len[n] = copy_n as u16;
        } else {
            let max_l = self.m;
            let slot = &mut self.upper_links[node as usize][level - 1];
            slot.clear();
            slot.extend_from_slice(&nbrs[..nbrs.len().min(max_l)]);
        }
    }

    /// Greedy descent through upper layers to find a closer entry point.
    #[inline]
    fn greedy_search_upper(&self, q: &[f32], mut curr: u32, mut curr_d: f32, level: usize) -> (u32, f32) {
        loop {
            let mut changed = false;
            let nbrs = self.neighbors(curr, level);
            for &nb in nbrs {
                let d = self.dist_vecs(q, self.node_vec(nb));
                if d < curr_d {
                    curr_d = d;
                    curr = nb;
                    changed = true;
                }
            }
            if !changed {
                return (curr, curr_d);
            }
        }
    }

    /// Beam search on `level` returning candidates sorted ascending by distance.
    fn search_layer_scratch(
        &self,
        q: &[f32],
        entry: u32,
        entry_d: f32,
        ef: usize,
        level: usize,
        scratch: &mut SearchScratch,
        filter_deleted: bool,
        allowed_mask: Option<&[bool]>,
    ) -> Vec<(f32, u32)> {
        let n_nodes = self.slot_ids.len();
        scratch.reset_visited(n_nodes);
        scratch.visit(entry as usize);
        scratch.candidates.push(Reverse((OrdF32(entry_d), entry)));

        let entry_valid = (!filter_deleted || self.deleted[entry as usize] == 0)
            && allowed_mask
                .map(|m| {
                    let s = self.slot_ids[entry as usize] as usize;
                    s < m.len() && m[s]
                })
                .unwrap_or(true);

        if entry_valid {
            scratch.results.push((OrdF32(entry_d), entry));
        }

        while let Some(Reverse((OrdF32(cand_d), cand))) = scratch.candidates.pop() {
            if scratch.results.len() >= ef {
                if let Some(&(OrdF32(worst_d), _)) = scratch.results.peek() {
                    if cand_d > worst_d {
                        break;
                    }
                }
            }

            let nbrs = self.neighbors(cand, level);
            let nbr_len = nbrs.len();
            for i in 0..nbr_len {
                let nb = unsafe { *nbrs.get_unchecked(i) };
                if !scratch.visit(nb as usize) {
                    continue;
                }
                if i + 2 < nbr_len {
                    let pf = unsafe { *nbrs.get_unchecked(i + 2) } as usize;
                    prefetch_f32(unsafe { self.vectors.as_ptr().add(pf * self.dimension) });
                }
                let d = self.dist_vecs(q, self.node_vec(nb));
                let worst_d = if scratch.results.len() >= ef {
                    scratch.results.peek().map(|x| x.0 .0).unwrap_or(f32::INFINITY)
                } else {
                    f32::INFINITY
                };
                if d < worst_d || scratch.results.len() < ef {
                    scratch.candidates.push(Reverse((OrdF32(d), nb)));
                    let valid = (!filter_deleted || unsafe { *self.deleted.get_unchecked(nb as usize) } == 0)
                        && allowed_mask
                            .map(|m| {
                                let s = unsafe { *self.slot_ids.get_unchecked(nb as usize) } as usize;
                                s < m.len() && m[s]
                            })
                            .unwrap_or(true);
                    if valid {
                        scratch.results.push((OrdF32(d), nb));
                        if scratch.results.len() > ef {
                            scratch.results.pop();
                        }
                    }
                }
            }
        }

        let mut out: Vec<(f32, u32)> = scratch
            .results
            .drain()
            .map(|(OrdF32(d), id)| (d, id))
            .collect();
        out.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        out
    }

    /// Malkov & Yashunin Algorithm 4 heuristic neighbor selection (`keep_pruned_connections = true`).
    fn select_neighbors_heuristic(
        &self,
        candidates: &[(f32, u32)],
        max_m: usize,
    ) -> Vec<u32> {
        if candidates.len() <= max_m {
            return candidates.iter().map(|&(_, id)| id).collect();
        }
        let mut selected: Vec<u32> = Vec::with_capacity(max_m);
        let mut discarded: Vec<u32> = Vec::with_capacity(candidates.len());

        for &(dist_to_q, cand_id) in candidates {
            if selected.len() >= max_m {
                break;
            }
            let cand_vec = self.node_vec(cand_id);
            let mut good = true;
            for &sel_id in &selected {
                if self.dist_vecs(cand_vec, self.node_vec(sel_id)) < dist_to_q {
                    good = false;
                    break;
                }
            }
            if good {
                selected.push(cand_id);
            } else {
                discarded.push(cand_id);
            }
        }

        for id in discarded {
            if selected.len() >= max_m {
                break;
            }
            selected.push(id);
        }
        selected
    }

    /// Add a single vector mapped to external `slot_id`.
    pub fn add_point(&mut self, slot_id: u32, vector: &[f32]) -> Result<()> {
        if vector.len() != self.dimension {
            return Err(HisamError::DimensionMismatch {
                expected: self.dimension,
                got: vector.len(),
            });
        }
        if let Some(&old_node) = self.slot_to_node.get(&slot_id) {
            if self.deleted[old_node as usize] == 0 {
                self.deleted[old_node as usize] = 1;
                self.deleted_count += 1;
            }
        }

        let new_node = self.slot_ids.len() as u32;
        let level = self.sample_level();

        // Store vector (normalized for Cosine)
        let old_len = self.vectors.len();
        self.vectors.resize(old_len + self.dimension, 0.0);
        if self.metric == Metric::Cosine {
            normalize_into(vector, &mut self.vectors[old_len..old_len + self.dimension]);
        } else {
            self.vectors[old_len..old_len + self.dimension].copy_from_slice(vector);
        }

        self.layer0.resize(self.layer0.len() + self.m0, 0);
        self.layer0_len.push(0);
        self.upper_links
            .push((0..level).map(|_| Vec::with_capacity(self.m)).collect());
        self.levels.push(level.min(255) as u8);
        self.slot_ids.push(slot_id);
        self.slot_to_node.insert(slot_id, new_node);
        self.deleted.push(0);

        let Some(mut ep) = self.entry_point else {
            self.entry_point = Some(new_node);
            self.max_level = level;
            return Ok(());
        };

        let dim = self.dimension;
        let q_copy: Vec<f32> = self.vectors[old_len..old_len + dim].to_vec();
        let mut curr_d = self.dist_vecs(&q_copy, self.node_vec(ep));
        let top_level = self.max_level;

        // 1. Greedy descent above `level`
        if top_level > level {
            for lc in (level + 1..=top_level).rev() {
                let (next_ep, next_d) = self.greedy_search_upper(&q_copy, ep, curr_d, lc);
                ep = next_ep;
                curr_d = next_d;
            }
        }

        // 2. Connect bidirectionally on layers `min(level, top_level)..=0`
        let connect_top = level.min(top_level);
        let ef_c = self.ef_construction;
        let m = self.m;
        let m0 = self.m0;

        for lc in (0..=connect_top).rev() {
            let max_conn = if lc == 0 { m0 } else { m };
            let cands = HNSW_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                self.search_layer_scratch(&q_copy, ep, curr_d, ef_c, lc, &mut sc, false, None)
            });
            if let Some(&(best_d, best_id)) = cands.first() {
                ep = best_id;
                curr_d = best_d;
            }

            let selected = self.select_neighbors_heuristic(&cands, max_conn);
            self.set_neighbors(new_node, lc, &selected);

            // Reverse edges + pruning when neighbor exceeds capacity
            for &nb in &selected {
                let needs_prune = self.neighbors(nb, lc).len() >= max_conn;
                if !needs_prune {
                    if lc == 0 {
                        let n_i = nb as usize;
                        let cur_l = self.layer0_len[n_i] as usize;
                        if !self.layer0[n_i * m0..n_i * m0 + cur_l].contains(&new_node) {
                            self.layer0[n_i * m0 + cur_l] = new_node;
                            self.layer0_len[n_i] = (cur_l + 1) as u16;
                        }
                    } else {
                        let list = &mut self.upper_links[nb as usize][lc - 1];
                        if !list.contains(&new_node) {
                            list.push(new_node);
                        }
                    }
                } else {
                    let existing = self.neighbors(nb, lc);
                    if existing.contains(&new_node) {
                        continue;
                    }
                    let mut nb_cands: Vec<(f32, u32)> = Vec::with_capacity(existing.len() + 1);
                    for &e_id in existing {
                        nb_cands.push((self.dist_nodes(nb, e_id), e_id));
                    }
                    nb_cands.push((self.dist_nodes(nb, new_node), new_node));
                    nb_cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                    let pruned = self.select_neighbors_heuristic(&nb_cands, max_conn);
                    self.set_neighbors(nb, lc, &pruned);
                }
            }
        }

        if level > self.max_level {
            self.max_level = level;
            self.entry_point = Some(new_node);
        }
        Ok(())
    }

    /// Add a contiguous batch of vectors `(n, dim)` starting at `start_slot`.
    pub fn add_batch(&mut self, vectors: &[f32], n: usize, start_slot: u32) -> Result<()> {
        let d = self.dimension;
        if vectors.len() < n * d {
            return Err(HisamError::DimensionMismatch {
                expected: n * d,
                got: vectors.len(),
            });
        }
        self.reserve(n);
        for i in 0..n {
            self.add_point(start_slot + i as u32, &vectors[i * d..(i + 1) * d])?;
        }
        Ok(())
    }

    /// Tombstone-delete a slot (keeps graph routing node intact so connectivity never degrades).
    pub fn mark_deleted(&mut self, slot_id: u32) -> bool {
        if let Some(&node) = self.slot_to_node.get(&slot_id) {
            let n = node as usize;
            if self.deleted[n] == 0 {
                self.deleted[n] = 1;
                self.deleted_count += 1;
                return true;
            }
        }
        false
    }

    /// Approximate nearest neighbor search returning top-`k` `(slot_id, distance)`.
    pub fn search(
        &self,
        query: &[f32],
        k: usize,
        ef_override: Option<usize>,
        allowed_mask: Option<&[bool]>,
    ) -> Result<Vec<(usize, f32)>> {
        if query.len() != self.dimension {
            return Err(HisamError::DimensionMismatch {
                expected: self.dimension,
                got: query.len(),
            });
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let Some(mut ep) = self.entry_point else {
            return Ok(Vec::new());
        };
        let ef = ef_override.unwrap_or(self.ef_search).max(k);
        let filter_deleted = self.deleted_count > 0;

        HNSW_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            sc.q_buf.resize(self.dimension, 0.0);
            if self.metric == Metric::Cosine {
                normalize_into(query, &mut sc.q_buf);
            } else {
                sc.q_buf.copy_from_slice(query);
            }
            let q = sc.q_buf.clone();
            let mut curr_d = self.dist_vecs(&q, self.node_vec(ep));
            for lc in (1..=self.max_level).rev() {
                let (next_ep, next_d) = self.greedy_search_upper(&q, ep, curr_d, lc);
                ep = next_ep;
                curr_d = next_d;
            }
            let res = self.search_layer_scratch(
                &q,
                ep,
                curr_d,
                ef,
                0,
                &mut sc,
                filter_deleted,
                allowed_mask,
            );
            Ok(res
                .into_iter()
                .take(k)
                .map(|(d, node)| (self.slot_ids[node as usize] as usize, self.finish_distance(d)))
                .collect())
        })
    }

    pub fn memory_bytes(&self) -> usize {
        let mut total = self.vectors.len() * 4
            + self.layer0.len() * 4
            + self.layer0_len.len() * 2
            + self.levels.len()
            + self.slot_ids.len() * 4
            + self.deleted.len()
            + self.slot_to_node.len() * 16;
        for u in &self.upper_links {
            for lvl in u {
                total += lvl.len() * 4;
            }
        }
        total
    }

    pub fn save(&self, path: &Path, epoch: u64) -> Result<()> {
        let n_nodes = self.slot_ids.len();
        let mut body = Vec::new();
        for &v in &self.vectors {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for &sid in &self.slot_ids {
            body.extend_from_slice(&sid.to_le_bytes());
        }
        body.extend_from_slice(&self.deleted);
        body.extend_from_slice(&self.levels);
        for &l in &self.layer0_len {
            body.extend_from_slice(&l.to_le_bytes());
        }
        for &nb in &self.layer0 {
            body.extend_from_slice(&nb.to_le_bytes());
        }
        // Upper layers for nodes with level > 0
        for (node_i, u) in self.upper_links.iter().enumerate() {
            if u.is_empty() {
                continue;
            }
            body.extend_from_slice(&(node_i as u32).to_le_bytes());
            body.push(u.len() as u8);
            for lvl in u {
                body.extend_from_slice(&(lvl.len() as u16).to_le_bytes());
                for &nb in lvl {
                    body.extend_from_slice(&nb.to_le_bytes());
                }
            }
        }

        let ep_val = self.entry_point.unwrap_or(u32::MAX);
        let body_crc = crc32(&body);
        let mut hdr_prefix = Vec::with_capacity(52);
        hdr_prefix.extend_from_slice(HNSW_MAGIC);
        hdr_prefix.extend_from_slice(&1u16.to_le_bytes());
        hdr_prefix.extend_from_slice(&self.metric.to_u16().to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.m as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.ef_construction as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.ef_search as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.dimension as u32).to_le_bytes());
        hdr_prefix.extend_from_slice(&(n_nodes as u64).to_le_bytes());
        hdr_prefix.extend_from_slice(&epoch.to_le_bytes());
        hdr_prefix.extend_from_slice(&ep_val.to_le_bytes());
        hdr_prefix.extend_from_slice(&(self.max_level as u32).to_le_bytes());
        debug_assert_eq!(hdr_prefix.len(), 52);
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
        if raw.len() < 60 || &raw[0..8] != HNSW_MAGIC {
            return Err(HisamError::DataCorruption("invalid HNSWIndex header".into()));
        }
        let hdr_crc = u32::from_le_bytes(raw[52..56].try_into().unwrap());
        let body_crc = u32::from_le_bytes(raw[56..60].try_into().unwrap());
        if crc32(&raw[0..52]) != hdr_crc {
            return Err(HisamError::DataCorruption(
                "HNSWIndex header CRC32 mismatch".into(),
            ));
        }
        let body = &raw[60..];
        if crc32(body) != body_crc {
            return Err(HisamError::DataCorruption(
                "HNSWIndex body CRC32 mismatch".into(),
            ));
        }

        let metric = Metric::from_u16(u16::from_le_bytes(raw[10..12].try_into().unwrap()))?;
        let m = u32::from_le_bytes(raw[12..16].try_into().unwrap()) as usize;
        let ef_c = u32::from_le_bytes(raw[16..20].try_into().unwrap()) as usize;
        let ef_s = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(raw[24..28].try_into().unwrap()) as usize;
        let n_nodes = u64::from_le_bytes(raw[28..36].try_into().unwrap()) as usize;
        let epoch = u64::from_le_bytes(raw[36..44].try_into().unwrap());
        let ep_val = u32::from_le_bytes(raw[44..48].try_into().unwrap());
        let max_level = u32::from_le_bytes(raw[48..52].try_into().unwrap()) as usize;
        let m0 = m * 2;

        let mut pos = 0usize;
        let check = |pos: usize, len: usize| -> Result<()> {
            if pos + len > body.len() {
                Err(HisamError::DataCorruption("HNSWIndex body truncated".into()))
            } else {
                Ok(())
            }
        };

        let vec_bytes = n_nodes * dim * 4;
        check(pos, vec_bytes)?;
        let vectors: Vec<f32> = body[pos..pos + vec_bytes]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        pos += vec_bytes;

        let sid_bytes = n_nodes * 4;
        check(pos, sid_bytes)?;
        let slot_ids: Vec<u32> = body[pos..pos + sid_bytes]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        pos += sid_bytes;

        check(pos, n_nodes)?;
        let deleted = body[pos..pos + n_nodes].to_vec();
        pos += n_nodes;
        let deleted_count = deleted.iter().filter(|&&d| d != 0).count();

        check(pos, n_nodes)?;
        let levels = body[pos..pos + n_nodes].to_vec();
        pos += n_nodes;

        let l0_len_bytes = n_nodes * 2;
        check(pos, l0_len_bytes)?;
        let layer0_len: Vec<u16> = body[pos..pos + l0_len_bytes]
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect();
        pos += l0_len_bytes;

        let l0_bytes = n_nodes * m0 * 4;
        check(pos, l0_bytes)?;
        let layer0: Vec<u32> = body[pos..pos + l0_bytes]
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        pos += l0_bytes;

        let mut upper_links: Vec<Vec<Vec<u32>>> = vec![Vec::new(); n_nodes];
        while pos < body.len() {
            check(pos, 5)?;
            let node_i = u32::from_le_bytes(body[pos..pos + 4].try_into().unwrap()) as usize;
            let n_lvls = body[pos + 4] as usize;
            pos += 5;
            if node_i >= n_nodes {
                return Err(HisamError::DataCorruption("HNSWIndex upper node out of range".into()));
            }
            let mut lvls = Vec::with_capacity(n_lvls);
            for _ in 0..n_lvls {
                check(pos, 2)?;
                let cnt = u16::from_le_bytes(body[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                check(pos, cnt * 4)?;
                let nbrs: Vec<u32> = body[pos..pos + cnt * 4]
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                pos += cnt * 4;
                lvls.push(nbrs);
            }
            upper_links[node_i] = lvls;
        }

        let mut slot_to_node = HashMap::with_capacity(n_nodes);
        for (ni, &sid) in slot_ids.iter().enumerate() {
            if deleted[ni] == 0 {
                slot_to_node.insert(sid, ni as u32);
            }
        }

        Ok((
            Self {
                dimension: dim,
                metric,
                m,
                m0,
                ef_construction: ef_c,
                ef_search: ef_s,
                ml: 1.0 / (m as f64).ln(),
                rng: Rng::seed_from_u64(42 ^ n_nodes as u64),
                vectors,
                layer0,
                layer0_len,
                upper_links,
                levels,
                slot_ids,
                slot_to_node,
                deleted,
                deleted_count,
                entry_point: if ep_val == u32::MAX { None } else { Some(ep_val) },
                max_level,
            },
            epoch,
        ))
    }
}
