use std::collections::{HashMap, HashSet};

use crate::types::SparseVector;

/// Inverted-index sparse embedding search engine (SPLADE / BGE-M3 / TF-IDF).
#[derive(Debug, Default, Clone)]
pub struct SparseVectorIndex {
    postings: HashMap<String, HashMap<u32, f32>>,
    doc_keys: HashMap<u32, Vec<String>>,
}

impl SparseVectorIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn num_vectors(&self) -> usize {
        self.doc_keys.len()
    }

    pub fn add(&mut self, slot: u32, sparse: Option<&SparseVector>) {
        if self.doc_keys.contains_key(&slot) {
            self.remove(slot);
        }
        let Some(sv) = sparse else {
            return;
        };
        let mut keys = Vec::new();
        for (k, &w) in sv {
            if w == 0.0 || !w.is_finite() {
                continue;
            }
            self.postings.entry(k.clone()).or_default().insert(slot, w);
            keys.push(k.clone());
        }
        if !keys.is_empty() {
            self.doc_keys.insert(slot, keys);
        }
    }

    pub fn update(&mut self, slot: u32, sparse: Option<&SparseVector>) {
        self.remove(slot);
        self.add(slot, sparse);
    }

    pub fn remove(&mut self, slot: u32) {
        let Some(keys) = self.doc_keys.remove(&slot) else {
            return;
        };
        for k in keys {
            let empty = if let Some(bucket) = self.postings.get_mut(&k) {
                bucket.remove(&slot);
                bucket.is_empty()
            } else {
                false
            };
            if empty {
                self.postings.remove(&k);
            }
        }
    }

    pub fn rebuild(&mut self, vectors: &[Option<SparseVector>], deleted_mask: &[bool]) {
        self.postings.clear();
        self.doc_keys.clear();
        for (slot, sv) in vectors.iter().enumerate() {
            if slot < deleted_mask.len() && deleted_mask[slot] {
                continue;
            }
            if let Some(ref map) = sv {
                self.add(slot as u32, Some(map));
            }
        }
    }

    pub fn search(
        &self,
        query: &SparseVector,
        k: usize,
        deleted_mask: Option<&[bool]>,
        allowed_set: Option<&HashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        if k == 0 || query.is_empty() || self.doc_keys.is_empty() {
            return Vec::new();
        }
        let mut scores: HashMap<usize, f32> = HashMap::new();
        for (term, &qw) in query {
            if qw == 0.0 || !qw.is_finite() {
                continue;
            }
            let Some(bucket) = self.postings.get(term) else {
                continue;
            };
            for (&slot, &dw) in bucket {
                let s = slot as usize;
                if let Some(del) = deleted_mask {
                    if s < del.len() && del[s] {
                        continue;
                    }
                }
                if let Some(allow) = allowed_set {
                    if !allow.contains(&s) {
                        continue;
                    }
                }
                *scores.entry(s).or_insert(0.0) += qw * dw;
            }
        }
        let mut ranked: Vec<(usize, f32)> = scores.into_iter().collect();
        if ranked.len() > k {
            ranked.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            ranked.truncate(k);
        }
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked
    }
}
