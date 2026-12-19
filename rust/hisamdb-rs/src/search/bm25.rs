use std::cell::RefCell;
use std::collections::{HashMap, HashSet};

/// Turkish/Unicode-aware lowercasing (`İ -> i`, `I -> ı`, `Ş -> ş`, `Ğ -> ğ`, `Ü -> ü`, `Ö -> ö`, `Ç -> ç`)
/// followed by Unicode alphanumeric tokenization.
pub fn tokenize_text(text: &str) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            match ch {
                'İ' => current.push('i'),
                'I' => current.push('ı'),
                'Ş' => current.push('ş'),
                'Ğ' => current.push('ğ'),
                'Ü' => current.push('ü'),
                'Ö' => current.push('ö'),
                'Ç' => current.push('ç'),
                _ => {
                    for lc in ch.to_lowercase() {
                        current.push(lc);
                    }
                }
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

struct Bm25Scratch {
    scores: Vec<f32>,
    touched: Vec<u32>,
}

impl Bm25Scratch {
    fn new() -> Self {
        Self {
            scores: Vec::new(),
            touched: Vec::with_capacity(256),
        }
    }
}

thread_local! {
    static BM25_SCRATCH: RefCell<Bm25Scratch> = RefCell::new(Bm25Scratch::new());
}

/// Incremental Okapi BM25 inverted index with precompiled contiguous posting weights
/// and sparse-touch thread-local query accumulation (zero full-array clears).
#[derive(Debug, Clone)]
pub struct BM25Index {
    pub k1: f32,
    pub b: f32,
    /// Raw postings: `term -> {slot -> tf}`
    postings: HashMap<String, HashMap<u32, u32>>,
    doc_lengths: HashMap<u32, u32>,
    doc_terms: HashMap<u32, Vec<String>>,
    total_len: usize,
    /// Compiled postings: `term -> Vec<(slot, precomputed_weight)>`
    compiled_postings: HashMap<String, Vec<(u32, f32)>>,
    max_slot: usize,
    compiled: bool,
}

impl BM25Index {
    pub fn new(k1: f32, b: f32) -> Self {
        Self {
            k1,
            b,
            postings: HashMap::new(),
            doc_lengths: HashMap::new(),
            doc_terms: HashMap::new(),
            total_len: 0,
            compiled_postings: HashMap::new(),
            max_slot: 0,
            compiled: true,
        }
    }

    pub fn num_docs(&self) -> usize {
        self.doc_lengths.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.postings.len()
    }

    pub fn add_document(&mut self, slot: u32, text: Option<&str>) {
        if self.doc_lengths.contains_key(&slot) {
            self.remove_document(slot);
        }
        let Some(txt) = text else {
            return;
        };
        let tokens = tokenize_text(txt);
        if tokens.is_empty() {
            return;
        }
        let doc_len = tokens.len() as u32;
        let mut tf_map: HashMap<String, u32> = HashMap::new();
        for tok in tokens {
            *tf_map.entry(tok).or_insert(0) += 1;
        }
        self.doc_lengths.insert(slot, doc_len);
        self.total_len += doc_len as usize;
        let mut terms = Vec::with_capacity(tf_map.len());
        for (term, tf) in tf_map {
            self.postings.entry(term.clone()).or_default().insert(slot, tf);
            terms.push(term);
        }
        self.doc_terms.insert(slot, terms);
        self.compiled = false;
    }

    pub fn update_document(&mut self, slot: u32, text: Option<&str>) {
        self.remove_document(slot);
        self.add_document(slot, text);
    }

    pub fn remove_document(&mut self, slot: u32) {
        let Some(old_len) = self.doc_lengths.remove(&slot) else {
            return;
        };
        self.total_len = self.total_len.saturating_sub(old_len as usize);
        if let Some(terms) = self.doc_terms.remove(&slot) {
            for term in terms {
                let empty = if let Some(bucket) = self.postings.get_mut(&term) {
                    bucket.remove(&slot);
                    bucket.is_empty()
                } else {
                    false
                };
                if empty {
                    self.postings.remove(&term);
                }
            }
        }
        self.compiled = false;
    }

    pub fn rebuild(&mut self, documents: &[Option<String>], deleted_mask: &[bool]) {
        self.postings.clear();
        self.doc_lengths.clear();
        self.doc_terms.clear();
        self.compiled_postings.clear();
        self.total_len = 0;
        self.max_slot = 0;
        self.compiled = false;
        for (slot, doc) in documents.iter().enumerate() {
            if slot < deleted_mask.len() && deleted_mask[slot] {
                continue;
            }
            if let Some(ref text) = doc {
                self.add_document(slot as u32, Some(text.as_str()));
            }
        }
        self.compile();
    }

    /// Precompute query-independent Okapi BM25 term weights `w_{t,d}` into contiguous vectors.
    pub fn compile(&mut self) {
        if self.compiled {
            return;
        }
        self.compiled_postings.clear();
        let n_docs = self.doc_lengths.len();
        if n_docs == 0 {
            self.max_slot = 0;
            self.compiled = true;
            return;
        }
        let max_slot = self.doc_lengths.keys().copied().max().unwrap_or(0) as usize;
        self.max_slot = max_slot;
        let avgdl = (self.total_len as f64) / (n_docs.max(1) as f64);
        let k1 = self.k1 as f64;
        let b = self.b as f64;
        let k1_p1 = k1 + 1.0;

        let mut dl_norm = vec![0.0f32; max_slot + 1];
        for (&slot, &dl) in &self.doc_lengths {
            dl_norm[slot as usize] = (k1 * ((1.0 - b) + (b / avgdl) * (dl as f64))) as f32;
        }

        for (term, pmap) in &self.postings {
            let df = pmap.len();
            if df == 0 {
                continue;
            }
            let idf = (1.0 + ((n_docs as f64) - (df as f64) + 0.5) / ((df as f64) + 0.5)).ln();
            if idf <= 0.0 {
                continue;
            }
            let idf_k1_p1 = (idf * k1_p1) as f32;
            let mut vec = Vec::with_capacity(df);
            for (&slot, &tf) in pmap {
                let tff = tf as f32;
                let w = (idf_k1_p1 * tff) / (tff + dl_norm[slot as usize]);
                vec.push((slot, w));
            }
            self.compiled_postings.insert(term.clone(), vec);
        }
        self.compiled = true;
    }

    pub fn is_compiled(&self) -> bool {
        self.compiled
    }

    /// Execute BM25 search using precompiled weights (lock-free across reader threads).
    pub fn search(
        &self,
        query_text: &str,
        k: usize,
        deleted_mask: Option<&[bool]>,
        allowed_set: Option<&HashSet<usize>>,
    ) -> Vec<(usize, f32)> {
        if k == 0 || self.doc_lengths.is_empty() || query_text.is_empty() {
            return Vec::new();
        }
        let q_tokens = tokenize_text(query_text);
        if q_tokens.is_empty() {
            return Vec::new();
        }
        let mut q_counts: HashMap<String, f32> = HashMap::new();
        for tok in q_tokens {
            *q_counts.entry(tok).or_insert(0.0) += 1.0;
        }

        if self.compiled {
            return BM25_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let needed = self.max_slot + 1;
                if sc.scores.len() < needed {
                    sc.scores.resize(needed, 0.0);
                }
                sc.touched.clear();

                for (term, q_tf) in &q_counts {
                    let Some(entries) = self.compiled_postings.get(term) else {
                        continue;
                    };
                    for &(slot, w) in entries {
                        let s = slot as usize;
                        if sc.scores[s] == 0.0 {
                            sc.touched.push(slot);
                        }
                        sc.scores[s] += w * *q_tf;
                    }
                }

                let mut hits: Vec<(usize, f32)> = Vec::with_capacity(sc.touched.len());
                for i in 0..sc.touched.len() {
                    let s = sc.touched[i] as usize;
                    let score = sc.scores[s];
                    sc.scores[s] = 0.0;
                    if score <= 0.0 {
                        continue;
                    }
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
                    hits.push((s, score));
                }
                sc.touched.clear();

                top_k_max(&mut hits, k);
                hits
            });
        }

        // Uncompiled fallback (exact Okapi BM25 on the fly)
        let n_docs = self.doc_lengths.len() as f64;
        let avgdl = (self.total_len as f64) / n_docs.max(1.0);
        let k1 = self.k1 as f64;
        let b = self.b as f64;
        let mut acc: HashMap<usize, f32> = HashMap::new();
        for (term, q_tf) in &q_counts {
            let Some(pmap) = self.postings.get(term) else {
                continue;
            };
            let df = pmap.len() as f64;
            let idf = (1.0 + (n_docs - df + 0.5) / (df + 0.5)).ln();
            if idf <= 0.0 {
                continue;
            }
            for (&slot, &tf) in pmap {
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
                let dl = *self.doc_lengths.get(&slot).unwrap_or(&1) as f64;
                let tff = tf as f64;
                let w = idf * (tff * (k1 + 1.0)) / (tff + k1 * (1.0 - b + b * dl / avgdl));
                *acc.entry(s).or_insert(0.0) += (w as f32) * *q_tf;
            }
        }
        let mut hits: Vec<(usize, f32)> = acc.into_iter().collect();
        top_k_max(&mut hits, k);
        hits
    }
}

fn top_k_max(hits: &mut Vec<(usize, f32)>, k: usize) {
    if hits.is_empty() || k == 0 {
        hits.clear();
        return;
    }
    if k < hits.len() {
        hits.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(k);
    }
    hits.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}
