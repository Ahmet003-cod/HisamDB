use std::collections::{BTreeMap, HashMap, HashSet};

use crate::types::{Metadata, Value};

/// Metadata filter AST supporting exact, comparison, membership, substring/array,
/// existence, nested dot-paths, and boolean combinators.
#[derive(Debug, Clone)]
pub enum Filter {
    Eq(String, Value),
    Ne(String, Value),
    Gt(String, Value),
    Gte(String, Value),
    Lt(String, Value),
    Lte(String, Value),
    In(String, Vec<Value>),
    NotIn(String, Vec<Value>),
    Contains(String, Value),
    Exists(String, bool),
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    pub fn eq(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Eq(field.into(), value.into())
    }
    pub fn ne(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Ne(field.into(), value.into())
    }
    pub fn gt(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Gt(field.into(), value.into())
    }
    pub fn gte(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Gte(field.into(), value.into())
    }
    pub fn lt(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Lt(field.into(), value.into())
    }
    pub fn lte(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Lte(field.into(), value.into())
    }
    pub fn is_in(field: impl Into<String>, values: Vec<Value>) -> Self {
        Filter::In(field.into(), values)
    }
    pub fn not_in(field: impl Into<String>, values: Vec<Value>) -> Self {
        Filter::NotIn(field.into(), values)
    }
    pub fn contains(field: impl Into<String>, value: impl Into<Value>) -> Self {
        Filter::Contains(field.into(), value.into())
    }
    pub fn exists(field: impl Into<String>, flag: bool) -> Self {
        Filter::Exists(field.into(), flag)
    }
    pub fn and(filters: Vec<Filter>) -> Self {
        Filter::And(filters)
    }
    pub fn or(filters: Vec<Filter>) -> Self {
        Filter::Or(filters)
    }
    pub fn not(filter: Filter) -> Self {
        Filter::Not(Box::new(filter))
    }
}

/// Type-tagged canonical hash key preventing `Bool(true)` colliding with `Int(1)`,
/// while preserving `Int(10) == Float(10.0)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum CanonicalKey {
    Null,
    Bool(bool),
    Num(u64),
    Str(String),
}

fn canonical_key(v: &Value) -> Option<CanonicalKey> {
    match v {
        Value::Null => Some(CanonicalKey::Null),
        Value::Bool(b) => Some(CanonicalKey::Bool(*b)),
        Value::Int(i) => {
            let f = *i as f64;
            let norm = if f == 0.0 { 0.0f64 } else { f };
            Some(CanonicalKey::Num(norm.to_bits()))
        }
        Value::Float(f) if f.is_finite() => {
            let norm = if *f == 0.0 { 0.0f64 } else { *f };
            Some(CanonicalKey::Num(norm.to_bits()))
        }
        Value::String(s) => Some(CanonicalKey::Str(s.clone())),
        _ => None,
    }
}

fn flatten_metadata<'a>(meta: &'a Metadata, prefix: &str, out: &mut Vec<(String, &'a Value)>) {
    for (k, v) in meta {
        let path = if prefix.is_empty() {
            k.clone()
        } else {
            format!("{prefix}.{k}")
        };
        if let Value::Object(map) = v {
            out.push((path.clone(), v));
            flatten_metadata(map, &path, out);
        } else {
            out.push((path, v));
        }
    }
}

pub fn resolve_field<'a>(meta: Option<&'a Metadata>, field: &str) -> Option<&'a Value> {
    let m = meta?;
    if let Some(v) = m.get(field) {
        return Some(v);
    }
    if field.contains('.') {
        let mut parts = field.split('.');
        let first = parts.next()?;
        let mut cur = m.get(first)?;
        for part in parts {
            match cur {
                Value::Object(map) => cur = map.get(part)?,
                _ => return None,
            }
        }
        return Some(cur);
    }
    None
}

fn safe_compare(val: &Value, target: &Value, op: &str) -> bool {
    if matches!(val, Value::Null) || matches!(target, Value::Null) {
        return false;
    }
    if let (Some(a), Some(b)) = (val.as_f64(), target.as_f64()) {
        return match op {
            "gt" => a > b,
            "gte" => a >= b,
            "lt" => a < b,
            "lte" => a <= b,
            _ => false,
        };
    }
    if let (Value::String(a), Value::String(b)) = (val, target) {
        return match op {
            "gt" => a > b,
            "gte" => a >= b,
            "lt" => a < b,
            "lte" => a <= b,
            _ => false,
        };
    }
    false
}

/// Evaluate `filter` directly against a single optional metadata map.
pub fn matches_filter(meta: Option<&Metadata>, filter: &Filter) -> bool {
    match filter {
        Filter::And(subs) => subs.iter().all(|s| matches_filter(meta, s)),
        Filter::Or(subs) => subs.iter().any(|s| matches_filter(meta, s)),
        Filter::Not(sub) => {
            if meta.is_none() {
                false
            } else {
                !matches_filter(meta, sub)
            }
        }
        Filter::Exists(field, expected) => {
            let present = resolve_field(meta, field)
                .map(|v| !matches!(v, Value::Null))
                .unwrap_or(false);
            present == *expected
        }
        Filter::Eq(field, target) => resolve_field(meta, field)
            .map(|v| v.safe_eq(target))
            .unwrap_or(false),
        Filter::Ne(field, target) => match meta {
            None => false,
            Some(_) => resolve_field(meta, field)
                .map(|v| !v.safe_eq(target))
                .unwrap_or(true),
        },
        Filter::Gt(field, target) => resolve_field(meta, field)
            .map(|v| safe_compare(v, target, "gt"))
            .unwrap_or(false),
        Filter::Gte(field, target) => resolve_field(meta, field)
            .map(|v| safe_compare(v, target, "gte"))
            .unwrap_or(false),
        Filter::Lt(field, target) => resolve_field(meta, field)
            .map(|v| safe_compare(v, target, "lt"))
            .unwrap_or(false),
        Filter::Lte(field, target) => resolve_field(meta, field)
            .map(|v| safe_compare(v, target, "lte"))
            .unwrap_or(false),
        Filter::In(field, targets) => resolve_field(meta, field)
            .map(|v| targets.iter().any(|t| v.safe_eq(t)))
            .unwrap_or(false),
        Filter::NotIn(field, targets) => match meta {
            None => false,
            Some(_) => resolve_field(meta, field)
                .map(|v| !targets.iter().any(|t| v.safe_eq(t)))
                .unwrap_or(true),
        },
        Filter::Contains(field, target) => match resolve_field(meta, field) {
            Some(Value::String(s)) => target
                .as_str()
                .map(|needle| s.contains(needle))
                .unwrap_or(false),
            Some(Value::Array(arr)) => arr.iter().any(|el| el.safe_eq(target)),
            _ => false,
        },
    }
}

/// Inverted metadata index with fast O(1) equality buckets, list membership index,
/// and cached numeric columns for fast range queries.
#[derive(Debug, Default, Clone)]
pub struct MetadataIndex {
    size: usize,
    metadatas: Vec<Option<Metadata>>,
    eq_index: HashMap<String, HashMap<CanonicalKey, HashSet<usize>>>,
    list_index: HashMap<String, HashMap<CanonicalKey, HashSet<usize>>>,
    field_present: HashMap<String, HashSet<usize>>,
    null_meta: HashSet<usize>,
    deleted_slots: HashSet<usize>,
    numeric_cache: HashMap<String, (Vec<f64>, Vec<bool>)>,
}

impl MetadataIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.size = 0;
        self.metadatas.clear();
        self.eq_index.clear();
        self.list_index.clear();
        self.field_present.clear();
        self.null_meta.clear();
        self.deleted_slots.clear();
        self.numeric_cache.clear();
    }

    fn index_row(&mut self, idx: usize, meta: Option<&Metadata>) {
        let Some(m) = meta else {
            self.null_meta.insert(idx);
            return;
        };
        self.null_meta.remove(&idx);
        let mut flat = Vec::new();
        flatten_metadata(m, "", &mut flat);
        for (field, val) in flat {
            if !matches!(val, Value::Null) {
                self.field_present.entry(field.clone()).or_default().insert(idx);
            }
            if let Some(ck) = canonical_key(val) {
                self.eq_index
                    .entry(field)
                    .or_default()
                    .entry(ck)
                    .or_default()
                    .insert(idx);
            } else if let Value::Array(arr) = val {
                let buckets = self.list_index.entry(field).or_default();
                for elem in arr {
                    if let Some(eck) = canonical_key(elem) {
                        buckets.entry(eck).or_default().insert(idx);
                    }
                }
            }
        }
    }

    fn deindex_row(&mut self, idx: usize, old_meta: Option<&Metadata>) {
        let Some(m) = old_meta else {
            self.null_meta.remove(&idx);
            return;
        };
        let mut flat = Vec::new();
        flatten_metadata(m, "", &mut flat);
        for (field, val) in flat {
            self.numeric_cache.remove(&field);
            if !matches!(val, Value::Null) {
                if let Some(pres) = self.field_present.get_mut(&field) {
                    pres.remove(&idx);
                }
            }
            if let Some(ck) = canonical_key(val) {
                if let Some(buckets) = self.eq_index.get_mut(&field) {
                    let empty = if let Some(b) = buckets.get_mut(&ck) {
                        b.remove(&idx);
                        b.is_empty()
                    } else {
                        false
                    };
                    if empty {
                        buckets.remove(&ck);
                    }
                }
            } else if let Value::Array(arr) = val {
                if let Some(lb) = self.list_index.get_mut(&field) {
                    for elem in arr {
                        if let Some(eck) = canonical_key(elem) {
                            let empty = if let Some(b) = lb.get_mut(&eck) {
                                b.remove(&idx);
                                b.is_empty()
                            } else {
                                false
                            };
                            if empty {
                                lb.remove(&eck);
                            }
                        }
                    }
                }
            }
        }
    }

    pub fn add(&mut self, meta: Option<Metadata>) {
        let idx = self.size;
        self.index_row(idx, meta.as_ref());
        self.metadatas.push(meta);
        self.size += 1;
        self.numeric_cache.clear();
    }

    pub fn update(&mut self, idx: usize, new_meta: Option<Metadata>) {
        if idx >= self.size {
            return;
        }
        let old = self.metadatas[idx].take();
        self.deindex_row(idx, old.as_ref());
        self.deleted_slots.remove(&idx);
        self.index_row(idx, new_meta.as_ref());
        self.metadatas[idx] = new_meta;
        self.numeric_cache.clear();
    }

    pub fn remove(&mut self, idx: usize) {
        if idx < self.size {
            let old = self.metadatas[idx].take();
            self.deindex_row(idx, old.as_ref());
            self.null_meta.remove(&idx);
            self.deleted_slots.insert(idx);
        }
    }

    pub fn rebuild(&mut self, metadatas: &[Option<Metadata>], deleted_mask: &[bool]) {
        self.clear();
        self.metadatas = metadatas.to_vec();
        self.size = metadatas.len();
        for (idx, meta) in metadatas.iter().enumerate() {
            if idx < deleted_mask.len() && deleted_mask[idx] {
                self.deleted_slots.insert(idx);
                continue;
            }
            self.index_row(idx, meta.as_ref());
        }
    }

    fn all_non_null(&self) -> HashSet<usize> {
        let mut s = HashSet::with_capacity(self.size);
        for i in 0..self.size {
            if !self.deleted_slots.contains(&i) && !self.null_meta.contains(&i) {
                s.insert(i);
            }
        }
        s
    }

    fn all_alive(&self) -> HashSet<usize> {
        let mut s = HashSet::with_capacity(self.size);
        for i in 0..self.size {
            if !self.deleted_slots.contains(&i) {
                s.insert(i);
            }
        }
        s
    }

    fn get_numeric_column(&mut self, field: &str) -> &(Vec<f64>, Vec<bool>) {
        if !self.numeric_cache.contains_key(field) {
            let mut vals = vec![0.0f64; self.size];
            let mut valid = vec![false; self.size];
            if let Some(present) = self.field_present.get(field) {
                for &idx in present {
                    if let Some(v) = resolve_field(self.metadatas[idx].as_ref(), field) {
                        if let Some(f) = v.as_f64() {
                            vals[idx] = f;
                            valid[idx] = true;
                        }
                    }
                }
            }
            self.numeric_cache.insert(field.to_owned(), (vals, valid));
        }
        self.numeric_cache.get(field).unwrap()
    }

    fn eval_set(&self, filter: &Filter) -> HashSet<usize> {
        match filter {
            Filter::And(subs) => {
                if subs.is_empty() {
                    return self.all_alive();
                }
                let mut sets: Vec<HashSet<usize>> = subs.iter().map(|s| self.eval_set(s)).collect();
                sets.sort_unstable_by_key(|s| s.len());
                let mut acc = sets.remove(0);
                for other in sets {
                    acc.retain(|x| other.contains(x));
                    if acc.is_empty() {
                        break;
                    }
                }
                acc
            }
            Filter::Or(subs) => {
                let mut acc = HashSet::new();
                for s in subs {
                    acc.extend(self.eval_set(s));
                }
                acc
            }
            Filter::Not(sub) => {
                let excl = self.eval_set(sub);
                let mut base = self.all_non_null();
                base.retain(|x| !excl.contains(x));
                base
            }
            Filter::Eq(field, target) => {
                if let Some(ck) = canonical_key(target) {
                    self.eq_index
                        .get(field)
                        .and_then(|b| b.get(&ck))
                        .cloned()
                        .unwrap_or_default()
                } else {
                    self.all_non_null()
                        .into_iter()
                        .filter(|&i| matches_filter(self.metadatas[i].as_ref(), filter))
                        .collect()
                }
            }
            Filter::Ne(field, target) => {
                let mut base = self.all_non_null();
                if let Some(ck) = canonical_key(target) {
                    if let Some(excl) = self.eq_index.get(field).and_then(|b| b.get(&ck)) {
                        base.retain(|x| !excl.contains(x));
                    }
                    base
                } else {
                    base.retain(|&i| matches_filter(self.metadatas[i].as_ref(), filter));
                    base
                }
            }
            Filter::In(field, targets) => {
                let mut out = HashSet::new();
                let buckets = self.eq_index.get(field);
                let mut unhashable = Vec::new();
                for t in targets {
                    if let Some(ck) = canonical_key(t) {
                        if let Some(b) = buckets.and_then(|m| m.get(&ck)) {
                            out.extend(b.iter().copied());
                        }
                    } else {
                        unhashable.push(t.clone());
                    }
                }
                if !unhashable.is_empty() {
                    let sub_f = Filter::In(field.clone(), unhashable);
                    for i in self.all_non_null() {
                        if matches_filter(self.metadatas[i].as_ref(), &sub_f) {
                            out.insert(i);
                        }
                    }
                }
                out
            }
            Filter::NotIn(field, targets) => {
                let mut base = self.all_non_null();
                let buckets = self.eq_index.get(field);
                for t in targets {
                    if let Some(ck) = canonical_key(t) {
                        if let Some(excl) = buckets.and_then(|m| m.get(&ck)) {
                            base.retain(|x| !excl.contains(x));
                        }
                    } else {
                        base.retain(|&i| {
                            resolve_field(self.metadatas[i].as_ref(), field)
                                .map(|v| !v.safe_eq(t))
                                .unwrap_or(true)
                        });
                    }
                }
                base
            }
            Filter::Gt(field, target)
            | Filter::Gte(field, target)
            | Filter::Lt(field, target)
            | Filter::Lte(field, target) => {
                let op = match filter {
                    Filter::Gt(..) => "gt",
                    Filter::Gte(..) => "gte",
                    Filter::Lt(..) => "lt",
                    _ => "lte",
                };
                if let (Some(tf), Some((vals, valid))) = (target.as_f64(), self.numeric_cache.get(field)) {
                    let mut out = HashSet::new();
                    for i in 0..self.size {
                        if !valid[i] || self.deleted_slots.contains(&i) {
                            continue;
                        }
                        let ok = match op {
                            "gt" => vals[i] > tf,
                            "gte" => vals[i] >= tf,
                            "lt" => vals[i] < tf,
                            _ => vals[i] <= tf,
                        };
                        if ok {
                            out.insert(i);
                        }
                    }
                    out
                } else {
                    let mut out = HashSet::new();
                    if let Some(present) = self.field_present.get(field) {
                        for &i in present {
                            if let Some(v) = resolve_field(self.metadatas[i].as_ref(), field) {
                                if safe_compare(v, target, op) {
                                    out.insert(i);
                                }
                            }
                        }
                    }
                    out
                }
            }
            Filter::Exists(field, flag) => {
                let present = self.field_present.get(field);
                if *flag {
                    present.cloned().unwrap_or_default()
                } else {
                    let mut out = self.all_alive();
                    if let Some(p) = present {
                        out.retain(|x| !p.contains(x));
                    }
                    out
                }
            }
            Filter::Contains(field, target) => {
                let mut out = HashSet::new();
                if let Some(eck) = canonical_key(target) {
                    if let Some(b) = self.list_index.get(field).and_then(|m| m.get(&eck)) {
                        out.extend(b.iter().copied());
                    }
                }
                if let Some(needle) = target.as_str() {
                    if let Some(present) = self.field_present.get(field) {
                        for &i in present {
                            if let Some(Value::String(s)) =
                                resolve_field(self.metadatas[i].as_ref(), field)
                            {
                                if s.contains(needle) {
                                    out.insert(i);
                                }
                            }
                        }
                    }
                }
                out
            }
        }
    }

    fn warm_numeric_caches(&mut self, filter: &Filter) {
        match filter {
            Filter::Gt(f, t) | Filter::Gte(f, t) | Filter::Lt(f, t) | Filter::Lte(f, t) => {
                if t.is_number() {
                    self.get_numeric_column(f);
                }
            }
            Filter::And(subs) | Filter::Or(subs) => {
                for s in subs {
                    self.warm_numeric_caches(s);
                }
            }
            Filter::Not(sub) => self.warm_numeric_caches(sub),
            _ => {}
        }
    }

    /// Query matching slot indices (sorted ascending). Calls `warm_numeric_caches` when needed.
    pub fn query_slots(&mut self, filter: &Filter) -> Vec<usize> {
        self.warm_numeric_caches(filter);
        self.query_slots_readonly(filter)
    }

    /// Read-only filter query usable under a shared `&RwLockReadGuard`.
    pub fn query_slots_readonly(&self, filter: &Filter) -> Vec<usize> {
        let mut v: Vec<usize> = self.eval_set(filter).into_iter().collect();
        v.sort_unstable();
        v
    }

    pub fn query_mask_readonly(&self, filter: &Filter, total_slots: usize) -> Vec<bool> {
        let mut mask = vec![false; total_slots];
        for slot in self.eval_set(filter) {
            if slot < total_slots {
                mask[slot] = true;
            }
        }
        mask
    }

    pub fn indexed_fields(&self) -> usize {
        self.eq_index.len()
    }
}

/// Convenience helper for building `Metadata` in Rust code.
pub fn metadata_from_pairs<const N: usize>(pairs: [(&str, Value); N]) -> Metadata {
    let mut map = BTreeMap::new();
    for (k, v) in pairs {
        map.insert(k.to_owned(), v);
    }
    map
}
