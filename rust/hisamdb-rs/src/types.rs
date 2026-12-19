use std::collections::{BTreeMap, HashMap};

use crate::error::{HisamError, Result};

/// Supported vector similarity/distance metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Metric {
    Euclidean,
    Cosine,
    DotProduct,
}

impl Metric {
    pub fn to_u16(self) -> u16 {
        match self {
            Metric::Euclidean => 0,
            Metric::Cosine => 1,
            Metric::DotProduct => 2,
        }
    }

    pub fn from_u16(code: u16) -> Result<Self> {
        match code {
            0 => Ok(Metric::Euclidean),
            1 => Ok(Metric::Cosine),
            2 => Ok(Metric::DotProduct),
            _ => Err(HisamError::DataCorruption(format!(
                "unknown metric code: {code}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Metric::Euclidean => "euclidean",
            Metric::Cosine => "cosine",
            Metric::DotProduct => "dot_product",
        }
    }

    #[inline]
    pub fn distance_to_similarity(self, dist: f32) -> f32 {
        match self {
            Metric::Cosine => 1.0 - dist,
            Metric::DotProduct => -dist,
            Metric::Euclidean => 1.0 / (1.0 + dist.max(0.0)),
        }
    }
}

/// Vector index engine types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IndexType {
    Flat,
    Ivf,
    IvfPq,
    Hnsw,
    Disk,
}

impl IndexType {
    pub fn to_u16(self) -> u16 {
        match self {
            IndexType::Flat => 0,
            IndexType::Ivf => 1,
            IndexType::IvfPq => 2,
            IndexType::Hnsw => 3,
            IndexType::Disk => 4,
        }
    }

    pub fn from_u16(code: u16) -> Result<Self> {
        match code {
            0 => Ok(IndexType::Flat),
            1 => Ok(IndexType::Ivf),
            2 => Ok(IndexType::IvfPq),
            3 => Ok(IndexType::Hnsw),
            4 => Ok(IndexType::Disk),
            _ => Err(HisamError::DataCorruption(format!(
                "unknown index type code: {code}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            IndexType::Flat => "flat",
            IndexType::Ivf => "ivf",
            IndexType::IvfPq => "ivf_pq",
            IndexType::Hnsw => "hnsw",
            IndexType::Disk => "disk",
        }
    }
}

/// Vector quantization / compression types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantizationType {
    None,
    Float16,
    Int8,
    Binary,
    Pq,
}

impl QuantizationType {
    pub fn to_u16(self) -> u16 {
        match self {
            QuantizationType::None => 0,
            QuantizationType::Float16 => 1,
            QuantizationType::Int8 => 2,
            QuantizationType::Binary => 3,
            QuantizationType::Pq => 4,
        }
    }

    pub fn from_u16(code: u16) -> Result<Self> {
        match code {
            0 => Ok(QuantizationType::None),
            1 => Ok(QuantizationType::Float16),
            2 => Ok(QuantizationType::Int8),
            3 => Ok(QuantizationType::Binary),
            4 => Ok(QuantizationType::Pq),
            _ => Err(HisamError::DataCorruption(format!(
                "unknown quantization code: {code}"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            QuantizationType::None => "none",
            QuantizationType::Float16 => "float16",
            QuantizationType::Int8 => "int8",
            QuantizationType::Binary => "binary",
            QuantizationType::Pq => "pq",
        }
    }
}

/// On-disk/in-memory raw vector storage precision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageDType {
    Float32,
    Float16,
}

impl StorageDType {
    pub fn to_u16(self) -> u16 {
        match self {
            StorageDType::Float32 => 0,
            StorageDType::Float16 => 1,
        }
    }

    pub fn from_u16(code: u16) -> Result<Self> {
        match code {
            0 => Ok(StorageDType::Float32),
            1 => Ok(StorageDType::Float16),
            _ => Err(HisamError::DataCorruption(format!(
                "unknown storage dtype code: {code}"
            ))),
        }
    }
}

/// Write-Ahead Log fsync durability mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WalSyncMode {
    /// OS buffered flush on each write (fast; survives process crash).
    Normal,
    /// `sync_data()` on every write (strict; survives power loss).
    Full,
}

impl WalSyncMode {
    pub fn to_u8(self) -> u8 {
        match self {
            WalSyncMode::Normal => 0,
            WalSyncMode::Full => 1,
        }
    }

    pub fn from_u8(code: u8) -> Result<Self> {
        match code {
            0 => Ok(WalSyncMode::Normal),
            1 => Ok(WalSyncMode::Full),
            _ => Err(HisamError::DataCorruption(format!(
                "unknown WAL sync mode: {code}"
            ))),
        }
    }
}

/// Dynamic metadata value supporting primitives, arrays, and nested objects.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    String(String),
    Array(Vec<Value>),
    Object(BTreeMap<String, Value>),
}

impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) if f.is_finite() => Some(*f),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_))
    }

    /// Type-safe equality matching Python HisamDB semantics:
    /// `Bool` never equals `Int`/`Float`, while `Int(10) == Float(10.0)`.
    pub fn safe_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (Value::Null, Value::Null) => true,
            (Value::Bool(a), Value::Bool(b)) => a == b,
            (Value::Int(a), Value::Int(b)) => a == b,
            (Value::Float(a), Value::Float(b)) => a == b,
            (Value::Int(a), Value::Float(b)) => (*a as f64) == *b,
            (Value::Float(a), Value::Int(b)) => *a == (*b as f64),
            (Value::String(a), Value::String(b)) => a == b,
            (Value::Array(a), Value::Array(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.safe_eq(y))
            }
            (Value::Object(a), Value::Object(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|((ka, va), (kb, vb))| ka == kb && va.safe_eq(vb))
            }
            _ => false,
        }
    }
}

impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}

impl From<i32> for Value {
    fn from(v: i32) -> Self {
        Value::Int(v as i64)
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v)
    }
}

impl From<f32> for Value {
    fn from(v: f32) -> Self {
        Value::Float(v as f64)
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}

impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::String(v.to_owned())
    }
}

impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::String(v)
    }
}

impl From<Vec<Value>> for Value {
    fn from(v: Vec<Value>) -> Self {
        Value::Array(v)
    }
}

pub type Metadata = BTreeMap<String, Value>;
pub type SparseVector = HashMap<String, f32>;

/// Single search result item returned by vector, BM25, sparse, and hybrid queries.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: String,
    pub score: f32,
    pub distance: f32,
    pub document: Option<String>,
    pub metadata: Option<Metadata>,
}

/// Tuning parameters for indexes, quantizers, BM25, WAL, and compaction.
#[derive(Debug, Clone)]
pub struct IndexParams {
    pub n_clusters: usize,
    pub nprobe: usize,
    pub pq_subvectors: Option<usize>,
    pub pq_centroids: usize,
    pub pq_iter: usize,
    pub ivf_iter: usize,
    pub hnsw_m: usize,
    pub hnsw_ef_construction: usize,
    pub hnsw_ef_search: usize,
    pub binary_rescore_multiplier: usize,
    pub binary_use_mean_threshold: bool,
    pub bm25_k1: f32,
    pub bm25_b: f32,
    pub compaction_threshold: f32,
    pub wal_sync: WalSyncMode,
    pub seed: u64,
}

impl Default for IndexParams {
    fn default() -> Self {
        Self {
            n_clusters: 128,
            nprobe: 8,
            pq_subvectors: None,
            pq_centroids: 256,
            pq_iter: 12,
            ivf_iter: 12,
            hnsw_m: 16,
            hnsw_ef_construction: 128,
            hnsw_ef_search: 64,
            binary_rescore_multiplier: 20,
            binary_use_mean_threshold: true,
            bm25_k1: 1.5,
            bm25_b: 0.75,
            compaction_threshold: 0.25,
            wal_sync: WalSyncMode::Normal,
            seed: 42,
        }
    }
}

/// Collection creation configuration.
#[derive(Debug, Clone)]
pub struct CollectionConfig {
    pub dimension: usize,
    pub metric: Metric,
    pub index_type: IndexType,
    pub quantization: QuantizationType,
    pub storage_dtype: StorageDType,
    pub keep_raw_vectors: bool,
    pub index_params: IndexParams,
}

impl CollectionConfig {
    pub fn new(dimension: usize, metric: Metric) -> Self {
        Self {
            dimension,
            metric,
            index_type: IndexType::Flat,
            quantization: QuantizationType::None,
            storage_dtype: StorageDType::Float32,
            keep_raw_vectors: true,
            index_params: IndexParams::default(),
        }
    }

    pub fn with_index(mut self, index_type: IndexType) -> Self {
        self.index_type = index_type;
        self
    }

    pub fn with_quantization(mut self, quantization: QuantizationType) -> Self {
        self.quantization = quantization;
        if quantization == QuantizationType::Float16 {
            self.storage_dtype = StorageDType::Float16;
        }
        self
    }

    pub fn with_storage_dtype(mut self, dtype: StorageDType) -> Self {
        self.storage_dtype = dtype;
        self
    }

    pub fn with_keep_raw_vectors(mut self, keep: bool) -> Self {
        self.keep_raw_vectors = keep;
        self
    }

    pub fn with_params(mut self, params: IndexParams) -> Self {
        self.index_params = params;
        self
    }
}

/// Runtime memory and structure statistics for a collection.
#[derive(Debug, Clone)]
pub struct CollectionStats {
    pub name: String,
    pub count: usize,
    pub total_slots: usize,
    pub deleted_count: usize,
    pub dimension: usize,
    pub metric: Metric,
    pub index_type: IndexType,
    pub quantization: QuantizationType,
    pub vector_ram_bytes: usize,
    pub index_ram_bytes: usize,
    pub quantized_ram_bytes: usize,
    pub wal_size_bytes: u64,
}

/// Record returned by `Collection::get`.
#[derive(Debug, Clone)]
pub struct StoredItem {
    pub id: String,
    pub vector: Option<Vec<f32>>,
    pub document: Option<String>,
    pub metadata: Option<Metadata>,
}
