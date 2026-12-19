//! # HisamDB — Native Rust Edition (`hisamdb`)
//!
//! Zero-dependency, SIMD-accelerated (`AVX2 + FMA3 + F16C + POPCNT` with portable fallbacks),
//! GIL-free vector database crate with:
//!
//! - **Quantizers:** `Float16Quantizer`, `ScalarQuantizer` (INT8), `BinaryQuantizer` (1-bit POPCNT + rescore), `ProductQuantizer` (K-Means++ + tiled ADC)
//! - **Indexes:** `FlatIndex`, `IVFIndex`, `IVFPQIndex`, pure-Rust `HNSWIndex`, and out-of-core `DiskIndex` / `DiskStreamingScanner`
//! - **Filtering & Hybrid RAG:** inverted `MetadataIndex`, Turkish/Unicode-aware Okapi `BM25Index`, `SparseVectorIndex`, `RRF`/`MinMax`/`ZScore` fusion, and `TenantCollection`
//! - **Reliability:** CRC32-verified binary storage, atomic writes, CRC32 `WriteAheadLog` with torn-write recovery, `<1 ms` tombstone deletes + `compact()`

pub mod collection;
pub mod db;
pub mod error;
pub mod filtering;
pub mod index;
pub mod quantization;
pub mod search;
pub mod simd;
pub mod storage;
pub mod types;
pub mod util;

pub use collection::Collection;
pub use db::HisamDB;
pub use error::{HisamError, Result};
pub use filtering::{matches_filter, metadata_from_pairs, Filter, MetadataIndex};
pub use index::{DiskIndex, DiskStreamingScanner, FlatIndex, HNSWIndex, IVFIndex, IVFPQIndex};
pub use quantization::{BinaryQuantizer, Float16Quantizer, ProductQuantizer, ScalarQuantizer};
pub use search::{
    chunk_text, deduplicate_results, fuse_min_max, fuse_rrf, fuse_z_score, group_results_by_field,
    tokenize_text, BM25Index, FusionMethod, SparseVectorIndex, TenantCollection,
};
pub use simd::SimdCapabilities;
pub use storage::{WalOp, WalRecord, WriteAheadLog};
pub use types::{
    CollectionConfig, CollectionStats, IndexParams, IndexType, Metadata, Metric, QuantizationType,
    SearchResult, SparseVector, StorageDType, StoredItem, Value, WalSyncMode,
};
pub use util::{crc32, current_rss_bytes, peak_rss_bytes};
