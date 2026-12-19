# HisamDB — Native Rust Edition (`hisamdb`)

**Zero-dependency**, **GIL-free**, **SIMD-accelerated** (`AVX2 + FMA3 + F16C + POPCNT` with automatic portable fallbacks) embedded vector database written in pure, idiomatic Rust.

Part of the dual-edition [HisamDB](https://github.com/Ahmet003-cod/HisamDB) project (alongside the Python/NumPy Edition `pip install hisamdb`).

## Highlights

- **Zero External Crate Dependencies:** `[dependencies]` in `Cargo.toml` is completely empty — builds in seconds offline with zero supply-chain bloat.
- **Runtime-Dispatched SIMD:** `AVX2 + FMA3` 4-row dot & L2 kernels, `F16C` Float16 dot, hardware `POPCNT` 64-bit Hamming distance, and L1-tiled PQ ADC — with exact portable scalar fallbacks.
- **Quantization:** `Float16Quantizer` (2x), `ScalarQuantizer` INT8 (4x), `BinaryQuantizer` 1-bit + Float32 Rescore (32x), `ProductQuantizer` K-Means++ ADC.
- **Multi-Index Engine:** `FlatIndex`, `IVFIndex`, `IVFPQIndex` (precomputed cluster LUT + `u16` single-LUT ADC), **pure-Rust `HNSWIndex`** (no C++ dependency), and out-of-core **`DiskIndex`** (low-RAM positional disk reads).
- **Filtering & Turkish Hybrid RAG:** Inverted `MetadataIndex` (`Eq, Ne, Gt, Gte, Lt, Lte, In, NotIn, Contains, Exists, And, Or, Not`, dot-paths), Turkish/Unicode-aware Okapi `BM25Index` (`İ→i`, `I→ı`), `SparseVectorIndex`, `RRF` / `MinMax` / `ZScore` fusion, and strict `TenantCollection` isolation.
- **Reliability & Concurrency:** CRC32-verified binary storage (`.hdbvec`, `.hdbcol`), atomic writes, CRC32 `WriteAheadLog` with torn-write recovery, `<1 ms` tombstone deletion + `compact()`, and `RwLock` + `std::thread::scope` GIL-free parallel batch search.

## Installation

Add from Git or local path in your `Cargo.toml`:

```toml
[dependencies]
hisamdb = { git = "https://github.com/Ahmet003-cod/HisamDB", package = "hisamdb" }
# Or locally:
# hisamdb = { path = "rust/hisamdb-rs" }
```

## Quick Start

```rust
use hisamdb::{
    metadata_from_pairs, CollectionConfig, Filter, FusionMethod, HisamDB, IndexType, Metric, Value,
};

fn main() -> hisamdb::Result<()> {
    let db = HisamDB::open("./my_db")?;
    let col = db.create_collection(
        "docs",
        CollectionConfig::new(4, Metric::Cosine).with_index(IndexType::Hnsw),
    )?;

    col.add(
        "d1",
        &[0.95, 0.10, 0.05, 0.00],
        Some("İstanbul ERR-9042 WAL kurtarma rehberi".into()),
        Some(metadata_from_pairs([("year", Value::from(2026))])),
        None,
    )?;
    col.rebuild_index()?;
    col.save()?;

    let hits = col.hybrid_search(
        Some(&[0.90, 0.10, 0.05, 0.00]),
        Some("ERR-9042 istanbul"),
        None,
        5,
        0.5,
        0.5,
        FusionMethod::Rrf { k: 60 },
        Some(&Filter::gte("year", 2025)),
    )?;
    println!("Top hit: {} (score={:.4})", hits[0].id, hits[0].score);
    Ok(())
}
```

## Verified Benchmark Highlights (`v1.2.0`)

Measured on Windows x86-64 (12 logical Intel cores, `AVX2+FMA3+F16C+POPCNT`, 15.73 GB RAM, `rustc 1.96.0`) on shared binary datasets with exact `faiss.IndexFlatIP` ground truth (source: [`../../benchmarks/results/benchmark_rust_vs_python.json`](../../benchmarks/results/benchmark_rust_vs_python.json)):

| Workload | Native Rust (`v1.2.0`) | Note |
|---|---|---|
| **`100K × 128D` HNSW (`M=16, efS=64`)** | **`0.201 ms` (`4,606 QPS`, R@10=`0.970`)** | Faster & higher recall than Python `hnswlib` (`0.293 ms`, `0.951`) and C++ `FAISS` (`0.207 ms`, `0.961`) |
| **`100K × 128D` IVF-PQ (`C=128, np=8, M=16`)** | **`0.267 ms` (`3,709 QPS`, R@10=`0.282`)** | **4.53x faster** than pure-NumPy Python (`1.208 ms`, `714 QPS`) |
| **`50K × 768D` INT8 Scalar** | **`12.12 ms` (`81.7 QPS`, R@10=`0.982`)** | **4.34x faster** than Python (`52.63 ms`) and faster than C++ `FAISS` (`16.00 ms`) |
| **8-Thread `batch_search` (`256q`, `100K×128D`)** | **`16,301 QPS` (HNSW) / `15,916 QPS` (IVF-PQ)** | GIL-free `std::thread::scope` (`5.41x` / `4.07x` scaling) |
| **`10K` Turkish Hybrid RAG (`Dense+BM25+RRF`)** | **`0.249 ms` (`3,814 QPS`, Hit@10=`0.68`)** | **4.76x lower P50** than Python (`1.183 ms`, `819 QPS`) |
| **Isolated Process RSS (`100K×128D`)** | **`26.49 MB` (`DiskIndex`) / `73.93 MB` (`Flat`)** | **4.01x / 2.04x lower RSS** than Python (`106.13 MB` / `150.53 MB`) |
| **Tombstone + WAL Delete (`P50`)** | **`14.3 µs` (`DiskIndex`) / `30.6 µs` (`Flat`)** | **22.0x / 6.5x faster** than Python (`314.0 µs` / `200.3 µs`) |

## Running Tests, Examples & Benchmarks

```bash
# Full unit, SIMD parity, HNSW/DiskIndex, WAL crash-recovery & concurrency tests
cargo test --release

# Interactive quickstart demo
cargo run --release --example quickstart

# Benchmark binary (used by ../../benchmarks/run_benchmarks_rust_vs_python.py)
cargo build --release --bin hisamdb_bench
```

See [`../../docs/RUST_VS_PYTHON.md`](../../docs/RUST_VS_PYTHON.md) for verified benchmarks comparing **Rust Edition vs Python/NumPy Edition vs C++ FAISS** on identical datasets and hardware.
