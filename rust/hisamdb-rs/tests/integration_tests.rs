use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use hisamdb::{
    chunk_text, crc32, deduplicate_results, fuse_min_max, fuse_rrf, fuse_z_score,
    group_results_by_field, matches_filter, metadata_from_pairs, simd, tokenize_text,
    util::{f16_to_f32, f32_to_f16, Rng},
    BinaryQuantizer, Collection, CollectionConfig, DiskIndex, DiskStreamingScanner, Filter,
    FlatIndex, Float16Quantizer, FusionMethod, HNSWIndex, HisamDB, IVFIndex, IVFPQIndex, IndexParams,
    IndexType, Metric, ProductQuantizer, QuantizationType, ScalarQuantizer, StorageDType, Value,
    WalSyncMode, WriteAheadLog,
};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("hisamdb_rs_test_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn rand_matrix(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed);
    let mut out = vec![0.0f32; n * dim];
    for i in 0..n {
        let mut sq = 0.0f32;
        for j in 0..dim {
            let v = (rng.gen_f64() * 2.0 - 1.0) as f32;
            out[i * dim + j] = v;
            sq += v * v;
        }
        let inv = if sq > 0.0 { 1.0 / sq.sqrt() } else { 0.0 };
        for j in 0..dim {
            out[i * dim + j] *= inv;
        }
    }
    out
}

fn rand_clustered(n: usize, dim: usize, topics: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng::seed_from_u64(seed);
    let centers = rand_matrix(topics, dim, seed.wrapping_add(1));
    let noise = 0.35f32 / (dim as f32).sqrt();
    let mut vecs = vec![0.0f32; n * dim];
    for i in 0..n {
        let c = rng.gen_usize(topics);
        let mut sq = 0.0f32;
        for j in 0..dim {
            let v = centers[c * dim + j] + ((rng.gen_f64() * 2.0 - 1.0) as f32) * noise * 3.0;
            vecs[i * dim + j] = v;
            sq += v * v;
        }
        let inv = if sq > 0.0 { 1.0 / sq.sqrt() } else { 0.0 };
        for j in 0..dim {
            vecs[i * dim + j] *= inv;
        }
    }
    let mut queries = vec![0.0f32; 20 * dim];
    for i in 0..20 {
        let c = rng.gen_usize(topics);
        let mut sq = 0.0f32;
        for j in 0..dim {
            let v = centers[c * dim + j] + ((rng.gen_f64() * 2.0 - 1.0) as f32) * noise * 3.2;
            queries[i * dim + j] = v;
            sq += v * v;
        }
        let inv = if sq > 0.0 { 1.0 / sq.sqrt() } else { 0.0 };
        for j in 0..dim {
            queries[i * dim + j] *= inv;
        }
    }
    (vecs, queries)
}

fn recall_at_k(found: &[(usize, f32)], exact: &[(usize, f32)], k: usize) -> f64 {
    let mut hits = 0usize;
    let exact_set: std::collections::HashSet<usize> =
        exact.iter().take(k).map(|&(i, _)| i).collect();
    for &(i, _) in found.iter().take(k) {
        if exact_set.contains(&i) {
            hits += 1;
        }
    }
    hits as f64 / k.max(1) as f64
}

#[test]
fn test_simd_vs_scalar_parity_all_dims() {
    let mut rng = Rng::seed_from_u64(42);
    for dim in [1usize, 7, 13, 16, 63, 128, 384, 768] {
        let a: Vec<f32> = (0..dim).map(|_| (rng.gen_f64() * 2.0 - 1.0) as f32).collect();
        let b: Vec<f32> = (0..dim).map(|_| (rng.gen_f64() * 2.0 - 1.0) as f32).collect();
        let s_dot = simd::dot_f32_scalar(&a, &b);
        let d_dot = simd::dot_f32(&a, &b);
        assert!((s_dot - d_dot).abs() < 1e-3, "dot mismatch dim={dim}: {s_dot} vs {d_dot}");

        let s_l2 = simd::l2_sq_f32_scalar(&a, &b);
        let d_l2 = simd::l2_sq_f32(&a, &b);
        assert!((s_l2 - d_l2).abs() < 1e-3, "l2 mismatch dim={dim}: {s_l2} vs {d_l2}");

        let bi8: Vec<i8> = (0..dim).map(|_| ((rng.next_u64() % 255) as i32 - 127) as i8).collect();
        let s_i8 = simd::int8_dot_f32_scalar(&a, &bi8);
        let d_i8 = simd::int8_dot_f32(&a, &bi8);
        assert!((s_i8 - d_i8).abs() < 5e-2, "int8 mismatch dim={dim}: {s_i8} vs {d_i8}");

        let bf16: Vec<u16> = b.iter().map(|&v| f32_to_f16(v)).collect();
        let s_f16 = simd::f16_dot_f32_scalar(&a, &bf16);
        let d_f16 = simd::f16_dot_f32(&a, &bf16);
        assert!((s_f16 - d_f16).abs() < 1e-2, "f16 mismatch dim={dim}: {s_f16} vs {d_f16}");
    }

    for words in [1usize, 2, 6, 12, 24] {
        let q: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
        let r: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
        assert_eq!(
            simd::binary_hamming_u64_scalar(&q, &r),
            simd::binary_hamming_u64(&q, &r)
        );
    }

    // Float16 roundtrip sanity
    for v in [0.0f32, -0.0, 1.0, -1.0, 3.14, 0.001, -42.5, 65504.0] {
        let rt = f16_to_f32(f32_to_f16(v));
        assert!((rt - v).abs() <= v.abs() * 1e-2 + 1e-4, "f16 rt {v} -> {rt}");
    }

    // PQ ADC u8 vs u16 parity
    let m = 16;
    let k = 256;
    let n = 1000;
    let lut: Vec<f32> = (0..m * k).map(|_| (rng.gen_f64() * 2.0) as f32).collect();
    let codes_u8: Vec<u8> = (0..m * n).map(|_| (rng.next_u64() % k as u64) as u8).collect();
    let mut codes_u16 = vec![0u16; m * n];
    for mi in 0..m {
        for i in 0..n {
            codes_u16[mi * n + i] = codes_u8[mi * n + i] as u16 + (mi * k) as u16;
        }
    }
    let mut out8 = vec![0.0f32; n];
    let mut out16 = vec![0.0f32; n];
    simd::pq_adc_u8(&lut, &codes_u8, &mut out8, m, k, n, 1.25);
    simd::pq_adc_u16(&lut, &codes_u16, &mut out16, m, n, 1.25);
    for i in 0..n {
        assert!((out8[i] - out16[i]).abs() < 1e-4);
    }
}

#[test]
fn test_quantizers_accuracy_and_serde() {
    let n = 800;
    let dim = 128;
    let (vecs, queries) = rand_clustered(n, dim, 16, 7);

    // Float16
    let enc16 = Float16Quantizer::encode(&vecs);
    let dec16 = Float16Quantizer::decode(&enc16);
    assert_eq!(dec16.len(), vecs.len());
    let (sq16, inv16) = Float16Quantizer::compute_norms(&enc16, n, dim);
    let d16 = Float16Quantizer::distance_row(
        &queries[..dim],
        &queries[..dim],
        1.0,
        &enc16[..dim],
        inv16[0],
        sq16[0],
        Metric::Cosine,
    );
    assert!(d16.is_finite());

    // ScalarQuantizer INT8 (all metrics + CRC32 serde)
    let mut sq = ScalarQuantizer::new(None).unwrap();
    sq.fit(&vecs, n, dim).unwrap();
    let sq_bytes = sq.to_bytes().unwrap();
    let sq2 = ScalarQuantizer::from_bytes(&sq_bytes).unwrap();
    let codes_i8 = sq2.encode(&vecs, n).unwrap();
    let (scaled_sq, recon_inv) = sq2.precompute_db_norms(&codes_i8, n).unwrap();
    for metric in [Metric::Cosine, Metric::Euclidean, Metric::DotProduct] {
        let mut out = vec![0.0f32; n];
        sq2.compute_distances(
            &queries[..dim],
            &codes_i8,
            n,
            metric,
            Some(&scaled_sq),
            Some(&recon_inv),
            &mut out,
        )
        .unwrap();
        let exact = FlatIndex::search_f32(&queries[..dim], &vecs, n, dim, metric, None, None, 10, None, None);
        let found = hisamdb::util::top_k_min(&out, 10);
        let r = recall_at_k(&found, &exact, 10);
        assert!(r >= 0.85, "INT8 recall too low for {metric:?}: {r}");
    }

    // BinaryQuantizer + Float32 Rescore
    let mut bq = BinaryQuantizer::new(true);
    bq.fit(&vecs, n, dim).unwrap();
    let b_bytes = bq.to_bytes().unwrap();
    let bq2 = BinaryQuantizer::from_bytes(&b_bytes).unwrap();
    let b_codes = bq2.encode(&vecs, n).unwrap();
    let exact = FlatIndex::search_f32(&queries[..dim], &vecs, n, dim, Metric::Cosine, None, None, 10, None, None);
    let rescored = bq2
        .search_with_rescore(
            &queries[..dim],
            &b_codes,
            Some(&vecs),
            None,
            None,
            n,
            Metric::Cosine,
            10,
            20,
            None,
            None,
        )
        .unwrap();
    assert!(recall_at_k(&rescored, &exact, 10) >= 0.70);

    // ProductQuantizer + CRC32 serde + corruption detection
    let mut pq = ProductQuantizer::new(Some(16), 64, Metric::Cosine, 8, 42).unwrap();
    pq.fit(&vecs, n, dim, None).unwrap();
    let mut pq_bytes = pq.to_bytes().unwrap();
    let pq2 = ProductQuantizer::from_bytes(&pq_bytes).unwrap();
    let codes_t = pq2.encode_transposed(&vecs, n).unwrap();
    let mut pq_dists = vec![0.0f32; n];
    pq2.compute_distances_adc(&queries[..dim], &codes_t, n, Metric::Cosine, &mut pq_dists)
        .unwrap();
    assert!(pq_dists.iter().all(|v| v.is_finite()));
    let last = pq_bytes.len() - 1;
    pq_bytes[last] ^= 0xFF;
    assert!(ProductQuantizer::from_bytes(&pq_bytes).is_err());
}

#[test]
fn test_indexes_ivf_ivfpq_hnsw_disk_and_persistence() {
    let dir = temp_dir("indexes");
    let n = 1200;
    let dim = 64;
    let (vecs, queries) = rand_clustered(n, dim, 12, 123);

    // Exact ground truth
    let exact_list: Vec<Vec<(usize, f32)>> = (0..20)
        .map(|qi| {
            FlatIndex::search_f32(
                &queries[qi * dim..(qi + 1) * dim],
                &vecs,
                n,
                dim,
                Metric::Cosine,
                None,
                None,
                10,
                None,
                None,
            )
        })
        .collect();

    // 1. IVFIndex + save/load
    let mut ivf = IVFIndex::new(24, 6, Metric::Cosine, 42);
    ivf.train(&vecs, n, dim, 10).unwrap();
    let ivf_path = dir.join("t.hdbivf");
    ivf.save(&ivf_path, 7).unwrap();
    let (ivf_loaded, ep) = IVFIndex::load(&ivf_path).unwrap();
    assert_eq!(ep, 7);
    let mut ivf_rec = 0.0;
    for qi in 0..20 {
        let got = ivf_loaded
            .search(&queries[qi * dim..(qi + 1) * dim], 10, None, None, None)
            .unwrap();
        ivf_rec += recall_at_k(&got, &exact_list[qi], 10);
    }
    assert!(ivf_rec / 20.0 >= 0.90, "IVF recall: {}", ivf_rec / 20.0);

    // 2. IVFPQIndex + save/load
    let mut ivfpq = IVFPQIndex::new(24, 6, Some(8), 64, Metric::Cosine, 42);
    ivfpq.train(&vecs, n, dim, 10, 8).unwrap();
    let ipq_path = dir.join("t.hdbivfpq");
    ivfpq.save(&ipq_path, 9).unwrap();
    let (ipq_loaded, ep) = IVFPQIndex::load(&ipq_path).unwrap();
    assert_eq!(ep, 9);
    let res = ipq_loaded.search(&queries[..dim], 10, None, None, None).unwrap();
    assert_eq!(res.len(), 10);

    // 3. Pure-Rust HNSWIndex + tombstone delete + filtered search + save/load
    let mut hnsw = HNSWIndex::new(dim, Metric::Cosine, 16, 128, 64, 42).unwrap();
    hnsw.add_batch(&vecs, n, 0).unwrap();
    let mut hnsw_rec = 0.0;
    for qi in 0..20 {
        let got = hnsw
            .search(&queries[qi * dim..(qi + 1) * dim], 10, None, None)
            .unwrap();
        hnsw_rec += recall_at_k(&got, &exact_list[qi], 10);
    }
    assert!(hnsw_rec / 20.0 >= 0.95, "HNSW recall: {}", hnsw_rec / 20.0);

    let top_slot = exact_list[0][0].0 as u32;
    assert!(hnsw.mark_deleted(top_slot));
    let after_del = hnsw.search(&queries[..dim], 10, None, None).unwrap();
    assert!(!after_del.iter().any(|&(s, _)| s == top_slot as usize));

    let hnsw_path = dir.join("t.hdbhnsw");
    hnsw.save(&hnsw_path, 11).unwrap();
    let (hnsw_loaded, ep) = HNSWIndex::load(&hnsw_path).unwrap();
    assert_eq!(ep, 11);
    let after_load = hnsw_loaded.search(&queries[..dim], 10, None, None).unwrap();
    assert_eq!(after_load.len(), 10);
    assert!(!after_load.iter().any(|&(s, _)| s == top_slot as usize));

    // 4. DiskIndex + reload + DiskStreamingScanner
    let d_vec = dir.join("t.hdbdisk");
    let d_meta = dir.join("t.hdbdisk.meta");
    let mut disk = DiskIndex::new(24, 6, Metric::Cosine, StorageDType::Float32, 42);
    disk.build(&vecs, n, dim, Some(&d_vec), Some(&d_meta), 5, 10)
        .unwrap();
    assert!(disk.is_disk_backed());
    let (disk_loaded, ep) = DiskIndex::load(&d_vec, &d_meta).unwrap();
    assert_eq!(ep, 5);
    let mut disk_rec = 0.0;
    for qi in 0..20 {
        let got = disk_loaded
            .search(&queries[qi * dim..(qi + 1) * dim], 10, None, None, None)
            .unwrap();
        disk_rec += recall_at_k(&got, &exact_list[qi], 10);
    }
    assert!(disk_rec / 20.0 >= 0.90, "DiskIndex recall: {}", disk_rec / 20.0);

    let scanner = DiskStreamingScanner::new(256);
    let scan_res = scanner
        .search(&queries[..dim], &d_vec, Metric::Cosine, 5, None, None)
        .unwrap();
    assert_eq!(scan_res.len(), 5);

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn test_metadata_filters_turkish_bm25_sparse_hybrid_and_tenant() {
    // 1. Turkish tokenizer
    let toks = tokenize_text("İSTANBUL IĞDIR Şehir-Köy: ERR-9042!");
    assert_eq!(toks, vec!["istanbul", "ığdır", "şehir", "köy", "err", "9042"]);

    // 2. Metadata filter operators & mixed-type safety
    let nested = Value::Object(metadata_from_pairs([("country", Value::from("TR"))]));
    let meta = metadata_from_pairs([
        ("cat", Value::from("tech")),
        ("price", Value::from(100)),
        ("active", Value::from(true)),
        ("tags", Value::from(vec![Value::from("rust"), Value::from("simd")])),
        ("author", nested),
    ]);
    assert!(matches_filter(Some(&meta), &Filter::eq("cat", "tech")));
    assert!(matches_filter(Some(&meta), &Filter::ne("cat", "news")));
    assert!(matches_filter(Some(&meta), &Filter::gt("price", 50.0)));
    assert!(matches_filter(Some(&meta), &Filter::gte("price", 100)));
    assert!(matches_filter(Some(&meta), &Filter::lt("price", 200)));
    assert!(matches_filter(Some(&meta), &Filter::lte("price", 100.0)));
    assert!(matches_filter(Some(&meta), &Filter::is_in("cat", vec![Value::from("tech"), Value::from("ai")])));
    assert!(matches_filter(Some(&meta), &Filter::not_in("cat", vec![Value::from("sport")])));
    assert!(matches_filter(Some(&meta), &Filter::contains("tags", "rust")));
    assert!(matches_filter(Some(&meta), &Filter::contains("cat", "ec")));
    assert!(matches_filter(Some(&meta), &Filter::eq("author.country", "TR")));
    assert!(matches_filter(Some(&meta), &Filter::exists("cat", true)));
    assert!(matches_filter(Some(&meta), &Filter::exists("missing", false)));
    assert!(!matches_filter(Some(&meta), &Filter::eq("active", 1)), "Bool must not equal Int");
    assert!(matches_filter(
        Some(&meta),
        &Filter::and(vec![
            Filter::or(vec![Filter::eq("cat", "tech"), Filter::eq("cat", "db")]),
            Filter::not(Filter::lt("price", 10)),
        ])
    ));

    // 3. Collection Hybrid Search (Dense + BM25 + Sparse + RRF/MinMax/ZScore)
    let db = HisamDB::in_memory();
    let col = db
        .create_collection("kb", CollectionConfig::new(4, Metric::Cosine))
        .unwrap();
    let mut sp0 = HashMap::new();
    sp0.insert("err9042".into(), 3.0);
    col.add(
        "d0",
        &[1.0, 0.0, 0.0, 0.0],
        Some("İstanbul sunucu ERR-9042 WAL kurtarma rehberi".into()),
        Some(meta.clone()),
        Some(sp0),
    )
    .unwrap();
    col.add(
        "d1",
        &[0.9, 0.1, 0.0, 0.0],
        Some("Ankara veri merkezi ağ kurulumu".into()),
        Some(metadata_from_pairs([
            ("cat", Value::from("ops")),
            ("price", Value::from(20)),
        ])),
        None,
    )
    .unwrap();
    col.add(
        "d2",
        &[0.0, 1.0, 0.0, 0.0],
        Some("Iğdır lojistik sevkiyat raporu".into()),
        None,
        None,
    )
    .unwrap();

    let bm = col.bm25_search("istanbul ERR-9042", 2, None).unwrap();
    assert_eq!(bm[0].id, "d0");

    let bm_tr = col.bm25_search("ığdır", 2, None).unwrap();
    assert_eq!(bm_tr[0].id, "d2");

    let mut q_sp = HashMap::new();
    q_sp.insert("err9042".into(), 1.0);
    let sp_hits = col.sparse_search(&q_sp, 2, None).unwrap();
    assert_eq!(sp_hits[0].id, "d0");

    for fusion in [FusionMethod::Rrf { k: 60 }, FusionMethod::MinMax, FusionMethod::ZScore] {
        let hyb = col
            .hybrid_search(
                Some(&[0.5, 0.5, 0.0, 0.0]),
                Some("ERR-9042 istanbul"),
                None,
                3,
                0.5,
                0.5,
                fusion,
                None,
            )
            .unwrap();
        assert_eq!(hyb[0].id, "d0");
    }

    // Fusion helper sanity
    assert!(!fuse_rrf(&[vec![0, 1], vec![1, 2]], &[1.0, 1.0], 60, 3).is_empty());
    assert!(!fuse_min_max(&[vec![(0, 1.0), (1, 0.2)]], &[1.0], 2).is_empty());
    assert!(!fuse_z_score(&[vec![(0, 1.0), (1, 0.2)]], &[1.0], 2).is_empty());

    // RAG helpers
    let chunks = chunk_text("abcdefghij", 4, 1);
    assert!(chunks.len() >= 3);
    let items = col.search(&[1.0, 0.0, 0.0, 0.0], 3).unwrap();
    assert_eq!(deduplicate_results(items.clone(), Some(2)).len(), 2);
    assert!(!group_results_by_field(items, "cat", 1, None).is_empty());

    // 4. Multi-Tenant isolation
    let tenant_col = db
        .create_collection("saas", CollectionConfig::new(4, Metric::Cosine))
        .unwrap();
    let acme = db.tenant_collection("saas", "acme").unwrap();
    let beta = db.tenant_collection("saas", "beta").unwrap();
    acme.add("a1", &[1.0, 0.0, 0.0, 0.0], Some("ACME secret".into()), None, None)
        .unwrap();
    beta.add("b1", &[1.0, 0.0, 0.0, 0.0], Some("Beta secret".into()), None, None)
        .unwrap();
    assert_eq!(acme.count().unwrap(), 1);
    assert_eq!(beta.count().unwrap(), 1);
    assert_eq!(beta.delete(&["a1"]).unwrap(), 0, "cross-tenant delete must be blocked");
    assert_eq!(acme.count().unwrap(), 1);
    let b_hits = beta.search(&[1.0, 0.0, 0.0, 0.0], 5, None).unwrap();
    assert_eq!(b_hits.len(), 1);
    assert_eq!(b_hits[0].id, "b1");
    let _ = tenant_col;
}

#[test]
fn test_wal_torn_write_recovery_tombstone_and_compact() {
    let dir = temp_dir("wal_recovery");
    let wal_path = dir.join("test.hdbwal");
    {
        let wal = WriteAheadLog::open(&wal_path, WalSyncMode::Normal).unwrap();
        wal.append_add(0, "x1", &[1.0, 2.0], Some("doc1"), None, None)
            .unwrap();
        wal.append_delete(0, &["x1".into()], &[0]).unwrap();
    }
    // Simulate a torn partial write appended at the tail
    let valid_len = fs::metadata(&wal_path).unwrap().len();
    {
        let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
        f.write_all(b"HWAL\x01\x02\x03\x04partial").unwrap();
    }
    {
        let wal = WriteAheadLog::open(&wal_path, WalSyncMode::Normal).unwrap();
        let (recs, truncated) = wal.replay(true).unwrap();
        assert_eq!(recs.len(), 2);
        assert!(truncated > 0);
        assert_eq!(fs::metadata(&wal_path).unwrap().len(), valid_len);
    }

    // Collection persistence + tombstone delete + reload + compact
    let db_dir = dir.join("col_db");
    {
        let db = HisamDB::open(&db_dir).unwrap();
        let col = db
            .create_collection(
                "docs",
                CollectionConfig::new(4, Metric::Cosine).with_index(IndexType::Flat),
            )
            .unwrap();
        for i in 0..20 {
            col.add(
                format!("id{i}"),
                &[1.0, i as f32 * 0.05, 0.0, 0.0],
                Some(format!("belge {i}")),
                None,
                None,
            )
            .unwrap();
        }
        col.save().unwrap();
        // Tombstone delete without full rewrite
        assert_eq!(col.delete(&["id0", "id1"]).unwrap(), 2);
        assert_eq!(col.count(), 18);
    }
    // Cold reload replays tombstone delete from WAL
    {
        let db = HisamDB::open(&db_dir).unwrap();
        let col = db.get_collection("docs").unwrap();
        assert_eq!(col.count(), 18);
        assert!(col.get(&["id0"]).unwrap().is_empty());
        assert_eq!(col.compact().unwrap(), 2);
        assert_eq!(col.count(), 18);
        assert_eq!(col.stats().deleted_count, 0);
    }

    // CRC32 corruption detection on `.hdbvec`
    let vec_path = db_dir.join("docs.hdbvec");
    let mut raw = fs::read(&vec_path).unwrap();
    let idx = raw.len() - 1;
    raw[idx] ^= 0x01;
    fs::write(&vec_path, &raw).unwrap();
    assert!(HisamDB::open(&db_dir).is_err());

    // Sanity check CRC32 matches IEEE 802.3 vector
    assert_eq!(crc32(b"123456789"), 0xCBF4_3926);

    let _ = fs::remove_dir_all(dir);
}

#[test]
fn test_parallel_batch_search_parity() {
    let n = 600;
    let dim = 64;
    let (vecs, queries) = rand_clustered(n, dim, 10, 99);
    let ids: Vec<String> = (0..n).map(|i| format!("v{i}")).collect();

    let mut params = IndexParams::default();
    params.hnsw_m = 16;
    params.hnsw_ef_construction = 64;
    params.hnsw_ef_search = 48;
    let cfg = CollectionConfig::new(dim, Metric::Cosine)
        .with_index(IndexType::Hnsw)
        .with_quantization(QuantizationType::None)
        .with_params(params);
    let col = Collection::in_memory("par", cfg).unwrap();
    col.add_batch(ids, &vecs, None, None, None).unwrap();
    col.rebuild_index().unwrap();

    let q_refs: Vec<&[f32]> = (0..20).map(|i| &queries[i * dim..(i + 1) * dim]).collect();
    let r1 = col.batch_search(&q_refs, 5, None, 1).unwrap();
    let r4 = col.batch_search(&q_refs, 5, None, 4).unwrap();
    let r8 = col.batch_search(&q_refs, 5, None, 8).unwrap();
    for qi in 0..q_refs.len() {
        let ids1: Vec<&str> = r1[qi].iter().map(|r| r.id.as_str()).collect();
        let ids4: Vec<&str> = r4[qi].iter().map(|r| r.id.as_str()).collect();
        let ids8: Vec<&str> = r8[qi].iter().map(|r| r.id.as_str()).collect();
        assert_eq!(ids1, ids4);
        assert_eq!(ids1, ids8);
    }
}

#[test]
fn test_disk_index_direct_io_cold_cache_parity() {
    let dir = temp_dir("disk_direct_io");
    // Use an odd dimension/count so cluster byte offsets and EOF are intentionally unaligned.
    let n = 1337;
    let dim = 65;
    let (vecs, queries) = rand_clustered(n, dim, 14, 314);
    let d_vec = dir.join("parity.hdbdisk");
    let d_meta = dir.join("parity.hdbdisk.meta");

    let mut disk = DiskIndex::new(23, 5, Metric::Cosine, StorageDType::Float32, 42);
    disk.build(&vecs, n, dim, Some(&d_vec), Some(&d_meta), 3, 8)
        .unwrap();

    // Verify file size is padded to a multiple of 4096 bytes for Direct I/O safety.
    let file_len = fs::metadata(&d_vec).unwrap().len();
    assert_eq!(file_len % 4096, 0, "expected 4096-aligned .hdbdisk file size, got {file_len}");

    let (buffered, ep_buf) = DiskIndex::load(&d_vec, &d_meta).unwrap();
    let (direct, ep_dir) = DiskIndex::load_direct(&d_vec, &d_meta).unwrap();
    assert_eq!(ep_buf, 3);
    assert_eq!(ep_dir, 3);
    assert!(!buffered.is_direct_io());
    assert!(direct.is_direct_io());

    for qi in 0..20 {
        let q = &queries[qi * dim..(qi + 1) * dim];
        let r_buf = buffered.search(q, 10, Some(5), None, None).unwrap();
        let r_dir = direct.search(q, 10, Some(5), None, None).unwrap();
        assert_eq!(r_buf.len(), r_dir.len());
        for (a, b) in r_buf.iter().zip(r_dir.iter()) {
            assert_eq!(a.0, b.0, "query {qi} slot mismatch");
            assert!((a.1 - b.1).abs() < 1e-6, "query {qi} dist mismatch: {} vs {}", a.1, b.1);
        }
    }
    assert!(direct.bytes_read_total() > 0);
    assert!(direct.bytes_read_total() >= buffered.bytes_read_total());

    let _ = fs::remove_dir_all(dir);
}
