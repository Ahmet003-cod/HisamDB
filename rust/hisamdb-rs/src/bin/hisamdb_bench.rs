use std::collections::HashSet;
use std::env;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use hisamdb::quantization::{BinaryQuantizer, ScalarQuantizer};
use hisamdb::simd::norm_sq_f32;
use hisamdb::util::top_k_min;
use hisamdb::{
    current_rss_bytes, peak_rss_bytes, Collection, CollectionConfig, DiskIndex, FlatIndex,
    FusionMethod, HNSWIndex, HisamDB, IVFIndex, IVFPQIndex, IndexParams, IndexType, Metric,
    SimdCapabilities, StorageDType, WalSyncMode,
};

struct VecDataset {
    n_vecs: usize,
    n_queries: usize,
    dim: usize,
    gt_k: usize,
    vecs: Vec<f32>,
    queries: Vec<f32>,
    gt: Vec<u32>,
}

struct HybridDataset {
    n_docs: usize,
    n_queries: usize,
    dim: usize,
    doc_vecs: Vec<f32>,
    q_vecs: Vec<f32>,
    targets: Vec<u32>,
    docs: Vec<String>,
    q_texts: Vec<String>,
}

fn read_u32_le(bytes: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}

fn load_vec_dataset(path: &Path) -> VecDataset {
    let mut f = File::open(path).expect("failed to open vector dataset");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).expect("failed to read vector dataset");
    assert!(&buf[0..8] == b"HDBBDS01", "invalid dataset magic");
    let mut pos = 8;
    let n_vecs = read_u32_le(&buf, &mut pos) as usize;
    let n_queries = read_u32_le(&buf, &mut pos) as usize;
    let dim = read_u32_le(&buf, &mut pos) as usize;
    let gt_k = read_u32_le(&buf, &mut pos) as usize;

    let v_bytes = n_vecs * dim * 4;
    let vecs: Vec<f32> = buf[pos..pos + v_bytes]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += v_bytes;

    let q_bytes = n_queries * dim * 4;
    let queries: Vec<f32> = buf[pos..pos + q_bytes]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += q_bytes;

    let gt_bytes = n_queries * gt_k * 4;
    let gt: Vec<u32> = buf[pos..pos + gt_bytes]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();

    VecDataset {
        n_vecs,
        n_queries,
        dim,
        gt_k,
        vecs,
        queries,
        gt,
    }
}

fn load_hybrid_dataset(path: &Path) -> HybridDataset {
    let mut f = File::open(path).expect("failed to open hybrid dataset");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).expect("failed to read hybrid dataset");
    assert!(&buf[0..8] == b"HDBHYB01", "invalid hybrid dataset magic");
    let mut pos = 8;
    let n_docs = read_u32_le(&buf, &mut pos) as usize;
    let n_queries = read_u32_le(&buf, &mut pos) as usize;
    let dim = read_u32_le(&buf, &mut pos) as usize;

    let dv_bytes = n_docs * dim * 4;
    let doc_vecs: Vec<f32> = buf[pos..pos + dv_bytes]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += dv_bytes;

    let qv_bytes = n_queries * dim * 4;
    let q_vecs: Vec<f32> = buf[pos..pos + qv_bytes]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += qv_bytes;

    let t_bytes = n_queries * 4;
    let targets: Vec<u32> = buf[pos..pos + t_bytes]
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += t_bytes;

    let mut docs = Vec::with_capacity(n_docs);
    for _ in 0..n_docs {
        let len = read_u32_le(&buf, &mut pos) as usize;
        docs.push(std::str::from_utf8(&buf[pos..pos + len]).unwrap().to_owned());
        pos += len;
    }

    let mut q_texts = Vec::with_capacity(n_queries);
    for _ in 0..n_queries {
        let len = read_u32_le(&buf, &mut pos) as usize;
        q_texts.push(std::str::from_utf8(&buf[pos..pos + len]).unwrap().to_owned());
        pos += len;
    }

    HybridDataset {
        n_docs,
        n_queries,
        dim,
        doc_vecs,
        q_vecs,
        targets,
        docs,
        q_texts,
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (p / 100.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn compute_recall(results: &[Vec<usize>], gt: &[u32], gt_k: usize, k: usize) -> f64 {
    let mut hits = 0usize;
    let total = results.len() * k;
    for (qi, found) in results.iter().enumerate() {
        let gslice = &gt[qi * gt_k..qi * gt_k + k];
        let gset: HashSet<usize> = gslice.iter().map(|&x| x as usize).collect();
        for &x in found.iter().take(k) {
            if gset.contains(&x) {
                hits += 1;
            }
        }
    }
    hits as f64 / total.max(1) as f64
}

fn bench_single_queries<F>(
    queries: &[f32],
    n_queries: usize,
    dim: usize,
    warmup: usize,
    mut f: F,
) -> (f64, f64, f64, Vec<Vec<usize>>)
where
    F: FnMut(&[f32]) -> Vec<usize>,
{
    for qi in 0..warmup.min(n_queries) {
        let _ = f(&queries[qi * dim..(qi + 1) * dim]);
    }
    let mut lats = Vec::with_capacity(n_queries);
    let mut results = Vec::with_capacity(n_queries);
    let t_all = Instant::now();
    for qi in 0..n_queries {
        let q = &queries[qi * dim..(qi + 1) * dim];
        let t0 = Instant::now();
        let res = f(q);
        lats.push(t0.elapsed().as_secs_f64() * 1000.0);
        results.push(res);
    }
    let elapsed = t_all.elapsed().as_secs_f64();
    lats.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile(&lats, 50.0);
    let p95 = percentile(&lats, 95.0);
    let qps = n_queries as f64 / elapsed.max(1e-9);
    (p50, p95, qps, results)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            if let Ok(meta) = entry.metadata() {
                if meta.is_file() {
                    total += meta.len();
                } else if meta.is_dir() {
                    total += dir_size_bytes(&entry.path());
                }
            }
        }
    }
    total
}

fn json_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1).cloned())
}

fn run_suite1(data_path: &Path, pq_m: usize, work_dir: &Path) {
    let ds = load_vec_dataset(data_path);
    fs::create_dir_all(work_dir).unwrap();
    let k = 10usize;
    let n = ds.n_vecs;
    let d = ds.dim;
    let n_q = ds.n_queries;

    // Precompute norms for exact Flat / Binary rescore
    let mut sq_norms = vec![0.0f32; n];
    let mut inv_norms = vec![0.0f32; n];
    for i in 0..n {
        let s = norm_sq_f32(&ds.vecs[i * d..(i + 1) * d]);
        sq_norms[i] = s;
        let nr = s.sqrt();
        if nr > 0.0 {
            inv_norms[i] = 1.0 / nr;
        }
    }

    let mut rows = Vec::new();
    let push_row = |rows: &mut Vec<String>,
                    method: &str,
                    build_s: f64,
                    p50: f64,
                    p95: f64,
                    qps: f64,
                    recall: f64,
                    ram_mb: f64| {
        rows.push(format!(
            "{{\"method\":\"{}\",\"n_vectors\":{},\"dim\":{},\"build_s\":{:.4},\"p50_ms\":{:.4},\"p95_ms\":{:.4},\"qps\":{:.1},\"recall_at_10\":{:.4},\"ram_mb\":{:.2}}}",
            json_escape(method),
            n,
            d,
            build_s,
            p50,
            p95,
            qps,
            recall,
            ram_mb
        ));
    };

    // 1. Flat Float32
    let flat_ram = ((ds.vecs.len() + inv_norms.len()) * 4) as f64 / (1024.0 * 1024.0);
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        FlatIndex::search_f32(
            q,
            &ds.vecs,
            n,
            d,
            Metric::Cosine,
            Some(&inv_norms),
            Some(&sq_norms),
            k,
            None,
            None,
        )
        .into_iter()
        .map(|(s, _)| s)
        .collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(&mut rows, "Flat Float32", 0.0, p50, p95, qps, rec, flat_ram);

    // 2. INT8 ScalarQuantizer
    let t0 = Instant::now();
    let mut sq = ScalarQuantizer::new(None).unwrap();
    sq.fit(&ds.vecs, n, d).unwrap();
    let sq_codes = sq.encode(&ds.vecs, n).unwrap();
    let (sq_ssq, sq_inv) = sq.precompute_db_norms(&sq_codes, n).unwrap();
    let sq_build = t0.elapsed().as_secs_f64();
    let sq_ram = (sq_codes.len() + sq_ssq.len() * 4 + sq_inv.len() * 4) as f64 / (1024.0 * 1024.0);
    let mut dist_buf = vec![0.0f32; n];
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        sq.compute_distances(
            q,
            &sq_codes,
            n,
            Metric::Cosine,
            Some(&sq_ssq),
            Some(&sq_inv),
            &mut dist_buf,
        )
        .unwrap();
        top_k_min(&dist_buf, k).into_iter().map(|(s, _)| s).collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(&mut rows, "INT8 Scalar", sq_build, p50, p95, qps, rec, sq_ram);
    drop((sq, sq_codes, sq_ssq, sq_inv, dist_buf));

    // 3. Binary + Float32 Rescore (20x)
    let t0 = Instant::now();
    let mut bq = BinaryQuantizer::new(true);
    bq.fit(&ds.vecs, n, d).unwrap();
    let b_codes = bq.encode(&ds.vecs, n).unwrap();
    let b_build = t0.elapsed().as_secs_f64();
    let b_ram = (b_codes.len() * 8 + d * 4) as f64 / (1024.0 * 1024.0);
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        bq.search_with_rescore(
            q,
            &b_codes,
            Some(&ds.vecs),
            Some(&inv_norms),
            Some(&sq_norms),
            n,
            Metric::Cosine,
            k,
            20,
            None,
            None,
        )
        .unwrap()
        .into_iter()
        .map(|(s, _)| s)
        .collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(
        &mut rows,
        "Binary + Rescore (20x)",
        b_build,
        p50,
        p95,
        qps,
        rec,
        b_ram,
    );
    drop((bq, b_codes));

    // 4. IVF (C=128, nprobe=8)
    let t0 = Instant::now();
    let mut ivf = IVFIndex::new(128, 8, Metric::Cosine, 42);
    ivf.train(&ds.vecs, n, d, 12).unwrap();
    let ivf_build = t0.elapsed().as_secs_f64();
    let ivf_ram = ivf.memory_bytes() as f64 / (1024.0 * 1024.0);
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        ivf.search(q, k, Some(8), None, None)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(
        &mut rows,
        "IVF (C=128, np=8)",
        ivf_build,
        p50,
        p95,
        qps,
        rec,
        ivf_ram,
    );
    drop(ivf);

    // 5. IVF-PQ (C=128, nprobe=8, M=pq_m)
    let t0 = Instant::now();
    let mut ivfpq = IVFPQIndex::new(128, 8, Some(pq_m), 256, Metric::Cosine, 42);
    ivfpq.train(&ds.vecs, n, d, 12, 12).unwrap();
    let ipq_build = t0.elapsed().as_secs_f64();
    let ipq_ram = ivfpq.memory_bytes() as f64 / (1024.0 * 1024.0);
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        ivfpq
            .search(q, k, Some(8), None, None)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(
        &mut rows,
        &format!("IVF-PQ (C=128, np=8, M={pq_m})"),
        ipq_build,
        p50,
        p95,
        qps,
        rec,
        ipq_ram,
    );
    drop(ivfpq);

    // 6. Pure-Rust HNSW (M=16, efC=128, efS=64)
    let t0 = Instant::now();
    let mut hnsw = HNSWIndex::new(d, Metric::Cosine, 16, 128, 64, 42).unwrap();
    hnsw.add_batch(&ds.vecs, n, 0).unwrap();
    let hnsw_build = t0.elapsed().as_secs_f64();
    let hnsw_ram = hnsw.memory_bytes() as f64 / (1024.0 * 1024.0);
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        hnsw.search(q, k, Some(64), None)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(
        &mut rows,
        "HNSW (M=16, efS=64)",
        hnsw_build,
        p50,
        p95,
        qps,
        rec,
        hnsw_ram,
    );
    drop(hnsw);

    // 7. DiskIndex (Out-of-Core, C=128, nprobe=8)
    let d_vec = work_dir.join(format!("bench_{n}_{d}.hdbdisk"));
    let d_meta = work_dir.join(format!("bench_{n}_{d}.hdbdisk.meta"));
    let t0 = Instant::now();
    let mut disk = DiskIndex::new(128, 8, Metric::Cosine, StorageDType::Float32, 42);
    disk.build(&ds.vecs, n, d, Some(&d_vec), Some(&d_meta), 1, 12)
        .unwrap();
    let disk_build = t0.elapsed().as_secs_f64();
    let disk_ram = disk.ram_bytes() as f64 / (1024.0 * 1024.0);
    let (p50, p95, qps, res) = bench_single_queries(&ds.queries, n_q, d, 5, |q| {
        disk.search(q, k, Some(8), None, None)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    });
    let rec = compute_recall(&res, &ds.gt, ds.gt_k, k);
    push_row(
        &mut rows,
        "DiskIndex (C=128, np=8)",
        disk_build,
        p50,
        p95,
        qps,
        rec,
        disk_ram,
    );
    drop(disk);
    let _ = fs::remove_file(&d_vec);
    let _ = fs::remove_file(&d_meta);

    println!(
        "{{\"simd\":\"{}\",\"results\":[{}]}}",
        SimdCapabilities::detect().summary(),
        rows.join(",")
    );
}

fn run_suite2(data_path: &Path) {
    let ds = load_vec_dataset(data_path);
    let n = ds.n_vecs;
    let d = ds.dim;
    let q_cnt = ds.n_queries;
    let ids: Vec<String> = (0..n).map(|i| format!("v{i}")).collect();
    let q_refs: Vec<&[f32]> = (0..q_cnt).map(|i| &ds.queries[i * d..(i + 1) * d]).collect();

    let mut rows = Vec::new();
    let configs = [
        ("Flat Float32", IndexType::Flat, 16),
        ("IVF (C=128, np=8)", IndexType::Ivf, 16),
        ("IVF-PQ (C=128, np=8, M=16)", IndexType::IvfPq, 16),
        ("HNSW (M=16, efS=64)", IndexType::Hnsw, 16),
    ];

    for (label, idx_t, pq_m) in configs {
        let mut params = IndexParams::default();
        params.n_clusters = 128;
        params.nprobe = 8;
        params.pq_subvectors = Some(pq_m);
        params.pq_centroids = 256;
        params.ivf_iter = 12;
        params.pq_iter = 12;
        params.hnsw_m = 16;
        params.hnsw_ef_construction = 128;
        params.hnsw_ef_search = 64;
        let cfg = CollectionConfig::new(d, Metric::Cosine)
            .with_index(idx_t)
            .with_params(params);
        let col = Collection::in_memory("batch", cfg).unwrap();
        col.add_batch(ids.clone(), &ds.vecs, None, None, None)
            .unwrap();
        col.rebuild_index().unwrap();

        // Warmup
        let _ = col.batch_search(&q_refs[..8.min(q_cnt)], 10, None, 1).unwrap();

        let mut base_qps = 0.0f64;
        for threads in [1usize, 4, 8] {
            let mut times = Vec::with_capacity(3);
            for _ in 0..3 {
                let t0 = Instant::now();
                let out = col.batch_search(&q_refs, 10, None, threads).unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(out.len(), q_cnt);
                times.push(ms);
            }
            times.sort_by(|a, b| a.total_cmp(b));
            let med_ms = times[1];
            let qps = (q_cnt as f64 * 1000.0) / med_ms.max(1e-9);
            if threads == 1 {
                base_qps = qps;
            }
            let speedup = qps / base_qps.max(1e-9);
            rows.push(format!(
                "{{\"workload\":\"{}\",\"n_queries\":{},\"threads\":{},\"batch_ms\":{:.3},\"qps\":{:.1},\"speedup\":{:.2}}}",
                json_escape(label),
                q_cnt,
                threads,
                med_ms,
                qps,
                speedup
            ));
        }
    }

    println!("{{\"results\":[{}]}}", rows.join(","));
}

fn run_suite3(data_path: &Path) {
    let ds = load_hybrid_dataset(data_path);
    let n = ds.n_docs;
    let d = ds.dim;
    let ids: Vec<String> = (0..n).map(|i| format!("doc_{i}")).collect();
    let docs_opt: Vec<Option<String>> = ds.docs.iter().map(|s| Some(s.clone())).collect();

    let mut params = IndexParams::default();
    params.hnsw_m = 16;
    params.hnsw_ef_construction = 128;
    params.hnsw_ef_search = 64;
    let cfg = CollectionConfig::new(d, Metric::Cosine)
        .with_index(IndexType::Hnsw)
        .with_params(params);
    let col = Collection::in_memory("hybrid_kb", cfg).unwrap();
    let t_build = Instant::now();
    col.add_batch(ids, &ds.doc_vecs, Some(docs_opt), None, None)
        .unwrap();
    col.rebuild_index().unwrap();
    col.compile_bm25();
    let build_s = t_build.elapsed().as_secs_f64();

    // Warmup
    let _ = col.search_raw_slots(&ds.q_vecs[..d], 10).unwrap();
    let _ = col.bm25_search(&ds.q_texts[0], 10, None).unwrap();
    let _ = col
        .hybrid_raw_slots(&ds.q_vecs[..d], &ds.q_texts[0], 10, 60)
        .unwrap();

    let mut rows = Vec::new();
    let mut bench_mode = |name: &str, f: &dyn Fn(usize) -> Vec<usize>| {
        let mut lats = Vec::with_capacity(ds.n_queries);
        let mut hit1 = 0usize;
        let mut hit10 = 0usize;
        for qi in 0..ds.n_queries {
            let target = ds.targets[qi] as usize;
            let t0 = Instant::now();
            let got = f(qi);
            lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            if got.first() == Some(&target) {
                hit1 += 1;
            }
            if got.iter().take(10).any(|&s| s == target) {
                hit10 += 1;
            }
        }
        let mean_ms = lats.iter().sum::<f64>() / ds.n_queries.max(1) as f64;
        lats.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&lats, 50.0);
        let p95 = percentile(&lats, 95.0);
        let qps = 1000.0 / mean_ms.max(1e-9);
        rows.push(format!(
            "{{\"mode\":\"{}\",\"p50_ms\":{:.4},\"p95_ms\":{:.4},\"qps\":{:.1},\"hit_at_1\":{:.4},\"hit_at_10\":{:.4}}}",
            json_escape(name),
            p50,
            p95,
            qps,
            hit1 as f64 / ds.n_queries as f64,
            hit10 as f64 / ds.n_queries as f64
        ));
    };

    bench_mode("Dense-Only (HNSW)", &|qi| {
        col.search_raw_slots(&ds.q_vecs[qi * d..(qi + 1) * d], 10)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    });
    bench_mode("BM25-Only (Turkish Okapi BM25)", &|qi| {
        col.bm25_search(&ds.q_texts[qi], 10, None)
            .unwrap()
            .into_iter()
            .filter_map(|r| r.id.strip_prefix("doc_").and_then(|s| s.parse::<usize>().ok()))
            .collect()
    });
    bench_mode("Hybrid (Dense + BM25, RRF)", &|qi| {
        col.hybrid_raw_slots(&ds.q_vecs[qi * d..(qi + 1) * d], &ds.q_texts[qi], 10, 60)
            .unwrap()
            .into_iter()
            .map(|(s, _)| s)
            .collect()
    });

    println!(
        "{{\"n_docs\":{},\"build_s\":{:.3},\"results\":[{}]}}",
        n,
        build_s,
        rows.join(",")
    );
}

fn run_lifecycle_build(data_path: &Path, db_dir: &Path, index_str: &str) {
    let ds = load_vec_dataset(data_path);
    if db_dir.exists() {
        let _ = fs::remove_dir_all(db_dir);
    }
    let idx_type = match index_str {
        "disk" => IndexType::Disk,
        _ => IndexType::Flat,
    };
    let mut params = IndexParams::default();
    params.n_clusters = 128;
    params.nprobe = 8;
    params.wal_sync = WalSyncMode::Normal;
    let cfg = CollectionConfig::new(ds.dim, Metric::Cosine)
        .with_index(idx_type)
        .with_params(params);

    let db = HisamDB::open(db_dir).unwrap();
    let col = db.create_collection("lc", cfg).unwrap();
    let ids: Vec<String> = (0..ds.n_vecs).map(|i| format!("v{i}")).collect();

    let t_ingest = Instant::now();
    col.add_batch(ids, &ds.vecs, None, None, None).unwrap();
    let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;
    let ingest_vps = ds.n_vecs as f64 / (ingest_ms / 1000.0).max(1e-9);

    let t_save = Instant::now();
    col.save().unwrap();
    let save_ms = t_save.elapsed().as_secs_f64() * 1000.0;

    let disk_mb = dir_size_bytes(db_dir) as f64 / (1024.0 * 1024.0);
    let peak_rss_mb = peak_rss_bytes() as f64 / (1024.0 * 1024.0);

    println!(
        "{{\"index\":\"{}\",\"n_vectors\":{},\"dim\":{},\"ingest_ms\":{:.2},\"ingest_vps\":{:.1},\"save_ms\":{:.2},\"disk_mb\":{:.2},\"build_peak_rss_mb\":{:.2}}}",
        index_str, ds.n_vecs, ds.dim, ingest_ms, ingest_vps, save_ms, disk_mb, peak_rss_mb
    );
}

fn read_first_query(path: &Path) -> Vec<f32> {
    use std::io::{Seek, SeekFrom};
    let mut f = File::open(path).expect("failed to open dataset for query");
    let mut hdr = [0u8; 24];
    f.read_exact(&mut hdr).expect("failed to read header");
    assert!(&hdr[0..8] == b"HDBBDS01", "invalid dataset magic");
    let n_vecs = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as u64;
    let dim = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    let q_offset = 24u64 + n_vecs * (dim as u64) * 4;
    f.seek(SeekFrom::Start(q_offset)).expect("seek query failed");
    let mut qbuf = vec![0u8; dim * 4];
    f.read_exact(&mut qbuf).expect("read query failed");
    qbuf.chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

fn run_lifecycle_reload(data_path: &Path, db_dir: &Path, index_str: &str) {
    let q0 = read_first_query(data_path);
    let t_reload = Instant::now();
    let db = HisamDB::open(db_dir).unwrap();
    let col = db.get_collection("lc").unwrap();
    let reload_ms = t_reload.elapsed().as_secs_f64() * 1000.0;

    // Run 1 verification query to warm disk handle / verify alive
    let _ = col.search(&q0, 10).unwrap();
    let rss_mb = current_rss_bytes() as f64 / (1024.0 * 1024.0);
    let stats = col.stats();
    let internal_ram_mb = (stats.vector_ram_bytes + stats.index_ram_bytes + stats.quantized_ram_bytes)
        as f64
        / (1024.0 * 1024.0);

    // Measure 50 single Tombstone + WAL deletes (cleanly in fresh process)
    let mut del_us = Vec::with_capacity(50);
    for i in 0..50 {
        let id = format!("v{}", i * 100);
        let t0 = Instant::now();
        let removed = col.delete(&[id.as_str()]).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        assert_eq!(removed, 1);
        del_us.push(us);
    }
    del_us.sort_by(|a, b| a.total_cmp(b));
    let del_p50_us = percentile(&del_us, 50.0);
    let del_p95_us = percentile(&del_us, 95.0);

    let t_compact = Instant::now();
    let reclaimed = col.compact().unwrap();
    let compact_ms = t_compact.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(reclaimed, 50);

    println!(
        "{{\"index\":\"{}\",\"reload_ms\":{:.2},\"process_rss_mb\":{:.2},\"internal_ram_mb\":{:.2},\"delete_p50_us\":{:.2},\"delete_p95_us\":{:.2},\"delete_p50_ms\":{:.4},\"compact_ms\":{:.2}}}",
        index_str,
        reload_ms,
        rss_mb,
        internal_ram_mb,
        del_p50_us,
        del_p95_us,
        del_p50_us / 1000.0,
        compact_ms
    );
}

fn run_cold_disk(data_path: &Path, clusters: usize, nprobe: usize, work_dir: &Path) {
    let ds = load_vec_dataset(data_path);
    fs::create_dir_all(work_dir).unwrap();
    let n = ds.n_vecs;
    let d = ds.dim;
    let n_q = ds.n_queries;
    let gt_k = ds.gt_k;
    let queries = ds.queries;
    let gt = ds.gt;
    let k = 10usize;

    let d_vec = work_dir.join(format!("cold_{n}_{d}.hdbdisk"));
    let d_meta = work_dir.join(format!("cold_{n}_{d}.hdbdisk.meta"));
    let _ = fs::remove_file(&d_vec);
    let _ = fs::remove_file(&d_meta);

    let t_build = Instant::now();
    let mut builder = DiskIndex::new(clusters, nprobe, Metric::Cosine, StorageDType::Float32, 42);
    builder
        .build(&ds.vecs, n, d, Some(&d_vec), Some(&d_meta), 1, 12)
        .unwrap();
    let build_s = t_build.elapsed().as_secs_f64();
    let file_size_mb = fs::metadata(&d_vec).unwrap().len() as f64 / (1024.0 * 1024.0);
    drop(builder);
    drop(ds.vecs);

    // 1. Warm OS Page Cache (buffered positional I/O + 5 warmup queries)
    let (warm, _) = DiskIndex::load(&d_vec, &d_meta).unwrap();
    let index_ram_mb = warm.ram_bytes() as f64 / (1024.0 * 1024.0);
    for qi in 0..5.min(n_q) {
        let _ = warm
            .search(&queries[qi * d..(qi + 1) * d], k, Some(nprobe), None, None)
            .unwrap();
    }
    warm.reset_bytes_read();
    let mut warm_lats = Vec::with_capacity(n_q);
    let mut warm_res = Vec::with_capacity(n_q);
    let t_warm_all = Instant::now();
    for qi in 0..n_q {
        let q = &queries[qi * d..(qi + 1) * d];
        let t0 = Instant::now();
        let hits = warm.search(q, k, Some(nprobe), None, None).unwrap();
        warm_lats.push(t0.elapsed().as_secs_f64() * 1000.0);
        warm_res.push(hits.into_iter().map(|(s, _)| s).collect());
    }
    let warm_elapsed = t_warm_all.elapsed().as_secs_f64();
    let warm_avg_mb = warm.bytes_read_total() as f64 / (n_q.max(1) as f64 * 1024.0 * 1024.0);
    let warm_mean = warm_lats.iter().sum::<f64>() / n_q.max(1) as f64;
    warm_lats.sort_by(|a, b| a.total_cmp(b));
    let warm_p50 = percentile(&warm_lats, 50.0);
    let warm_p95 = percentile(&warm_lats, 95.0);
    let warm_qps = n_q as f64 / warm_elapsed.max(1e-9);
    let warm_recall = compute_recall(&warm_res, &gt, gt_k, k);
    drop(warm);

    // 2. True Cold-Cache Direct I/O (FILE_FLAG_NO_BUFFERING / O_DIRECT, ZERO warmups)
    let (cold, _) = DiskIndex::load_direct(&d_vec, &d_meta).unwrap();
    let direct_io = cold.is_direct_io();
    cold.reset_bytes_read();
    let mut cold_lats = Vec::with_capacity(n_q);
    let mut cold_res = Vec::with_capacity(n_q);
    let t_cold_all = Instant::now();
    for qi in 0..n_q {
        let q = &queries[qi * d..(qi + 1) * d];
        let t0 = Instant::now();
        let hits = cold.search(q, k, Some(nprobe), None, None).unwrap();
        cold_lats.push(t0.elapsed().as_secs_f64() * 1000.0);
        cold_res.push(hits.into_iter().map(|(s, _)| s).collect());
    }
    let cold_elapsed = t_cold_all.elapsed().as_secs_f64();
    let avg_mb_read = cold.bytes_read_total() as f64 / (n_q.max(1) as f64 * 1024.0 * 1024.0);
    let cold_mean = cold_lats.iter().sum::<f64>() / n_q.max(1) as f64;
    cold_lats.sort_by(|a, b| a.total_cmp(b));
    let cold_p50 = percentile(&cold_lats, 50.0);
    let cold_p95 = percentile(&cold_lats, 95.0);
    let cold_qps = n_q as f64 / cold_elapsed.max(1e-9);
    let cold_recall = compute_recall(&cold_res, &gt, gt_k, k);
    drop(cold);

    let _ = fs::remove_file(&d_vec);
    let _ = fs::remove_file(&d_meta);

    println!(
        "{{\"n_vectors\":{},\"dim\":{},\"n_queries\":{},\"clusters\":{},\"nprobe\":{},\"direct_io\":{},\"build_s\":{:.3},\"index_ram_mb\":{:.2},\"file_size_mb\":{:.2},\"warm_p50_ms\":{:.4},\"warm_p95_ms\":{:.4},\"warm_mean_ms\":{:.4},\"warm_qps\":{:.1},\"warm_recall_at_10\":{:.4},\"warm_avg_mb_read\":{:.3},\"cold_p50_ms\":{:.4},\"cold_p95_ms\":{:.4},\"cold_mean_ms\":{:.4},\"cold_qps\":{:.1},\"cold_recall_at_10\":{:.4},\"avg_mb_read_per_query\":{:.3}}}",
        n,
        d,
        n_q,
        clusters,
        nprobe,
        direct_io,
        build_s,
        index_ram_mb,
        file_size_mb,
        warm_p50,
        warm_p95,
        warm_mean,
        warm_qps,
        warm_recall,
        warm_avg_mb,
        cold_p50,
        cold_p95,
        cold_mean,
        cold_qps,
        cold_recall,
        avg_mb_read
    );
}

struct BeirDataset {
    n_docs: usize,
    n_queries: usize,
    dim: usize,
    doc_vecs: Vec<f32>,
    q_vecs: Vec<f32>,
    docs: Vec<String>,
    q_texts: Vec<String>,
}

fn load_beir_dataset(path: &Path) -> BeirDataset {
    let mut f = File::open(path).expect("failed to open BEIR dataset");
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).expect("failed to read BEIR dataset");
    assert!(&buf[0..8] == b"HDBBEIR1", "invalid BEIR dataset magic");
    let mut pos = 8;
    let n_docs = read_u32_le(&buf, &mut pos) as usize;
    let n_queries = read_u32_le(&buf, &mut pos) as usize;
    let dim = read_u32_le(&buf, &mut pos) as usize;

    let dv_bytes = n_docs * dim * 4;
    let doc_vecs: Vec<f32> = buf[pos..pos + dv_bytes]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += dv_bytes;

    let qv_bytes = n_queries * dim * 4;
    let q_vecs: Vec<f32> = buf[pos..pos + qv_bytes]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    pos += qv_bytes;

    let mut docs = Vec::with_capacity(n_docs);
    for _ in 0..n_docs {
        let len = read_u32_le(&buf, &mut pos) as usize;
        docs.push(std::str::from_utf8(&buf[pos..pos + len]).unwrap().to_owned());
        pos += len;
    }

    let mut q_texts = Vec::with_capacity(n_queries);
    for _ in 0..n_queries {
        let len = read_u32_le(&buf, &mut pos) as usize;
        q_texts.push(std::str::from_utf8(&buf[pos..pos + len]).unwrap().to_owned());
        pos += len;
    }

    BeirDataset {
        n_docs,
        n_queries,
        dim,
        doc_vecs,
        q_vecs,
        docs,
        q_texts,
    }
}

fn run_beir(data_path: &Path) {
    let ds = load_beir_dataset(data_path);
    let n = ds.n_docs;
    let d = ds.dim;
    let ids: Vec<String> = (0..n).map(|i| format!("doc_{i}")).collect();
    let docs_opt: Vec<Option<String>> = ds.docs.iter().map(|s| Some(s.clone())).collect();

    let mut params = IndexParams::default();
    params.bm25_k1 = 1.5;
    params.bm25_b = 0.75;
    let cfg = CollectionConfig::new(d, Metric::Cosine)
        .with_index(IndexType::Flat)
        .with_params(params);
    let col = Collection::in_memory("beir_scifact", cfg).unwrap();

    let t_build = Instant::now();
    col.add_batch(ids, &ds.doc_vecs, Some(docs_opt), None, None)
        .unwrap();
    col.compile_bm25();
    let build_s = t_build.elapsed().as_secs_f64();

    // Warmup
    let _ = col.search(&ds.q_vecs[..d], 10).unwrap();
    let _ = col.bm25_search(&ds.q_texts[0], 10, None).unwrap();
    let _ = col
        .hybrid_search(
            Some(&ds.q_vecs[..d]),
            Some(&ds.q_texts[0]),
            None,
            10,
            0.5,
            0.5,
            FusionMethod::Rrf { k: 60 },
            None,
        )
        .unwrap();

    let mut rows = Vec::new();
    let mut bench_mode = |mode_name: &str, f: &dyn Fn(usize) -> Vec<u32>| {
        let mut lats = Vec::with_capacity(ds.n_queries);
        let mut top10_all = Vec::with_capacity(ds.n_queries);
        for qi in 0..ds.n_queries {
            let t0 = Instant::now();
            let hits = f(qi);
            lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            top10_all.push(hits);
        }
        let mean_ms = lats.iter().sum::<f64>() / ds.n_queries.max(1) as f64;
        lats.sort_by(|a, b| a.total_cmp(b));
        let p50 = percentile(&lats, 50.0);
        let p95 = percentile(&lats, 95.0);
        let qps = 1000.0 / mean_ms.max(1e-9);
        let top10_json: Vec<String> = top10_all
            .iter()
            .map(|lst| {
                let s: Vec<String> = lst.iter().map(|v| v.to_string()).collect();
                format!("[{}]", s.join(","))
            })
            .collect();
        rows.push(format!(
            "{{\"mode\":\"{}\",\"p50_ms\":{:.4},\"p95_ms\":{:.4},\"mean_ms\":{:.4},\"qps\":{:.1},\"top10\":[{}]}}",
            json_escape(mode_name),
            p50,
            p95,
            mean_ms,
            qps,
            top10_json.join(",")
        ));
    };

    let parse_ids = |res: Vec<hisamdb::SearchResult>| -> Vec<u32> {
        res.into_iter()
            .filter_map(|r| r.id.strip_prefix("doc_").and_then(|s| s.parse::<u32>().ok()))
            .collect()
    };

    bench_mode("Dense-Only (all-MiniLM-L6-v2)", &|qi| {
        parse_ids(col.search(&ds.q_vecs[qi * d..(qi + 1) * d], 10).unwrap())
    });
    bench_mode("BM25-Only (Okapi BM25)", &|qi| {
        parse_ids(col.bm25_search(&ds.q_texts[qi], 10, None).unwrap())
    });
    bench_mode("Hybrid (Dense + BM25, RRF k=60)", &|qi| {
        parse_ids(
            col.hybrid_search(
                Some(&ds.q_vecs[qi * d..(qi + 1) * d]),
                Some(&ds.q_texts[qi]),
                None,
                10,
                0.5,
                0.5,
                FusionMethod::Rrf { k: 60 },
                None,
            )
            .unwrap(),
        )
    });
    bench_mode("Hybrid (Dense + BM25, Min-Max)", &|qi| {
        parse_ids(
            col.hybrid_search(
                Some(&ds.q_vecs[qi * d..(qi + 1) * d]),
                Some(&ds.q_texts[qi]),
                None,
                10,
                0.5,
                0.5,
                FusionMethod::MinMax,
                None,
            )
            .unwrap(),
        )
    });
    bench_mode("Hybrid (Dense + BM25, Z-Score)", &|qi| {
        parse_ids(
            col.hybrid_search(
                Some(&ds.q_vecs[qi * d..(qi + 1) * d]),
                Some(&ds.q_texts[qi]),
                None,
                10,
                0.5,
                0.5,
                FusionMethod::ZScore,
                None,
            )
            .unwrap(),
        )
    });

    println!(
        "{{\"n_docs\":{},\"n_queries\":{},\"dim\":{},\"build_s\":{:.3},\"results\":[{}]}}",
        n,
        ds.n_queries,
        d,
        build_s,
        rows.join(",")
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = arg_value(&args, "--mode").unwrap_or_else(|| {
        eprintln!("Usage: hisamdb_bench --mode <suite1|suite2|suite3|lifecycle-build|lifecycle-reload|cold-disk|beir> ...");
        std::process::exit(1);
    });

    match mode.as_str() {
        "suite1" => {
            let data = arg_value(&args, "--data").expect("--data required");
            let pq_m: usize = arg_value(&args, "--pq-m")
                .and_then(|s| s.parse().ok())
                .unwrap_or(16);
            let work = arg_value(&args, "--work-dir").unwrap_or_else(|| ".".into());
            run_suite1(Path::new(&data), pq_m, Path::new(&work));
        }
        "suite2" => {
            let data = arg_value(&args, "--data").expect("--data required");
            run_suite2(Path::new(&data));
        }
        "suite3" => {
            let data = arg_value(&args, "--data").expect("--data required");
            run_suite3(Path::new(&data));
        }
        "lifecycle-build" => {
            let data = arg_value(&args, "--data").expect("--data required");
            let db_dir = arg_value(&args, "--db-dir").expect("--db-dir required");
            let idx = arg_value(&args, "--index").unwrap_or_else(|| "flat".into());
            run_lifecycle_build(Path::new(&data), Path::new(&db_dir), &idx);
        }
        "lifecycle-reload" => {
            let data = arg_value(&args, "--data").expect("--data required");
            let db_dir = arg_value(&args, "--db-dir").expect("--db-dir required");
            let idx = arg_value(&args, "--index").unwrap_or_else(|| "flat".into());
            run_lifecycle_reload(Path::new(&data), Path::new(&db_dir), &idx);
        }
        "cold-disk" => {
            let data = arg_value(&args, "--data").expect("--data required");
            let clusters: usize = arg_value(&args, "--clusters")
                .and_then(|s| s.parse().ok())
                .unwrap_or(128);
            let nprobe: usize = arg_value(&args, "--nprobe")
                .and_then(|s| s.parse().ok())
                .unwrap_or(8);
            let work = arg_value(&args, "--work-dir").unwrap_or_else(|| ".".into());
            run_cold_disk(Path::new(&data), clusters, nprobe, Path::new(&work));
        }
        "beir" => {
            let data = arg_value(&args, "--data").expect("--data required");
            run_beir(Path::new(&data));
        }
        other => {
            eprintln!("Unknown mode: {other}");
            std::process::exit(1);
        }
    }
}
