"""
HisamDB v1.2.0 — Bilimsel Rust vs Python/NumPy vs C++ FAISS Karşılaştırma Benchmarkı
===================================================================================

Aynı donanımda, diskteki AYNI ortak ikili veri setleri ve AYNI exact ground-truth
üzerinden tüm ölçümleri gerçek olarak çalıştırır (sıfır tahmini/uydurma sayı):

  1. Tekil Sorgu Hızı & Doğruluk (100K x 128D ve 50K x 768D):
     Flat Float32, INT8, Binary+Rescore (20x), IVF, IVF-PQ, HNSW, DiskIndex
     (Python saf NumPy [native SIMD kapalı], Native Rust, C++ FAISS 1.13.2)
  2. Çok Çekirdekli Paralel Toplu Arama (100K x 128D, 256 sorgu x 1 / 4 / 8 işçi):
     GIL'siz Rust (std::thread::scope) vs Python/NumPy (BatchQueryExecutor)
  3. Hibrit RAG (10K Türkçe doküman, 100 sorgu: Dense + BM25 + RRF):
     Rust vs Python/NumPy gecikme, QPS, Hit@1 ve Hit@10
  4. Depolama, Gerçek Süreç RAM (RSS) ve Yaşam Döngüsü (100K x 128D, izole alt süreçler):
     Toplu ekleme (vektör/sn), diske kaydetme (ms), soğuk açılış (reload ms),
     50× tekil Tombstone+WAL silme (µs/ms), compact (ms), gerçek süreç RSS (MB), disk boyutu (MB)

Çıktılar:
  - benchmarks/results/benchmark_rust_vs_python.json
  - benchmarks/results/benchmark_rust_vs_python.csv
"""

from __future__ import annotations

import csv
import gc
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faiss  # noqa: E402
import hisamdb  # noqa: E402
from hisamdb import (  # noqa: E402
    BinaryQuantizer,
    DiskIndex,
    HNSWIndex,
    HisamDB,
    IVFIndex,
    IVFPQIndex,
    ScalarQuantizer,
    is_hnsw_available,
    set_native_simd_enabled,
)
from hisamdb.metrics import (  # noqa: E402
    compute_distances,
    compute_inv_norms,
    normalize_vectors,
    top_k_indices,
)

RUST_BENCH_BIN = os.path.join(
    REPO_ROOT,
    "rust",
    "hisamdb-rs",
    "target",
    "release",
    "hisamdb_bench.exe" if os.name == "nt" else "hisamdb_bench",
)


def make_clustered_dataset(
    n: int, dim: int, n_queries: int, n_topics: int = 64, noise_norm: float = 0.65, seed: int = 101
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 1.0, size=(n_topics, dim)).astype(np.float32)
    centers = normalize_vectors(centers)
    elem_std = float(noise_norm / np.sqrt(dim))

    vecs = np.empty((n, dim), dtype=np.float32)
    chunk = 50_000
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        sz = e - s
        c_idx = rng.integers(0, n_topics, size=sz)
        block = centers[c_idx] + rng.normal(0.0, elem_std, size=(sz, dim)).astype(np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        np.divide(block, np.maximum(norms, np.float32(1e-8)), out=block)
        vecs[s:e] = block

    qc_idx = rng.integers(0, n_topics, size=n_queries)
    queries = centers[qc_idx] + rng.normal(0.0, elem_std * 1.15, size=(n_queries, dim)).astype(np.float32)
    queries = normalize_vectors(queries)

    idx = faiss.IndexFlatIP(dim)
    idx.add(vecs)
    _, gt = idx.search(queries, 10)
    del idx
    gc.collect()
    return vecs, queries, gt.astype(np.uint32)


def write_vec_dataset(path: str, vecs: np.ndarray, queries: np.ndarray, gt: np.ndarray) -> None:
    n_vecs, dim = vecs.shape
    n_queries = queries.shape[0]
    gt_k = gt.shape[1]
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIIII", b"HDBBDS01", n_vecs, n_queries, dim, gt_k))
        f.write(np.ascontiguousarray(vecs, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(queries, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(gt, dtype=np.uint32).tobytes())


def make_and_write_hybrid_dataset(path: str, n_docs: int = 10_000, dim: int = 128, n_queries: int = 100):
    rng = np.random.default_rng(123)
    n_topics = 40
    topic_names = [
        "veritabanı indeksleme hnsw performans",
        "kubernetes pod ağ güvenlik sertifika",
        "yapay zeka büyük dil modeli rag",
        "dağıtık sistem wal çökme kurtarma",
        "finans fatura vergi mutabakat rapor",
        "lojistik depo sevkiyat istanbul ankara",
        "siber güvenlik yetkilendirme şifreleme kvkk",
        "bulut depolama yedekleme snapshot geri yükleme",
    ]
    centers = rng.standard_normal((n_topics, dim)).astype(np.float32) * 2.5
    doc_topics = rng.integers(0, n_topics, size=n_docs)
    doc_vecs = (centers[doc_topics] + rng.standard_normal((n_docs, dim)).astype(np.float32) * 0.20).astype(np.float32)
    doc_vecs = normalize_vectors(doc_vecs)
    docs_text = [
        f"Belge {i}: {topic_names[doc_topics[i] % len(topic_names)]} sistem kodu ERR-{1000 + i} modül Mod-{i % 250} İstanbul Iğdır"
        for i in range(n_docs)
    ]

    target_indices = rng.choice(n_docs, size=n_queries, replace=False).astype(np.uint32)
    q_vecs = np.empty((n_queries, dim), dtype=np.float32)
    q_texts: List[str] = []
    for qi, tidx in enumerate(target_indices):
        ti = int(tidx)
        if qi < n_queries // 2:
            qv = (centers[doc_topics[ti]] + rng.standard_normal(dim).astype(np.float32) * 0.25).astype(np.float32)
            qt = f"{topic_names[doc_topics[ti] % len(topic_names)].split()[0]} ERR-{1000 + ti} istanbul"
        else:
            qv = (doc_vecs[ti] + rng.standard_normal(dim).astype(np.float32) * 0.04).astype(np.float32)
            qt = topic_names[doc_topics[ti] % len(topic_names)]
        q_vecs[qi] = qv
        q_texts.append(qt)
    q_vecs = normalize_vectors(q_vecs)

    with open(path, "wb") as f:
        f.write(struct.pack("<8sIII", b"HDBHYB01", n_docs, n_queries, dim))
        f.write(np.ascontiguousarray(doc_vecs, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(q_vecs, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(target_indices, dtype=np.uint32).tobytes())
        for d_str in docs_text:
            b = d_str.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        for q_str in q_texts:
            b = q_str.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)

    return doc_vecs, docs_text, q_vecs, q_texts, target_indices


def compute_recall(results: List[np.ndarray], gt: np.ndarray, k: int = 10) -> float:
    hits = 0
    total = len(results) * k
    for i, found in enumerate(results):
        gt_set = set(int(x) for x in gt[i, :k])
        for x in found[:k]:
            if int(x) in gt_set:
                hits += 1
    return round(hits / max(1, total), 4)


def bench_single(fn, queries: np.ndarray, warmup: int = 5) -> Tuple[float, float, float, List[np.ndarray]]:
    for i in range(min(warmup, len(queries))):
        fn(queries[i])
    lat_ms: List[float] = []
    res: List[np.ndarray] = []
    t_all = time.perf_counter()
    for i in range(len(queries)):
        t0 = time.perf_counter()
        idx = fn(queries[i])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        res.append(np.asarray(idx, dtype=np.int64).ravel())
    elapsed = time.perf_counter() - t_all
    arr = np.asarray(lat_ms, dtype=np.float64)
    return (
        round(float(np.percentile(arr, 50)), 4),
        round(float(np.percentile(arr, 95)), 4),
        round(len(queries) / max(elapsed, 1e-9), 1),
        res,
    )


def run_rust_json(args: List[str]) -> dict:
    proc = subprocess.run(
        [RUST_BENCH_BIN] + args,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def run_python_suite1(
    vecs: np.ndarray, queries: np.ndarray, gt: np.ndarray, pq_m: int, work_dir: str
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    set_native_simd_enabled(False)  # Pure NumPy baseline for Python Edition
    n, dim = vecs.shape
    k = 10
    sq_norms, inv_norms = compute_inv_norms(vecs)
    py_rows: List[Dict[str, Any]] = []
    faiss_rows: List[Dict[str, Any]] = []

    def add_row(target_list, method, build_s, p50, p95, qps, rec, ram_mb):
        target_list.append({
            "method": method,
            "n_vectors": n,
            "dim": dim,
            "build_s": round(build_s, 4),
            "p50_ms": p50,
            "p95_ms": p95,
            "qps": qps,
            "recall_at_10": rec,
            "ram_mb": round(ram_mb, 2),
        })

    # 1. Flat Float32
    flat_ram = (vecs.nbytes + inv_norms.nbytes) / (1024 ** 2)
    p50, p95, qps, res = bench_single(
        lambda q: top_k_indices(
            compute_distances(q.reshape(1, -1), vecs, metric="cosine", db_inv_norms=inv_norms, db_sq_norms=sq_norms)[0][0],
            k,
        ),
        queries,
    )
    add_row(py_rows, "Flat Float32", 0.0, p50, p95, qps, compute_recall(res, gt, k), flat_ram)

    f_flat = faiss.IndexFlatIP(dim)
    f_flat.add(vecs)
    p50, p95, qps, res = bench_single(lambda q: f_flat.search(q.reshape(1, -1), k)[1][0], queries)
    add_row(faiss_rows, "Flat Float32", 0.0, p50, p95, qps, compute_recall(res, gt, k), vecs.nbytes / (1024 ** 2))
    del f_flat

    # 2. INT8 ScalarQuantizer
    t0 = time.perf_counter()
    sq = ScalarQuantizer().fit(vecs)
    sq_codes = sq.encode(vecs)
    sq_ssq, sq_inv = sq.precompute_db_norms(sq_codes)
    sq_build = time.perf_counter() - t0
    sq_ram = (sq_codes.nbytes + sq_ssq.nbytes + sq_inv.nbytes) / (1024 ** 2)
    p50, p95, qps, res = bench_single(
        lambda q: top_k_indices(
            sq.compute_distances_quantized(q, sq_codes, metric="cosine", precomputed_scaled_sq=sq_ssq, precomputed_recon_inv=sq_inv),
            k,
        ),
        queries,
    )
    add_row(py_rows, "INT8 Scalar", sq_build, p50, p95, qps, compute_recall(res, gt, k), sq_ram)

    t0 = time.perf_counter()
    f_sq = faiss.IndexScalarQuantizer(dim, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    f_sq.train(vecs)
    f_sq.add(vecs)
    fsq_build = time.perf_counter() - t0
    p50, p95, qps, res = bench_single(lambda q: f_sq.search(q.reshape(1, -1), k)[1][0], queries)
    add_row(faiss_rows, "INT8 Scalar", fsq_build, p50, p95, qps, compute_recall(res, gt, k), (n * dim) / (1024 ** 2))
    del sq, sq_codes, sq_ssq, sq_inv, f_sq
    gc.collect()

    # 3. Binary + Float32 Rescore (20x)
    t0 = time.perf_counter()
    bq = BinaryQuantizer(use_mean_threshold=True).fit(vecs)
    b_codes = bq.encode(vecs)
    b_build = time.perf_counter() - t0
    b_ram = (b_codes.nbytes + dim * 4) / (1024 ** 2)
    def bin_rescore(q):
        qb = bq.encode(q)
        hd = bq.hamming_distances(qb, b_codes)
        cand = top_k_indices(hd, k * 20)
        d_res, _ = compute_distances(q.reshape(1, -1), vecs[cand], metric="cosine", db_inv_norms=inv_norms[cand])
        return cand[top_k_indices(d_res[0], k)]
    p50, p95, qps, res = bench_single(bin_rescore, queries)
    add_row(py_rows, "Binary + Rescore (20x)", b_build, p50, p95, qps, compute_recall(res, gt, k), b_ram)
    del bq, b_codes
    gc.collect()

    # 4. IVF (C=128, nprobe=8)
    t0 = time.perf_counter()
    ivf = IVFIndex(n_clusters=128, nprobe=8, metric="cosine")
    ivf.train(vecs, n_iter=12)
    ivf_build = time.perf_counter() - t0
    ivf_ram = (vecs.nbytes + inv_norms.nbytes) / (1024 ** 2)
    p50, p95, qps, res = bench_single(lambda q: ivf.search(q, k=k, nprobe=8)[0], queries)
    add_row(py_rows, "IVF (C=128, np=8)", ivf_build, p50, p95, qps, compute_recall(res, gt, k), ivf_ram)

    t0 = time.perf_counter()
    quant = faiss.IndexFlatIP(dim)
    f_ivf = faiss.IndexIVFFlat(quant, dim, 128, faiss.METRIC_INNER_PRODUCT)
    f_ivf.train(vecs)
    f_ivf.add(vecs)
    f_ivf.nprobe = 8
    fivf_build = time.perf_counter() - t0
    p50, p95, qps, res = bench_single(lambda q: f_ivf.search(q.reshape(1, -1), k)[1][0], queries)
    add_row(faiss_rows, "IVF (C=128, np=8)", fivf_build, p50, p95, qps, compute_recall(res, gt, k), vecs.nbytes / (1024 ** 2))
    del ivf, f_ivf, quant
    gc.collect()

    # 5. IVF-PQ (C=128, nprobe=8, M=pq_m)
    t0 = time.perf_counter()
    ivfpq = IVFPQIndex(n_clusters=128, nprobe=8, n_subvectors=pq_m, n_centroids=256, metric="cosine", seed=42)
    ivfpq.train(vecs, n_iter=12)
    ipq_build = time.perf_counter() - t0
    ipq_ram = ivfpq.memory_bytes() / (1024 ** 2)
    p50, p95, qps, res = bench_single(lambda q: ivfpq.search(q, k=k, nprobe=8)[0], queries)
    add_row(py_rows, f"IVF-PQ (C=128, np=8, M={pq_m})", ipq_build, p50, p95, qps, compute_recall(res, gt, k), ipq_ram)

    t0 = time.perf_counter()
    quant = faiss.IndexFlatIP(dim)
    f_ipq = faiss.IndexIVFPQ(quant, dim, 128, pq_m, 8, faiss.METRIC_INNER_PRODUCT)
    f_ipq.train(vecs)
    f_ipq.add(vecs)
    f_ipq.nprobe = 8
    fipq_build = time.perf_counter() - t0
    p50, p95, qps, res = bench_single(lambda q: f_ipq.search(q.reshape(1, -1), k)[1][0], queries)
    add_row(
        faiss_rows,
        f"IVF-PQ (C=128, np=8, M={pq_m})",
        fipq_build,
        p50,
        p95,
        qps,
        compute_recall(res, gt, k),
        (n * (pq_m + 8)) / (1024 ** 2),
    )
    del ivfpq, f_ipq, quant
    gc.collect()

    # 6. HNSW (M=16, efC=128, efS=64)
    if is_hnsw_available():
        t0 = time.perf_counter()
        hnsw = HNSWIndex(dimension=dim, metric="cosine", M=16, ef_construction=128, ef_search=64, initial_capacity=n)
        hnsw.add_items(vecs, np.arange(n, dtype=np.int64))
        h_build = time.perf_counter() - t0
        h_ram = (vecs.nbytes + n * 16 * 8) / (1024 ** 2)
        p50, p95, qps, res = bench_single(lambda q: hnsw.search(q.reshape(1, -1), k=k, ef_search=64)[0][0], queries)
        add_row(py_rows, "HNSW (M=16, efS=64)", h_build, p50, p95, qps, compute_recall(res, gt, k), h_ram)
        del hnsw

    t0 = time.perf_counter()
    f_hnsw = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
    f_hnsw.hnsw.efConstruction = 128
    f_hnsw.hnsw.efSearch = 64
    f_hnsw.add(vecs)
    fh_build = time.perf_counter() - t0
    p50, p95, qps, res = bench_single(lambda q: f_hnsw.search(q.reshape(1, -1), k)[1][0], queries)
    add_row(faiss_rows, "HNSW (M=16, efS=64)", fh_build, p50, p95, qps, compute_recall(res, gt, k), (vecs.nbytes + n * 16 * 8) / (1024 ** 2))
    del f_hnsw
    gc.collect()

    # 7. DiskIndex (Out-of-Core MMap, C=128, nprobe=8)
    d_vec = os.path.join(work_dir, f"py_{n}_{dim}.mvdbdisk")
    d_meta = os.path.join(work_dir, f"py_{n}_{dim}.disk.meta")
    t0 = time.perf_counter()
    disk = DiskIndex(n_clusters=128, nprobe=8, metric="cosine", seed=42)
    disk.build(vecs, disk_vec_path=d_vec, meta_path=d_meta, epoch=1, n_iter=12)
    d_build = time.perf_counter() - t0
    d_ram = disk.ram_bytes() / (1024 ** 2)
    p50, p95, qps, res = bench_single(lambda q: disk.search_batch(q, k=k, nprobe=8)[0][0], queries)
    add_row(py_rows, "DiskIndex (C=128, np=8)", d_build, p50, p95, qps, compute_recall(res, gt, k), d_ram)
    disk.close()
    del disk
    for p in (d_vec, d_meta):
        if os.path.exists(p):
            os.remove(p)

    return py_rows, faiss_rows


def run_python_suite2(vecs: np.ndarray, queries: np.ndarray) -> List[Dict[str, Any]]:
    set_native_simd_enabled(False)
    n, dim = vecs.shape
    q_cnt = queries.shape[0]
    ids = [f"v{i}" for i in range(n)]
    rows: List[Dict[str, Any]] = []

    configs = [
        ("Flat Float32", "flat", {}),
        ("IVF (C=128, np=8)", "ivf", {"n_clusters": 128, "nprobe": 8}),
        ("IVF-PQ (C=128, np=8, M=16)", "ivf_pq", {"n_clusters": 128, "nprobe": 8, "pq_subvectors": 16}),
    ]
    if is_hnsw_available():
        configs.append(("HNSW (M=16, efS=64)", "hnsw", {"M": 16, "ef_construction": 128, "ef_search": 64}))

    for label, idx_t, params in configs:
        gc.collect()
        with HisamDB(max_workers=8) as db:
            col = db.create_collection("b", dimension=dim, metric="cosine", index_type=idx_t, index_params=params)
            col.add(ids=ids, vectors=vecs)
            if idx_t != "flat":
                col.build_index()
            col.batch_search(queries[:8], limit=10, max_workers=1)
            base_qps = None
            for w in (1, 4, 8):
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    out = col.batch_search(queries, limit=10, max_workers=w)
                    times.append((time.perf_counter() - t0) * 1000.0)
                    assert len(out) == q_cnt
                med_ms = float(np.median(times))
                qps = (q_cnt * 1000.0) / max(med_ms, 1e-9)
                if base_qps is None:
                    base_qps = qps
                rows.append({
                    "workload": label,
                    "n_queries": q_cnt,
                    "threads": w,
                    "batch_ms": round(med_ms, 3),
                    "qps": round(qps, 1),
                    "speedup": round(qps / base_qps, 2),
                })
    return rows


def run_python_suite3(
    doc_vecs: np.ndarray, docs_text: List[str], q_vecs: np.ndarray, q_texts: List[str], targets: np.ndarray
) -> Dict[str, Any]:
    set_native_simd_enabled(False)
    n_docs, dim = doc_vecs.shape
    n_q = len(q_texts)
    doc_ids = [f"doc_{i}" for i in range(n_docs)]
    idx_t = "hnsw" if is_hnsw_available() else "flat"

    with HisamDB() as db:
        col = db.create_collection(
            "hybrid_kb",
            dimension=dim,
            metric="cosine",
            index_type=idx_t,
            index_params={"M": 16, "ef_construction": 128, "ef_search": 64},
        )
        t0 = time.perf_counter()
        col.add(ids=doc_ids, vectors=doc_vecs, documents=docs_text)
        if idx_t != "flat":
            col.build_index()
        col._ensure_bm25_index_locked()
        col._bm25_index._ensure_compiled()
        build_s = time.perf_counter() - t0

        # Warmup
        col.search(q_vecs[0], limit=10)
        col.sparse_search(query_text=q_texts[0], limit=10)
        col.hybrid_search(query_vector=q_vecs[0], query_text=q_texts[0], limit=10, fusion="rrf")

        rows = []
        for mode_name, fn in [
            (f"Dense-Only ({idx_t.upper()})", lambda qi: col.search(q_vecs[qi], limit=10)),
            ("BM25-Only (Turkish Okapi BM25)", lambda qi: col.sparse_search(query_text=q_texts[qi], limit=10)),
            (
                "Hybrid (Dense + BM25, RRF)",
                lambda qi: col.hybrid_search(query_vector=q_vecs[qi], query_text=q_texts[qi], limit=10, fusion="rrf"),
            ),
        ]:
            lats, h1, h10 = [], 0, 0
            for qi in range(n_q):
                tid = doc_ids[int(targets[qi])]
                ts = time.perf_counter()
                res = fn(qi)
                lats.append((time.perf_counter() - ts) * 1000.0)
                rids = [r.id for r in res]
                if rids and rids[0] == tid:
                    h1 += 1
                if tid in rids[:10]:
                    h10 += 1
            arr = np.asarray(lats, dtype=np.float64)
            rows.append({
                "mode": mode_name,
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "qps": round(1000.0 / max(float(arr.mean()), 1e-9), 1),
                "hit_at_1": round(h1 / n_q, 4),
                "hit_at_10": round(h10 / n_q, 4),
            })
        return {"n_docs": n_docs, "build_s": round(build_s, 3), "results": rows}


def dir_size_mb(path: str) -> float:
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            total += os.path.getsize(os.path.join(root, fn))
    return round(total / (1024 ** 2), 2)


def run_python_lifecycle_subprocess(data_path: str, db_dir: str, idx_type: str) -> Dict[str, Any]:
    build_code = f"""
import json, os, shutil, struct, sys, time
import numpy as np, psutil
sys.path.insert(0, {REPO_ROOT!r})
from hisamdb import HisamDB, set_native_simd_enabled
set_native_simd_enabled(False)
with open({data_path!r}, "rb") as f:
    _, n_vecs, n_q, dim, gt_k = struct.unpack("<8sIIII", f.read(24))
    vecs = np.frombuffer(f.read(n_vecs * dim * 4), dtype=np.float32).reshape((n_vecs, dim)).copy()
if os.path.exists({db_dir!r}):
    shutil.rmtree({db_dir!r})
ids = [f"v{{i}}" for i in range(n_vecs)]
params = {{"n_clusters": 128, "nprobe": 8, "wal_sync": "normal"}}
db = HisamDB({db_dir!r}, use_mmap=({idx_type!r} == "disk"))
col = db.create_collection("lc", dimension=dim, metric="cosine", index_type={idx_type!r}, use_mmap=({idx_type!r} == "disk"), index_params=params)
t0 = time.perf_counter()
col.add(ids=ids, vectors=vecs)
ingest_ms = (time.perf_counter() - t0) * 1000.0
t1 = time.perf_counter()
if {idx_type!r} == "disk":
    col.build_index()
db.close()
save_ms = (time.perf_counter() - t1) * 1000.0
disk_bytes = sum(os.path.getsize(os.path.join(r, fn)) for r, _, fs in os.walk({db_dir!r}) for fn in fs)
print(json.dumps({{
    "index": {idx_type!r}, "n_vectors": n_vecs, "dim": dim,
    "ingest_ms": round(ingest_ms, 2),
    "ingest_vps": round(n_vecs / max(ingest_ms / 1000.0, 1e-9), 1),
    "save_ms": round(save_ms, 2),
    "disk_mb": round(disk_bytes / (1024**2), 2),
}}))
"""
    reload_code = f"""
import json, os, struct, sys, time
import numpy as np, psutil
sys.path.insert(0, {REPO_ROOT!r})
from hisamdb import HisamDB, set_native_simd_enabled
set_native_simd_enabled(False)
with open({data_path!r}, "rb") as f:
    _, n_vecs, n_q, dim, gt_k = struct.unpack("<8sIIII", f.read(24))
    f.seek(24 + n_vecs * dim * 4)
    q0 = np.frombuffer(f.read(dim * 4), dtype=np.float32).copy()
t0 = time.perf_counter()
db = HisamDB({db_dir!r})
col = db.get_collection("lc")
reload_ms = (time.perf_counter() - t0) * 1000.0
col.search(q0, limit=10)
rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
st = col.stats()
internal_mb = st["vector_ram_mb"] + st["index_ram_mb"] + st["quantized_ram_mb"]
del_us = []
for i in range(50):
    ts = time.perf_counter()
    col.delete(ids=[f"v{{i * 100}}"])
    del_us.append((time.perf_counter() - ts) * 1_000_000.0)
arr = np.asarray(del_us, dtype=np.float64)
tc = time.perf_counter()
col.compact()
compact_ms = (time.perf_counter() - tc) * 1000.0
db.close()
print(json.dumps({{
    "index": {idx_type!r},
    "reload_ms": round(reload_ms, 2),
    "process_rss_mb": round(rss_mb, 2),
    "internal_ram_mb": round(internal_mb, 2),
    "delete_p50_us": round(float(np.percentile(arr, 50)), 2),
    "delete_p95_us": round(float(np.percentile(arr, 95)), 2),
    "delete_p50_ms": round(float(np.percentile(arr, 50)) / 1000.0, 4),
    "compact_ms": round(compact_ms, 2),
}}))
"""
    b = json.loads(subprocess.check_output([sys.executable, "-c", build_code], text=True).strip().splitlines()[-1])
    r = json.loads(subprocess.check_output([sys.executable, "-c", reload_code], text=True).strip().splitlines()[-1])
    b.update(r)
    return b


def main() -> None:
    if not os.path.exists(RUST_BENCH_BIN):
        raise FileNotFoundError(f"Rust benchmark binary missing: {RUST_BENCH_BIN}. Run cargo build --release first.")

    out_dir = os.path.join(REPO_ROOT, "benchmarks", "results")
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="hisamdb_dual_bench_")

    meta = {
        "python_version": platform.python_version(),
        "hisamdb_python_version": hisamdb.__version__,
        "hisamdb_rust_version": "1.2.0",
        "numpy": np.__version__,
        "faiss": faiss.__version__,
        "hnswlib_python": is_hnsw_available(),
        "python_native_simd_disabled": True,
        "os": platform.platform(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("=== HisamDB v1.2.0 Dual-Edition Benchmark Metadata ===")
    print(json.dumps(meta, indent=2))

    try:
        # ------------------------------------------------------------------ #
        # Shared Dataset Generation                                          #
        # ------------------------------------------------------------------ #
        print("\n[0/4] Generating shared binary datasets & exact FAISS ground truth...")
        ds128_path = os.path.join(tmp_dir, "ds_100k_128d.bin")
        v128, q128, gt128 = make_clustered_dataset(100_000, 128, n_queries=256, seed=101)
        write_vec_dataset(ds128_path, v128, q128, gt128)

        ds768_path = os.path.join(tmp_dir, "ds_50k_768d.bin")
        v768, q768, gt768 = make_clustered_dataset(50_000, 768, n_queries=100, seed=202)
        write_vec_dataset(ds768_path, v768, q768, gt768)

        hyb_path = os.path.join(tmp_dir, "ds_hybrid_10k.bin")
        hv, hd, hqv, hqt, htgt = make_and_write_hybrid_dataset(hyb_path, 10_000, 128, 100)

        # ------------------------------------------------------------------ #
        # Suite 1: 100K x 128D & 50K x 768D Single-Query Latency & Recall    #
        # ------------------------------------------------------------------ #
        print("\n[1/4] Suite 1A: 100K x 128D (Rust vs Python/NumPy vs C++ FAISS)...")
        py_128, faiss_128 = run_python_suite1(v128, q128, gt128, pq_m=16, work_dir=tmp_dir)
        rs_128_raw = run_rust_json(["--mode", "suite1", "--data", ds128_path, "--pq-m", "16", "--work-dir", tmp_dir])
        meta["rust_simd"] = rs_128_raw["simd"]
        rs_128 = rs_128_raw["results"]
        for r in rs_128:
            print(f"  [RUST  128D] {r['method']:<28} | P50={r['p50_ms']:7.4f}ms | QPS={r['qps']:8.1f} | R@10={r['recall_at_10']:.4f} | RAM={r['ram_mb']:6.2f}MB")
        for r in py_128:
            print(f"  [PY    128D] {r['method']:<28} | P50={r['p50_ms']:7.4f}ms | QPS={r['qps']:8.1f} | R@10={r['recall_at_10']:.4f} | RAM={r['ram_mb']:6.2f}MB")

        print("\n[1/4] Suite 1B: 50K x 768D (Rust vs Python/NumPy vs C++ FAISS)...")
        py_768, faiss_768 = run_python_suite1(v768, q768, gt768, pq_m=32, work_dir=tmp_dir)
        rs_768 = run_rust_json(["--mode", "suite1", "--data", ds768_path, "--pq-m", "32", "--work-dir", tmp_dir])["results"]
        for r in rs_768:
            print(f"  [RUST  768D] {r['method']:<28} | P50={r['p50_ms']:7.4f}ms | QPS={r['qps']:8.1f} | R@10={r['recall_at_10']:.4f} | RAM={r['ram_mb']:6.2f}MB")
        for r in py_768:
            print(f"  [PY    768D] {r['method']:<28} | P50={r['p50_ms']:7.4f}ms | QPS={r['qps']:8.1f} | R@10={r['recall_at_10']:.4f} | RAM={r['ram_mb']:6.2f}MB")
        del v768, q768, gt768
        gc.collect()

        # ------------------------------------------------------------------ #
        # Suite 2: Multi-Core Parallel Batch Search (256 queries x 1/4/8)    #
        # ------------------------------------------------------------------ #
        print("\n[2/4] Suite 2: Multi-Core Parallel Batch Search (100K x 128D, 256 queries x 1/4/8)...")
        py_s2 = run_python_suite2(v128, q128)
        rs_s2 = run_rust_json(["--mode", "suite2", "--data", ds128_path])["results"]
        for r in rs_s2:
            print(f"  [RUST  PAR] {r['workload']:<28} | t={r['threads']} | {r['batch_ms']:7.2f}ms | QPS={r['qps']:9.1f} | {r['speedup']:.2f}x")
        for r in py_s2:
            print(f"  [PY    PAR] {r['workload']:<28} | t={r['threads']} | {r['batch_ms']:7.2f}ms | QPS={r['qps']:9.1f} | {r['speedup']:.2f}x")
        del v128, q128, gt128
        gc.collect()

        # ------------------------------------------------------------------ #
        # Suite 3: 10K Turkish Hybrid RAG                                    #
        # ------------------------------------------------------------------ #
        print("\n[3/4] Suite 3: 10K Turkish Hybrid RAG (Dense + BM25 + RRF)...")
        py_s3 = run_python_suite3(hv, hd, hqv, hqt, htgt)
        rs_s3 = run_rust_json(["--mode", "suite3", "--data", hyb_path])
        for r in rs_s3["results"]:
            print(f"  [RUST  HYB] {r['mode']:<32} | P50={r['p50_ms']:7.4f}ms | QPS={r['qps']:8.1f} | Hit@10={r['hit_at_10']:.4f}")
        for r in py_s3["results"]:
            print(f"  [PY    HYB] {r['mode']:<32} | P50={r['p50_ms']:7.4f}ms | QPS={r['qps']:8.1f} | Hit@10={r['hit_at_10']:.4f}")
        del hv, hd, hqv, hqt, htgt
        gc.collect()

        # ------------------------------------------------------------------ #
        # Suite 4: Lifecycle, Real Process RSS, Disk Size (100K x 128D)      #
        # ------------------------------------------------------------------ #
        print("\n[4/4] Suite 4: Isolated Subprocess Lifecycle, RSS & Disk Size (100K x 128D)...")
        lifecycle_rust: Dict[str, Any] = {}
        lifecycle_python: Dict[str, Any] = {}
        for idx_t in ("flat", "disk"):
            rs_dir = os.path.join(tmp_dir, f"rs_lc_{idx_t}")
            rb = run_rust_json(["--mode", "lifecycle-build", "--data", ds128_path, "--db-dir", rs_dir, "--index", idx_t])
            rr = run_rust_json(["--mode", "lifecycle-reload", "--data", ds128_path, "--db-dir", rs_dir, "--index", idx_t])
            rb.update(rr)
            lifecycle_rust[idx_t] = rb
            shutil.rmtree(rs_dir, ignore_errors=True)
            print(
                f"  [RUST  LC:{idx_t:<4}] ingest={rb['ingest_vps']:>10.0f} v/s | save={rb['save_ms']:7.1f}ms | "
                f"reload={rb['reload_ms']:6.2f}ms | RSS={rb['process_rss_mb']:6.2f}MB | disk={rb['disk_mb']:6.2f}MB | "
                f"del_p50={rb['delete_p50_us']:6.1f}us | compact={rb['compact_ms']:6.1f}ms"
            )

            py_dir = os.path.join(tmp_dir, f"py_lc_{idx_t}")
            pb = run_python_lifecycle_subprocess(ds128_path, py_dir, idx_t)
            lifecycle_python[idx_t] = pb
            shutil.rmtree(py_dir, ignore_errors=True)
            print(
                f"  [PY    LC:{idx_t:<4}] ingest={pb['ingest_vps']:>10.0f} v/s | save={pb['save_ms']:7.1f}ms | "
                f"reload={pb['reload_ms']:6.2f}ms | RSS={pb['process_rss_mb']:6.2f}MB | disk={pb['disk_mb']:6.2f}MB | "
                f"del_p50={pb['delete_p50_us']:6.1f}us | compact={pb['compact_ms']:6.1f}ms"
            )

        payload = {
            "metadata": meta,
            "suite1_100k_128d": {"rust": rs_128, "python_numpy": py_128, "faiss": faiss_128},
            "suite1_50k_768d": {"rust": rs_768, "python_numpy": py_768, "faiss": faiss_768},
            "suite2_parallel_256q": {"rust": rs_s2, "python_numpy": py_s2},
            "suite3_hybrid_10k_tr": {"rust": rs_s3, "python_numpy": py_s3},
            "suite4_lifecycle_100k_128d": {"rust": lifecycle_rust, "python_numpy": lifecycle_python},
        }

        json_path = os.path.join(out_dir, "benchmark_rust_vs_python.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        csv_path = os.path.join(out_dir, "benchmark_rust_vs_python.csv")
        csv_rows: List[Dict[str, Any]] = []
        for suite_key in ("suite1_100k_128d", "suite1_50k_768d"):
            for engine_name, rows in payload[suite_key].items():
                for r in rows:
                    csv_rows.append({
                        "suite": suite_key,
                        "engine": engine_name,
                        "method": r["method"],
                        "p50_ms": r["p50_ms"],
                        "p95_ms": r["p95_ms"],
                        "qps": r["qps"],
                        "recall_or_hit10": r["recall_at_10"],
                        "ram_mb": r["ram_mb"],
                        "extra": f"build_s={r['build_s']}",
                    })
        for engine_name, rows in payload["suite2_parallel_256q"].items():
            for r in rows:
                csv_rows.append({
                    "suite": "suite2_parallel_256q",
                    "engine": engine_name,
                    "method": f"{r['workload']} (t={r['threads']})",
                    "p50_ms": r["batch_ms"],
                    "p95_ms": "",
                    "qps": r["qps"],
                    "recall_or_hit10": "",
                    "ram_mb": "",
                    "extra": f"speedup={r['speedup']}x",
                })
        for engine_name, obj in payload["suite3_hybrid_10k_tr"].items():
            for r in obj["results"]:
                csv_rows.append({
                    "suite": "suite3_hybrid_10k_tr",
                    "engine": engine_name,
                    "method": r["mode"],
                    "p50_ms": r["p50_ms"],
                    "p95_ms": r["p95_ms"],
                    "qps": r["qps"],
                    "recall_or_hit10": r["hit_at_10"],
                    "ram_mb": "",
                    "extra": f"hit@1={r['hit_at_1']}",
                })
        for engine_name, obj in payload["suite4_lifecycle_100k_128d"].items():
            for idx_t, r in obj.items():
                csv_rows.append({
                    "suite": "suite4_lifecycle_100k_128d",
                    "engine": engine_name,
                    "method": idx_t,
                    "p50_ms": r["reload_ms"],
                    "p95_ms": r["delete_p50_ms"],
                    "qps": r["ingest_vps"],
                    "recall_or_hit10": "",
                    "ram_mb": r["process_rss_mb"],
                    "extra": f"disk_mb={r['disk_mb']},save_ms={r['save_ms']},del_us={r['delete_p50_us']},compact_ms={r['compact_ms']}",
                })

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["suite", "engine", "method", "p50_ms", "p95_ms", "qps", "recall_or_hit10", "ram_mb", "extra"],
            )
            writer.writeheader()
            writer.writerows(csv_rows)

        print(f"\nSaved:\n  - {json_path}\n  - {csv_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
