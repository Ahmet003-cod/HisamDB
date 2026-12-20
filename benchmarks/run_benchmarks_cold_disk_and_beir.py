"""
HisamDB v1.2.1 — True Cold-Cache DiskIndex (Direct I/O) & BEIR SciFact Hybrid RAG Benchmark
==========================================================================================

Addresses real-world production questions with zero estimated/fabricated metrics:
  1. Warm OS Page Cache vs True Cold-Cache Direct I/O (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`)
     on Rust `DiskIndex` (+ Python MMap warm reference) across:
       - 100K × 128D (C=128, nprobe=8, 100 queries)
       - 50K  × 768D (C=128, nprobe=8, 100 queries)
       - 1M   × 128D (C=256, nprobe=16, 50 queries)
     Exact ground truth computed via `faiss.IndexFlatIP`.

  2. Official BEIR `SciFact` Hybrid RAG Evaluation (5,183 real papers, 300 test queries,
     official `qrels/test.tsv`, embeddings via `sentence-transformers/all-MiniLM-L6-v2`):
       - Dense-Only (all-MiniLM-L6-v2)
       - BM25-Only (Okapi BM25, k1=1.5, b=0.75)
       - Hybrid (Dense + BM25, RRF k=60)
       - Hybrid (Dense + BM25, Min-Max)
       - Hybrid (Dense + BM25, Z-Score)
     Evaluated identically for both Native Rust and Python/NumPy (`set_native_simd_enabled(False)`)
     using the exact same Python IR metric evaluator (`nDCG@10`, `Recall@10`, `MRR@10`, `Hit@10`).

Outputs:
  - benchmarks/results/benchmark_cold_disk_and_beir.json
  - benchmarks/results/benchmark_cold_disk_and_beir.csv
"""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np
import psutil

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import faiss  # noqa: E402
import hisamdb  # noqa: E402
from hisamdb import DiskIndex, HisamDB, set_native_simd_enabled  # noqa: E402
from hisamdb.metrics import normalize_vectors  # noqa: E402

RUST_BENCH_BIN = os.path.join(
    REPO_ROOT,
    "rust",
    "hisamdb-rs",
    "target",
    "release",
    "hisamdb_bench.exe" if os.name == "nt" else "hisamdb_bench",
)
SCIFACT_ZIP = os.path.join(
    os.environ.get("TEMP", tempfile.gettempdir()),
    "hisamdb_beir_cache",
    "scifact.zip",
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


def recall_at_k(found: List[List[int]], gt: np.ndarray, k: int = 10) -> float:
    hits = 0
    total = len(found) * k
    for qi, row in enumerate(found):
        gset = set(int(x) for x in gt[qi, :k])
        for doc in row[:k]:
            if doc in gset:
                hits += 1
    return hits / max(total, 1)


def run_python_disk_warm(
    vecs: np.ndarray,
    queries: np.ndarray,
    gt: np.ndarray,
    clusters: int,
    nprobe: int,
    work_dir: str,
) -> Dict[str, Any]:
    set_native_simd_enabled(False)
    n, dim = vecs.shape
    n_q = queries.shape[0]
    dv = os.path.join(work_dir, f"py_warm_{n}_{dim}.mvdbdisk")
    dm = os.path.join(work_dir, f"py_warm_{n}_{dim}.disk.meta")
    for p in (dv, dm):
        if os.path.exists(p):
            os.remove(p)

    t0 = time.perf_counter()
    d_idx = DiskIndex(n_clusters=clusters, nprobe=nprobe, metric="cosine", storage_dtype="float32", seed=42)
    d_idx.build(vecs, disk_vec_path=dv, meta_path=dm, epoch=1, n_iter=12)
    build_s = time.perf_counter() - t0
    file_size_mb = os.path.getsize(dv) / (1024 ** 2)
    d_idx.close()
    del d_idx
    gc.collect()

    # Reload via buffered mmap for warm OS page cache reference
    d_idx, _ = DiskIndex.load(dv, dm)
    index_ram_mb = d_idx.ram_bytes() / (1024 ** 2)

    for qi in range(min(5, n_q)):
        d_idx.search_batch(queries[qi : qi + 1], k=10, nprobe=nprobe)

    lats = []
    res_ids: List[List[int]] = []
    t_all = time.perf_counter()
    for qi in range(n_q):
        ts = time.perf_counter()
        indices, _, _ = d_idx.search_batch(queries[qi : qi + 1], k=10, nprobe=nprobe)
        lats.append((time.perf_counter() - ts) * 1000.0)
        res_ids.append([int(x) for x in indices[0]])
    elapsed = time.perf_counter() - t_all
    arr = np.asarray(lats, dtype=np.float64)
    rec = recall_at_k(res_ids, gt, 10)

    d_idx.close()
    del d_idx
    gc.collect()
    for p in (dv, dm):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass

    return {
        "build_s": round(build_s, 3),
        "index_ram_mb": round(index_ram_mb, 2),
        "file_size_mb": round(file_size_mb, 2),
        "warm_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "warm_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "warm_mean_ms": round(float(arr.mean()), 4),
        "warm_qps": round(n_q / max(elapsed, 1e-9), 1),
        "warm_recall_at_10": round(rec, 4),
    }


def load_scifact_from_zip(
    zip_path: str,
) -> Tuple[List[str], List[str], List[str], Dict[int, Dict[int, int]]]:
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Cached BEIR SciFact zip not found: {zip_path}")

    doc_ids: List[str] = []
    docs_text: List[str] = []
    doc_id_to_idx: Dict[str, int] = {}
    all_queries: Dict[str, str] = {}
    qrels_raw: Dict[str, Dict[str, int]] = {}

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("scifact/corpus.jsonl") as f:
            for line in f:
                obj = json.loads(line.decode("utf-8"))
                did = str(obj["_id"])
                title = (obj.get("title") or "").strip()
                text = (obj.get("text") or "").strip()
                combined = f"{title} {text}".strip()
                doc_id_to_idx[did] = len(doc_ids)
                doc_ids.append(did)
                docs_text.append(combined)

        with zf.open("scifact/queries.jsonl") as f:
            for line in f:
                obj = json.loads(line.decode("utf-8"))
                all_queries[str(obj["_id"])] = (obj.get("text") or "").strip()

        with zf.open("scifact/qrels/test.tsv") as f:
            header = f.readline().decode("utf-8").strip()
            _ = header
            for line in f:
                parts = line.decode("utf-8").strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, cid, sc = parts[0], parts[1], int(float(parts[2]))
                if sc > 0 and qid in all_queries and cid in doc_id_to_idx:
                    qrels_raw.setdefault(qid, {})[cid] = sc

    # Preserve deterministic order of test queries
    eval_qids = sorted(qrels_raw.keys(), key=lambda s: int(s) if s.isdigit() else s)
    q_texts = [all_queries[qid] for qid in eval_qids]
    qrels_idx: Dict[int, Dict[int, int]] = {}
    for qi, qid in enumerate(eval_qids):
        qrels_idx[qi] = {doc_id_to_idx[cid]: rel for cid, rel in qrels_raw[qid].items()}
    return doc_ids, docs_text, q_texts, qrels_idx


def write_beir_binary(
    path: str,
    doc_vecs: np.ndarray,
    q_vecs: np.ndarray,
    docs_text: List[str],
    q_texts: List[str],
) -> None:
    n_docs, dim = doc_vecs.shape
    n_queries = q_vecs.shape[0]
    with open(path, "wb") as f:
        f.write(struct.pack("<8sIII", b"HDBBEIR1", n_docs, n_queries, dim))
        f.write(np.ascontiguousarray(doc_vecs, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(q_vecs, dtype=np.float32).tobytes())
        for d_str in docs_text:
            b = d_str.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)
        for q_str in q_texts:
            b = q_str.encode("utf-8")
            f.write(struct.pack("<I", len(b)))
            f.write(b)


def evaluate_ir_metrics(
    top10_all: List[List[int]], qrels: Dict[int, Dict[int, int]], k: int = 10
) -> Dict[str, float]:
    n_q = len(qrels)
    ndcg_sum = 0.0
    recall_sum = 0.0
    mrr_sum = 0.0
    hit_sum = 0.0

    for qi in range(n_q):
        rel_map = qrels[qi]
        ranked = top10_all[qi][:k]

        dcg = 0.0
        for rank, doc_idx in enumerate(ranked, start=1):
            rel = rel_map.get(doc_idx, 0)
            if rel > 0:
                dcg += (2.0 ** rel - 1.0) / math.log2(rank + 1.0)

        ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
        idcg = sum((2.0 ** r - 1.0) / math.log2(rank + 1.0) for rank, r in enumerate(ideal_rels, start=1))
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

        hits = sum(1 for d in ranked if d in rel_map)
        recall_sum += hits / max(len(rel_map), 1)
        hit_sum += 1.0 if hits > 0 else 0.0

        rr = 0.0
        for rank, doc_idx in enumerate(ranked, start=1):
            if doc_idx in rel_map:
                rr = 1.0 / rank
                break
        mrr_sum += rr

    return {
        "ndcg_at_10": round(ndcg_sum / max(n_q, 1), 4),
        "recall_at_10": round(recall_sum / max(n_q, 1), 4),
        "mrr_at_10": round(mrr_sum / max(n_q, 1), 4),
        "hit_at_10": round(hit_sum / max(n_q, 1), 4),
    }


def run_python_beir(
    doc_vecs: np.ndarray,
    docs_text: List[str],
    q_vecs: np.ndarray,
    q_texts: List[str],
    qrels: Dict[int, Dict[int, int]],
) -> Dict[str, Any]:
    set_native_simd_enabled(False)
    n_docs, dim = doc_vecs.shape
    n_q = len(q_texts)
    str_ids = [f"doc_{i}" for i in range(n_docs)]

    with HisamDB() as db:
        col = db.create_collection(
            "beir_scifact",
            dimension=dim,
            metric="cosine",
            index_type="flat",
            index_params={"bm25_k1": 1.5, "bm25_b": 0.75},
        )
        t0 = time.perf_counter()
        col.add(ids=str_ids, vectors=doc_vecs, documents=docs_text)
        col._ensure_bm25_index_locked()
        col._bm25_index._ensure_compiled()
        build_s = time.perf_counter() - t0

        # Warmup
        col.search(q_vecs[0], limit=10)
        col.sparse_search(query_text=q_texts[0], limit=10)
        col.hybrid_search(
            query_vector=q_vecs[0],
            query_text=q_texts[0],
            limit=10,
            alpha=0.5,
            beta=0.5,
            fusion="rrf",
            rrf_k=60,
            candidate_multiplier=5,
        )

        modes = [
            ("Dense-Only (all-MiniLM-L6-v2)", lambda qi: col.search(q_vecs[qi], limit=10)),
            ("BM25-Only (Okapi BM25)", lambda qi: col.sparse_search(query_text=q_texts[qi], limit=10)),
            (
                "Hybrid (Dense + BM25, RRF k=60)",
                lambda qi: col.hybrid_search(
                    query_vector=q_vecs[qi],
                    query_text=q_texts[qi],
                    limit=10,
                    alpha=0.5,
                    beta=0.5,
                    fusion="rrf",
                    rrf_k=60,
                    candidate_multiplier=5,
                ),
            ),
            (
                "Hybrid (Dense + BM25, Min-Max)",
                lambda qi: col.hybrid_search(
                    query_vector=q_vecs[qi],
                    query_text=q_texts[qi],
                    limit=10,
                    alpha=0.5,
                    beta=0.5,
                    fusion="min_max",
                    candidate_multiplier=5,
                ),
            ),
            (
                "Hybrid (Dense + BM25, Z-Score)",
                lambda qi: col.hybrid_search(
                    query_vector=q_vecs[qi],
                    query_text=q_texts[qi],
                    limit=10,
                    alpha=0.5,
                    beta=0.5,
                    fusion="z_score",
                    candidate_multiplier=5,
                ),
            ),
        ]

        rows = []
        for mode_name, fn in modes:
            lats = []
            top10_all: List[List[int]] = []
            for qi in range(n_q):
                ts = time.perf_counter()
                res = fn(qi)
                lats.append((time.perf_counter() - ts) * 1000.0)
                top10_all.append([int(r.id.removeprefix("doc_")) for r in res[:10]])
            arr = np.asarray(lats, dtype=np.float64)
            metrics = evaluate_ir_metrics(top10_all, qrels, 10)
            row = {
                "mode": mode_name,
                "p50_ms": round(float(np.percentile(arr, 50)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "mean_ms": round(float(arr.mean()), 4),
                "qps": round(1000.0 / max(float(arr.mean()), 1e-9), 1),
            }
            row.update(metrics)
            rows.append(row)

    return {"n_docs": n_docs, "n_queries": n_q, "dim": dim, "build_s": round(build_s, 3), "results": rows}


def main() -> None:
    if not os.path.exists(RUST_BENCH_BIN):
        raise FileNotFoundError(f"Rust benchmark binary missing: {RUST_BENCH_BIN}")

    out_dir = os.path.join(REPO_ROOT, "benchmarks", "results")
    os.makedirs(out_dir, exist_ok=True)
    tmp_dir = tempfile.mkdtemp(prefix="hisamdb_cold_beir_")

    meta = {
        "python_version": platform.python_version(),
        "hisamdb_python_version": hisamdb.__version__,
        "hisamdb_rust_version": "1.2.1",
        "numpy": np.__version__,
        "faiss": faiss.__version__,
        "python_native_simd_disabled": True,
        "direct_io_flag": "FILE_FLAG_NO_BUFFERING" if os.name == "nt" else "O_DIRECT",
        "os": platform.platform(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "rustc": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    print("=== HisamDB v1.2.1 Cold-Cache DiskIndex & BEIR SciFact Metadata ===")
    print(json.dumps(meta, indent=2))

    try:
        # ------------------------------------------------------------------ #
        # Part 1: Warm vs True Cold-Cache Direct I/O DiskIndex               #
        # ------------------------------------------------------------------ #
        workloads = [
            {"label": "100K × 128D", "n": 100_000, "dim": 128, "n_queries": 100, "clusters": 128, "nprobe": 8, "seed": 101},
            {"label": "50K × 768D", "n": 50_000, "dim": 768, "n_queries": 100, "clusters": 128, "nprobe": 8, "seed": 202},
            {"label": "1M × 128D", "n": 1_000_000, "dim": 128, "n_queries": 50, "clusters": 256, "nprobe": 16, "seed": 303},
        ]
        cold_disk_results = []
        for wl in workloads:
            print(f"\n[DiskIndex {wl['label']}] Generating dataset + FAISS exact ground truth...")
            vecs, queries, gt = make_clustered_dataset(
                wl["n"], wl["dim"], wl["n_queries"], n_topics=64, noise_norm=0.65, seed=wl["seed"]
            )
            ds_path = os.path.join(tmp_dir, f"ds_{wl['n']}_{wl['dim']}.bin")
            write_vec_dataset(ds_path, vecs, queries, gt)

            print(f"[DiskIndex {wl['label']}] Running Rust warm + true cold Direct I/O...")
            cmd = [
                RUST_BENCH_BIN,
                "--mode", "cold-disk",
                "--data", ds_path,
                "--clusters", str(wl["clusters"]),
                "--nprobe", str(wl["nprobe"]),
                "--work-dir", tmp_dir,
            ]
            rust_out = json.loads(subprocess.check_output(cmd, text=True).strip().splitlines()[-1])

            print(f"[DiskIndex {wl['label']}] Running Python MMap warm reference...")
            py_out = run_python_disk_warm(
                vecs, queries, gt, wl["clusters"], wl["nprobe"], tmp_dir
            )

            del vecs, queries, gt
            gc.collect()
            if os.path.exists(ds_path):
                os.remove(ds_path)

            entry = {
                "label": wl["label"],
                "rust": rust_out,
                "python_warm_mmap": py_out,
            }
            cold_disk_results.append(entry)
            print(
                f"  -> Rust Warm P50={rust_out['warm_p50_ms']:.3f} ms (P95={rust_out['warm_p95_ms']:.3f} ms) | "
                f"Rust Cold Direct I/O P50={rust_out['cold_p50_ms']:.3f} ms (P95={rust_out['cold_p95_ms']:.3f} ms, "
                f"avg read={rust_out['avg_mb_read_per_query']:.2f} MB/q, R@10={rust_out['cold_recall_at_10']:.4f}) | "
                f"Py Warm MMap P50={py_out['warm_p50_ms']:.3f} ms"
            )

        # ------------------------------------------------------------------ #
        # Part 2: Official BEIR SciFact Hybrid RAG                           #
        # ------------------------------------------------------------------ #
        print("\n[BEIR SciFact] Loading corpus, queries, and official test qrels...")
        _, docs_text, q_texts, qrels = load_scifact_from_zip(SCIFACT_ZIP)
        print(f"  Loaded {len(docs_text)} documents, {len(q_texts)} test queries with positive qrels.")

        print("[BEIR SciFact] Embedding with local sentence-transformers/all-MiniLM-L6-v2...")
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
        t_emb = time.perf_counter()
        doc_vecs = np.asarray(
            model.encode(docs_text, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        q_vecs = np.asarray(
            model.encode(q_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        embed_s = time.perf_counter() - t_emb
        del model
        gc.collect()
        print(f"  Embedded shape docs={doc_vecs.shape}, queries={q_vecs.shape} in {embed_s:.2f}s.")

        beir_bin = os.path.join(tmp_dir, "beir_scifact_minilm384.bin")
        write_beir_binary(beir_bin, doc_vecs, q_vecs, docs_text, q_texts)

        print("[BEIR SciFact] Running Python/NumPy evaluator across 5 retrieval modes...")
        py_beir = run_python_beir(doc_vecs, docs_text, q_vecs, q_texts, qrels)

        print("[BEIR SciFact] Running Native Rust evaluator across 5 retrieval modes...")
        rust_raw = json.loads(
            subprocess.check_output(
                [RUST_BENCH_BIN, "--mode", "beir", "--data", beir_bin],
                text=True,
            ).strip().splitlines()[-1]
        )
        rust_rows = []
        for r in rust_raw["results"]:
            metrics = evaluate_ir_metrics(r["top10"], qrels, 10)
            row = {
                "mode": r["mode"],
                "p50_ms": r["p50_ms"],
                "p95_ms": r["p95_ms"],
                "mean_ms": r["mean_ms"],
                "qps": r["qps"],
            }
            row.update(metrics)
            rust_rows.append(row)
        rust_beir = {
            "n_docs": rust_raw["n_docs"],
            "n_queries": rust_raw["n_queries"],
            "dim": rust_raw["dim"],
            "build_s": rust_raw["build_s"],
            "results": rust_rows,
        }

        print("\n=== BEIR SciFact Results Summary ===")
        for rr, pr in zip(rust_beir["results"], py_beir["results"]):
            print(
                f"  {rr['mode']:34s} | "
                f"Rust nDCG@10={rr['ndcg_at_10']:.4f} R@10={rr['recall_at_10']:.4f} MRR@10={rr['mrr_at_10']:.4f} Hit@10={rr['hit_at_10']:.4f} P50={rr['p50_ms']:.3f}ms | "
                f"Py nDCG@10={pr['ndcg_at_10']:.4f} R@10={pr['recall_at_10']:.4f} P50={pr['p50_ms']:.3f}ms"
            )

        payload = {
            "meta": meta,
            "cold_disk_index": cold_disk_results,
            "beir_scifact": {
                "dataset": "BEIR SciFact (test split)",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "embed_dim": int(doc_vecs.shape[1]),
                "n_docs": len(docs_text),
                "n_queries": len(q_texts),
                "embed_s": round(embed_s, 2),
                "bm25_k1": 1.5,
                "bm25_b": 0.75,
                "rrf_k": 60,
                "candidate_pool": 50,
                "rust": rust_beir,
                "python": py_beir,
            },
        }

        json_path = os.path.join(out_dir, "benchmark_cold_disk_and_beir.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        csv_path = os.path.join(out_dir, "benchmark_cold_disk_and_beir.csv")
        with open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "suite", "edition", "workload_or_mode",
                "p50_ms", "p95_ms", "mean_ms", "qps",
                "recall_at_10", "ndcg_at_10", "mrr_at_10", "hit_at_10",
                "index_ram_mb", "file_size_mb", "avg_mb_read_per_query",
            ])
            for e in cold_disk_results:
                rr = e["rust"]
                pr = e["python_warm_mmap"]
                w.writerow([
                    "disk_warm", "rust", e["label"],
                    rr["warm_p50_ms"], rr["warm_p95_ms"], rr["warm_mean_ms"], rr["warm_qps"],
                    rr["warm_recall_at_10"], "", "", "",
                    rr["index_ram_mb"], rr["file_size_mb"], rr["warm_avg_mb_read"],
                ])
                w.writerow([
                    "disk_cold_direct_io", "rust", e["label"],
                    rr["cold_p50_ms"], rr["cold_p95_ms"], rr["cold_mean_ms"], rr["cold_qps"],
                    rr["cold_recall_at_10"], "", "", "",
                    rr["index_ram_mb"], rr["file_size_mb"], rr["avg_mb_read_per_query"],
                ])
                w.writerow([
                    "disk_warm_mmap", "python", e["label"],
                    pr["warm_p50_ms"], pr["warm_p95_ms"], pr["warm_mean_ms"], pr["warm_qps"],
                    pr["warm_recall_at_10"], "", "", "",
                    pr["index_ram_mb"], pr["file_size_mb"], "",
                ])
            for r in rust_beir["results"]:
                w.writerow([
                    "beir_scifact", "rust", r["mode"],
                    r["p50_ms"], r["p95_ms"], r["mean_ms"], r["qps"],
                    r["recall_at_10"], r["ndcg_at_10"], r["mrr_at_10"], r["hit_at_10"],
                    "", "", "",
                ])
            for r in py_beir["results"]:
                w.writerow([
                    "beir_scifact", "python", r["mode"],
                    r["p50_ms"], r["p95_ms"], r["mean_ms"], r["qps"],
                    r["recall_at_10"], r["ndcg_at_10"], r["mrr_at_10"], r["hit_at_10"],
                    "", "", "",
                ])

        print(f"\nSaved:\n  - {json_path}\n  - {csv_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
