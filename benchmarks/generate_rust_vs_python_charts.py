"""
HisamDB v1.2.0 — Rust vs Python/NumPy vs C++ FAISS Karşılaştırma Grafikleri
===========================================================================

Tüm sayılar doğrudan `benchmarks/results/benchmark_rust_vs_python.json` içindeki
GERÇEK ölçümlerden okunur (sıfır tahmini/uydurma veri).

Çıktılar (180 DPI PNG):
  - docs/assets/rust_vs_python_latency.png
  - docs/assets/rust_vs_python_storage_ram.png
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
JSON_PATH = os.path.join(REPO_ROOT, "benchmarks", "results", "benchmark_rust_vs_python.json")
ASSETS_DIR = os.path.join(REPO_ROOT, "docs", "assets")

C_RUST = "#EA580C"    # Rust orange
C_PY = "#2563EB"      # Python blue
C_FAISS = "#475569"   # C++ FAISS slate
C_TEAL = "#0D9488"
C_BG = "#FFFFFF"
C_GRID = "#E2E8F0"
C_TEXT = "#0F172A"
C_SUB = "#475569"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.facecolor": C_BG,
    "figure.facecolor": C_BG,
    "text.color": C_TEXT,
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_SUB,
    "ytick.color": C_SUB,
    "grid.color": C_GRID,
    "grid.linestyle": "--",
    "grid.alpha": 0.85,
})


def fmt_ms(v: float) -> str:
    if v < 0.1:
        return f"{v:.3f}"
    if v < 10.0:
        return f"{v:.2f}"
    return f"{v:.1f}"


def plot_latency_panel(ax: plt.Axes, suite: dict, title: str) -> None:
    short_labels = {
        "Flat Float32": "Flat\nFP32",
        "INT8 Scalar": "INT8\nScalar",
        "Binary + Rescore (20x)": "Binary\n+Rescore",
        "IVF (C=128, np=8)": "IVF\n(np=8)",
        "IVF-PQ (C=128, np=8, M=16)": "IVF-PQ\n(M=16)",
        "IVF-PQ (C=128, np=8, M=32)": "IVF-PQ\n(M=32)",
        "HNSW (M=16, efS=64)": "HNSW\n(ef=64)",
        "DiskIndex (C=128, np=8)": "Disk\nIndex",
    }
    methods = [r["method"] for r in suite["rust"]]
    rs_map = {r["method"]: r for r in suite["rust"]}
    py_map = {r["method"]: r for r in suite["python_numpy"]}
    fa_map = {r["method"]: r for r in suite["faiss"]}

    x = np.arange(len(methods))
    w = 0.25

    rs_vals = [rs_map[m]["p50_ms"] for m in methods]
    py_vals = [py_map[m]["p50_ms"] if m in py_map else np.nan for m in methods]
    fa_vals = [fa_map[m]["p50_ms"] if m in fa_map else np.nan for m in methods]

    b_rs = ax.bar(x - 0.27, rs_vals, w, color=C_RUST, label="HisamDB Rust (AVX2)", zorder=3)
    b_py = ax.bar(x, [0 if np.isnan(v) else v for v in py_vals], w, color=C_PY, label="HisamDB Python (NumPy)", zorder=3)
    b_fa = ax.bar(x + 0.27, [0 if np.isnan(v) else v for v in fa_vals], w, color=C_FAISS, label="C++ FAISS 1.13.2", zorder=3)

    for i, bar in enumerate(b_rs):
        val = rs_vals[i]
        rec = rs_map[methods[i]]["recall_at_10"]
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.16,
            f"{fmt_ms(val)}\n({rec:.2f})",
            ha="center",
            va="bottom",
            fontsize=5.2,
            color=C_RUST,
            fontweight="bold",
        )
    for i, bar in enumerate(b_py):
        if np.isnan(py_vals[i]):
            bar.set_visible(False)
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            py_vals[i] * 1.14,
            fmt_ms(py_vals[i]),
            ha="center",
            va="bottom",
            fontsize=5.1,
            color=C_PY,
        )
    for i, bar in enumerate(b_fa):
        if np.isnan(fa_vals[i]):
            bar.set_visible(False)
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            fa_vals[i] * 1.14,
            fmt_ms(fa_vals[i]),
            ha="center",
            va="bottom",
            fontsize=5.1,
            color=C_FAISS,
        )

    ax.set_yscale("log")
    max_v = max(
        max(rs_vals),
        max([v for v in py_vals if not np.isnan(v)], default=1.0),
        max([v for v in fa_vals if not np.isnan(v)], default=1.0),
    )
    min_v = min(
        min(rs_vals),
        min([v for v in py_vals if not np.isnan(v)], default=1.0),
        min([v for v in fa_vals if not np.isnan(v)], default=1.0),
    )
    ax.set_ylim(min_v * 0.55, max_v * 3.8)
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels.get(m, m) for m in methods], fontsize=8)
    ax.set_ylabel("Tekil Sorgu P50 Gecikme (ms, log ölçek)", fontsize=8.8)
    ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID)


def make_latency_chart(data: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    fig.suptitle(
        "HisamDB v1.2.0 — Hız & Doğruluk Kıyaslaması: Native Rust vs Python/NumPy vs C++ FAISS",
        fontsize=14.2,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.952,
        f"Aynı donanım, aynı ortak binary veri seti & FAISS exact ground-truth  •  SIMD: {data['metadata'].get('rust_simd', 'AVX2')}  •  Rust bar etiketleri: P50 ms (Recall@10)",
        ha="center",
        fontsize=8.9,
        color=C_SUB,
    )

    plot_latency_panel(
        axes[0, 0],
        data["suite1_100k_128d"],
        "1. 100K × 128D Tekil Sorgu P50 (Düşük = Daha İyi)",
    )
    plot_latency_panel(
        axes[0, 1],
        data["suite1_50k_768d"],
        "2. 50K × 768D (BGE/E5 Boyutu) Tekil Sorgu P50",
    )

    # Panel 3: Multi-core scaling (256 queries x 1 / 4 / 8 threads)
    ax = axes[1, 0]
    threads = [1, 4, 8]
    rs_s2 = data["suite2_parallel_256q"]["rust"]
    py_s2 = data["suite2_parallel_256q"]["python_numpy"]
    styles = {
        "HNSW (M=16, efS=64)": ("-o", C_RUST, C_PY),
        "IVF (C=128, np=8)": ("--s", "#F97316", "#60A5FA"),
        "IVF-PQ (C=128, np=8, M=16)": (":^", "#9A3412", "#1E40AF"),
    }
    rs_va = {
        "HNSW (M=16, efS=64)": ("bottom", 250),
        "IVF-PQ (C=128, np=8, M=16)": ("top", -250),
        "IVF (C=128, np=8)": ("center", 0),
    }
    py_va = {
        "HNSW (M=16, efS=64)": ("center", 0),
        "IVF (C=128, np=8)": ("bottom", 260),
        "IVF-PQ (C=128, np=8, M=16)": ("top", -260),
    }
    for wl, (ls, cr, cp) in styles.items():
        rq = [r["qps"] for r in rs_s2 if r["workload"] == wl]
        pq = [r["qps"] for r in py_s2 if r["workload"] == wl]
        short = wl.split(" ")[0]
        if len(rq) == 3:
            ax.plot(threads, rq, ls, color=cr, linewidth=2.2, markersize=6, label=f"Rust {short}")
            va, dy = rs_va.get(wl, ("center", 0))
            ax.text(8.18, rq[-1] + dy, f"{rq[-1]:,.0f}", fontsize=6.9, color=cr, va=va, fontweight="bold")
        if len(pq) == 3:
            ax.plot(threads, pq, ls, color=cp, linewidth=1.8, markersize=5, alpha=0.88, label=f"Py {short}")
            va, dy = py_va.get(wl, ("center", 0))
            ax.text(8.18, pq[-1] + dy, f"{pq[-1]:,.0f}", fontsize=6.7, color=cp, va=va)

    ax.set_xticks(threads)
    ax.set_xticklabels(["1 Çekirdek", "4 Çekirdek", "8 Çekirdek"], fontsize=8.5)
    ax.set_xlim(0.7, 9.6)
    ax.set_ylabel("Toplam Verim (QPS, Yüksek = Daha İyi)", fontsize=8.8)
    ax.set_title("3. GIL'siz Çok Çekirdekli Ölçeklenme (100K×128D, 256 Sorgu)", fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.0, ncol=2, loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID)

    # Panel 4: 10K Turkish Hybrid RAG
    ax = axes[1, 1]
    rs_h = data["suite3_hybrid_10k_tr"]["rust"]["results"]
    py_h = data["suite3_hybrid_10k_tr"]["python_numpy"]["results"]
    modes = [r["mode"] for r in rs_h]
    short_m = {
        "Dense-Only (HNSW)": "Dense-Only\n(HNSW)",
        "BM25-Only (Turkish Okapi BM25)": "BM25-Only\n(Türkçe Okapi)",
        "Hybrid (Dense + BM25, RRF)": "Hibrit RAG\n(Dense+BM25+RRF)",
    }
    x = np.arange(len(modes))
    w = 0.34
    rv = [r["p50_ms"] for r in rs_h]
    pv = [r["p50_ms"] for r in py_h]
    br = ax.bar(x - w / 2, rv, w, color=C_RUST, label="HisamDB Rust (Pure HNSW + BM25)", zorder=3)
    bp = ax.bar(x + w / 2, pv, w, color=C_PY, label="HisamDB Python (hnswlib + BM25)", zorder=3)
    for i, bar in enumerate(br):
        hit = rs_h[i]["hit_at_10"] * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rv[i] + max(pv) * 0.03,
            f"{rv[i]:.3f} ms\nHit@10: %{hit:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=C_RUST,
            fontweight="bold",
        )
    for i, bar in enumerate(bp):
        hit = py_h[i]["hit_at_10"] * 100.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            pv[i] + max(pv) * 0.03,
            f"{pv[i]:.3f} ms\nHit@10: %{hit:.0f}",
            ha="center",
            va="bottom",
            fontsize=7.0,
            color=C_PY,
            fontweight="bold",
        )
    ax.set_ylim(0, max(max(rv), max(pv)) * 1.38)
    ax.set_xticks(x)
    ax.set_xticklabels([short_m.get(m, m) for m in modes], fontsize=8.5)
    ax.set_ylabel("Tekil Sorgu P50 Gecikme (ms, Düşük = Daha İyi)", fontsize=8.8)
    ax.set_title("4. 10K Türkçe Doküman Hibrit RAG (P50 & Hit@10)", fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7.3, loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.935])
    out = os.path.join(ASSETS_DIR, "rust_vs_python_latency.png")
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=C_BG, pad_inches=0.25)
    plt.close(fig)
    print(f"  [OK] {out}")


def make_storage_ram_chart(data: dict) -> None:
    lc_r = data["suite4_lifecycle_100k_128d"]["rust"]
    lc_p = data["suite4_lifecycle_100k_128d"]["python_numpy"]
    idxs = ["flat", "disk"]
    labels = ["Flat Float32\n(100K × 128D)", "DiskIndex\n(100K × 128D)"]
    x = np.arange(len(idxs))
    w = 0.34

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4))
    fig.suptitle(
        "HisamDB v1.2.0 — Gerçek Süreç RAM (RSS), Disk, Açılış & Yaşam Döngüsü (100K × 128D)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.948,
        "Her ölçüm izole yeni işletim sistemi sürecinde ölçüldü (sıfır build-time önbellek kirliliği)  •  Windows Working Set / RSS",
        ha="center",
        fontsize=8.9,
        color=C_SUB,
    )

    def grouped_bar(ax, rv, pv, title, ylabel, fmt, mult_note=None):
        br = ax.bar(x - w / 2, rv, w, color=C_RUST, label="HisamDB Native Rust", zorder=3)
        bp = ax.bar(x + w / 2, pv, w, color=C_PY, label="HisamDB Python / NumPy", zorder=3)
        ymax = max(max(rv), max(pv)) * 1.42
        ax.set_ylim(0, ymax)
        for i, b in enumerate(br):
            ax.text(b.get_x() + b.get_width() / 2, rv[i] + ymax * 0.02, fmt(rv[i]), ha="center", va="bottom", fontsize=8.0, color=C_RUST, fontweight="bold")
        for i, b in enumerate(bp):
            ax.text(b.get_x() + b.get_width() / 2, pv[i] + ymax * 0.02, fmt(pv[i]), ha="center", va="bottom", fontsize=8.0, color=C_PY, fontweight="bold")
        if mult_note:
            for i, txt in enumerate(mult_note):
                ax.text(x[i], ymax * 0.94, txt, ha="center", va="top", fontsize=7.6, color=C_TEAL, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FDFA", edgecolor="#99F6E4", lw=0.8))
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.grid(axis="y", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # 1. Process RSS (MB)
    r_rss = [lc_r[k]["process_rss_mb"] for k in idxs]
    p_rss = [lc_p[k]["process_rss_mb"] for k in idxs]
    rss_notes = [f"{p_rss[i] / max(r_rss[i], 0.1):.2f}x daha az RSS" for i in range(2)]
    grouped_bar(axes[0, 0], r_rss, p_rss, "1. Gerçek Süreç RAM Tüketimi (RSS, MB)", "RSS / Working Set (MB, Düşük = İyi)", lambda v: f"{v:.1f} MB", rss_notes)

    # 2. Cold Reload (ms) + Disk Size note
    r_rel = [lc_r[k]["reload_ms"] for k in idxs]
    p_rel = [lc_p[k]["reload_ms"] for k in idxs]
    rel_notes = [
        (
            f"Rust {p_rel[i] / max(r_rel[i], 0.1):.2f}x hızlı"
            if r_rel[i] <= p_rel[i]
            else f"Py {r_rel[i] / max(p_rel[i], 0.1):.2f}x hızlı (tam CRC32 farkı)"
        )
        + f"\nDisk: R={lc_r[idxs[i]]['disk_mb']:.1f} / P={lc_p[idxs[i]]['disk_mb']:.1f} MB"
        for i in range(2)
    ]
    grouped_bar(axes[0, 1], r_rel, p_rel, "2. Soğuk Açılış (Cold Reload) & Disk Boyutu", "Reload Süresi (ms, Düşük = İyi)", lambda v: f"{v:.1f} ms", rel_notes)

    # 3. Bulk Ingest (vectors/sec)
    r_ing = [lc_r[k]["ingest_vps"] for k in idxs]
    p_ing = [lc_p[k]["ingest_vps"] for k in idxs]
    ing_notes = [f"Rust {r_ing[i] / max(p_ing[i], 1.0):.1f}x hızlı" for i in range(2)]
    grouped_bar(axes[1, 0], r_ing, p_ing, "3. Toplu Vektör Ekleme Hızı (vektör/sn)", "Hız (vektör/sn, Yüksek = İyi)", lambda v: f"{v / 1e6:.2f}M/s" if v >= 1e6 else f"{v / 1e3:.0f}K/s", ing_notes)

    # 4. Single Tombstone + WAL Delete (µs)
    r_del = [lc_r[k]["delete_p50_us"] for k in idxs]
    p_del = [lc_p[k]["delete_p50_us"] for k in idxs]
    del_notes = [
        f"Rust {p_del[i] / max(r_del[i], 0.1):.1f}x hızlı\nCompact: R={lc_r[idxs[i]]['compact_ms']:.0f} / P={lc_p[idxs[i]]['compact_ms']:.0f} ms"
        for i in range(2)
    ]
    grouped_bar(axes[1, 1], r_del, p_del, "4. Tekil Tombstone + WAL Silme (P50 µs)", "Silme Gecikmesi (µs, Düşük = İyi)", lambda v: f"{v:.0f} µs", del_notes)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.935), fontsize=9.2, frameon=True, facecolor=C_BG, edgecolor=C_GRID)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.895])
    out = os.path.join(ASSETS_DIR, "rust_vs_python_storage_ram.png")
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=C_BG, pad_inches=0.25)
    plt.close(fig)
    print(f"  [OK] {out}")


def main() -> None:
    os.makedirs(ASSETS_DIR, exist_ok=True)
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    make_latency_chart(data)
    make_storage_ram_chart(data)


if __name__ == "__main__":
    main()
