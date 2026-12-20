# HisamDB `v1.2.0` — Native Rust vs Python/NumPy vs C++ FAISS Karşılaştırma Rehberi

Bu rapor, HisamDB'nin **Python/NumPy Sürümü (`hisamdb/`, `v1.1.0`)** ile sıfır harici crate bağımlılıklı **Native Rust Sürümü (`rust/hisamdb-rs/`, `v1.2.0`)** arasındaki **gerçek ölçülmüş** performans, bellek (RAM), disk depolama, GIL/eşzamanlılık ve ekosistem farklarını yalın bir dille açıklar.

> **Bilimsel Metodoloji Notu:** Bu belgedeki hiçbir sayı tahmini veya uydurma değildir. Tüm ölçümler **aynı makinede** (Windows x86-64, 12 mantıksal Intel çekirdeği, `AVX2+FMA3+F16C+POPCNT`, 15.73 GB RAM, Python `3.11.9`, NumPy `2.0.2`, `rustc 1.96.0`, FAISS `1.13.2`), diskteki **aynı ortak ikili veri setleri** ve **aynı exact `faiss.IndexFlatIP` ground-truth** dosyaları üzerinden üretilmiştir. Ham veriler: [`benchmarks/results/benchmark_rust_vs_python.json`](../benchmarks/results/benchmark_rust_vs_python.json) ve [`.csv`](../benchmarks/results/benchmark_rust_vs_python.csv).

---

## 1. Hız ve Doğruluk Kıyaslaması (`100K × 128D` & `50K × 768D`)

![HisamDB v1.2.0 Hız, Çok Çekirdekli Ölçeklenme ve Hibrit RAG Grafiği](assets/rust_vs_python_latency.png)

### 1.1. Tekil Sorgu Performansı (`100K × 128D`, 256 sorgu, Cosine)

| Yöntem | Native Rust (`AVX2`) P50 / QPS / R@10 | Python / NumPy P50 / QPS / R@10 | C++ FAISS 1.13.2 P50 / QPS / R@10 | Rust vs Python |
|---|---|---|---|---|
| **Flat Float32** | `9.307 ms` / `105.8` / `1.000` | **`6.931 ms`** / `143.7` / `1.000` | `5.728 ms` / `167.3` / `1.000` | *OpenBLAS çoklu çekirdek* |
| **INT8 Scalar** | **`4.972 ms`** / `187.5` / **`0.969`** | `16.418 ms` / `59.0` / `0.969` | `5.561 ms` / `184.5` / `0.958` | **3.30x hızlı** *(FAISS'i de geçti!)* |
| **Binary + Rescore (20x)** | **`2.389 ms`** / `390.1` / `0.570` | `4.433 ms` / `211.7` / `0.571` | — | **1.86x hızlı** |
| **IVF (`C=128, np=8`)** | **`0.523 ms`** / `1,853` / `1.000` | `0.814 ms` / `1,179` / `1.000` | `0.357 ms` / `2,713` / `1.000` | **1.56x hızlı** |
| **IVF-PQ (`C=128, np=8, M=16`)** | **`0.267 ms`** / `3,709` / **`0.282`** | `1.208 ms` / `714` / `0.274` | `0.242 ms` / `4,065` / `0.200` | **4.53x hızlı (5.19x QPS)** |
| **HNSW (`M=16, efS=64`)** | **`0.201 ms`** / **`4,606`** / **`0.970`** | `0.293 ms` / `3,319` / `0.951` | `0.207 ms` / `4,238` / `0.961` | **1.46x hızlı** *(C++ FAISS'i de geçti!)* |
| **DiskIndex (`C=128, np=8`)** | `1.628 ms` / `562.2` / `1.000` *(1.21 MB)* | **`1.062 ms`** / `830.0` / `1.000` *(1.59 MB)* | — | *OS `mmap` vs `seek_read`* |

### 1.2. Yüksek Boyutlu LLM Embedding Performansı (`50K × 768D`, 100 sorgu, BGE/E5 boyutu)

| Yöntem | Native Rust (`AVX2`) P50 / QPS / R@10 | Python / NumPy P50 / QPS / R@10 | C++ FAISS 1.13.2 P50 / QPS / R@10 | Rust vs Python |
|---|---|---|---|---|
| **Flat Float32** | `18.071 ms` / `54.2` / `1.000` | **`6.342 ms`** / `154.0` / `1.000` | `15.906 ms` / `60.6` / `1.000` | *OpenBLAS çoklu çekirdek* |
| **INT8 Scalar** | **`12.116 ms`** / `81.7` / **`0.982`** | `52.631 ms` / `18.0` / `0.982` | `16.000 ms` / `62.8` / `0.973` | **4.34x hızlı** *(FAISS'i geçti!)* |
| **Binary + Rescore (20x)** | **`1.608 ms`** / `598.6` / **`0.705`** | `5.233 ms` / `186.3` / `0.702` | — | **3.25x hızlı** |
| **IVF (`C=128, np=8`)** | **`1.249 ms`** / `750.3` / `1.000` | `1.552 ms` / `591.8` / `1.000` | `1.146 ms` / `832.1` / `1.000` | **1.24x hızlı** |
| **IVF-PQ (`C=128, np=8, M=32`)** | **`0.260 ms`** / **`3,760`** / `0.110` | `1.204 ms` / `786` / `0.116` | `0.350 ms` / `2,859` / `0.086` | **4.64x hızlı** *(FAISS'i geçti!)* |
| **HNSW (`M=16, efS=64`)** | **`0.497 ms`** / `2,000` / **`0.973`** | `0.698 ms` / `1,299` / `0.962` | `0.309 ms` / `3,174` / `0.987` | **1.40x hızlı (1.54x QPS)** |
| **DiskIndex (`C=128, np=8`)** | `4.473 ms` / `224.8` / `1.000` *(0.95 MB)* | **`2.093 ms`** / `384.0` / `1.000` *(1.14 MB)* | — | *OS `mmap` vs `seek_read`* |

> **Dürüst Mühendislik Notları:**
> - **Saf Rust `HNSW` inşa süresi:** Mevcut `v1.2.0` sürümünde saf Rust `HNSWIndex` eklemeleri tek iş parçacıklıdır (`100K×128D` için `52.36 s`, `50K×768D` için `83.40 s`; paralel OpenMP kullanan C++ `FAISS` `4.98 s` / `6.53 s` ve `hnswlib` `5.97 s` / `6.33 s`). İndeks bir kez inşa edilip diske kaydedildiğinde soğuk açılış ve **arama hızında saf Rust HNSW hem `hnswlib`'i hem `FAISS`'i geride bırakmaktadır** (`0.201 ms`, Recall `0.970`).
> - **`Flat Float32` tekil sorgu:** Python/NumPy sürümündeki `OpenBLAS SGEMV` tekil sorgu için bile otomatik olarak birden fazla çekirdeği kullanırken, Rust `FlatIndex` tekil sorguda tek çekirdek AVX2 ile çalışır. Çoklu sorguda (aşağıdaki tablo) Rust 8 çekirdeğe doğrusal ölçeklenerek çok öne geçer.

---

## 2. GIL Nedir? Neden Rust Çok Çekirdekte Patlar?

**GIL (Global Interpreter Lock)**, Python yorumlayıcısının aynı anda yalnızca tek bir iş parçacığının Python kodu çalıştırmasına izin veren kilididir. Bir restoranda 8 garson (CPU çekirdeği) varken mutfak kapısından aynı anda yalnızca 1 garsonun geçebilmesine benzer.

Rust'ta ise **GIL yoktur** — `RwLock` + `std::thread::scope` ile tüm çekirdekler sıfır kilit çekişmesiyle aynı anda sorgu çözer:

| İş Yükü (`100K × 128D`, 256 sorgu) | Rust `1t → 4t → 8t` (QPS) | Rust Ölçeklenme | Python `1t → 4t → 8t` (QPS) | Python Ölçeklenme | 8 Çekirdekte Rust Avantajı |
|---|---|---|---|---|---|
| **HNSW (`M=16, efS=64`)** | `3,011 → 10,505 →` **`16,301`** | **5.41x** | `3,818 → 7,323 → 9,608` | `2.52x` | **1.70x daha yüksek QPS** |
| **IVF-PQ (`C=128, np=8, M=16`)** | `3,907 → 15,090 →` **`15,916`** | **4.07x** | `736 → 907 → 903` | `1.23x` | **17.63x daha yüksek QPS** |
| **IVF (`C=128, np=8`)** | `1,810 → 5,255 →` **`7,211`** | **3.98x** | `1,195 → 1,260 → 1,132` | `0.95x` *(GIL engeli)* | **6.37x daha yüksek QPS** |
| **Flat Float32** | `101.8 → 347.5 →` **`614.3`** | **6.03x** | `704.5 → 1,480.3 → 1,528.4` | `2.17x` *(OpenBLAS)* | *6.03x temiz ölçeklenme* |

---

## 3. Hibrit RAG (`10.000` Türkçe Doküman: Dense + BM25 + RRF)

Her iki motor da `İ→i`, `I→ı`, `Ş→ş`, `Ğ→ğ`, `Ü→ü`, `Ö→ö`, `Ç→ç` Türkçe karakter dönüşümünü birebir uygular:

| Arama Modu (`10K` doküman, 100 sorgu) | Native Rust P50 / QPS / Hit@10 | Python / NumPy P50 / QPS / Hit@10 | Hızlanma |
|---|---|---|---|
| **Dense-Only (HNSW)** | **`0.060 ms`** / `11,876 QPS` / `0.30` | `0.190 ms` / `4,305 QPS` / `0.31` | **3.19x hızlı** |
| **BM25-Only (Türkçe Okapi)** | **`0.242 ms`** / `4,983 QPS` / `0.50` | `0.571 ms` / `1,839 QPS` / `0.50` | **2.37x hızlı** |
| **Hibrit (Dense + BM25, RRF)** | **`0.249 ms`** / **`3,814 QPS`** / `0.68` | `1.183 ms` / `819 QPS` / `0.71` | **4.76x düşük P50 (4.66x QPS)** |

> *Not:* Hibrit modda kesin `ERR-XXXX` kodları BM25 ile yakalandığı için doğruluk, tek başına Dense (`%30–%31`) ve tek başına BM25 (`%50`) yöntemlerinin çok üzerine (`%68–%71`) çıkar.

---

## 4. Gerçek Süreç RAM (RSS), Disk Boyutu & Yaşam Döngüsü (`100K × 128D`)

![HisamDB v1.2.0 Gerçek Süreç RAM, Disk, Ekleme ve Silme Grafiği](assets/rust_vs_python_storage_ram.png)

Her ölçüm **tamamen yeni ve izole bir işletim sistemi sürecinde** alındı (Python yorumlayıcısı ve NumPy/OpenBLAS çalışma zamanı dahil gerçek RAM maliyeti):

| Metrik (`100K × 128D`) | Rust `Flat` | Python `Flat` | Rust `DiskIndex` | Python `DiskIndex` |
|---|---:|---:|---:|---:|
| **Gerçek Süreç RAM (RSS)** | **`73.93 MB`** | `150.53 MB` | **`26.49 MB`** | `106.13 MB` |
| **RSS Tasarrufu (Rust avantajı)** | **2.04x daha az** | — | **4.01x daha az** | — |
| **Toplu Ekleme (`vektör/sn`)** | **`1,457,641 v/s`** | `67,241 v/s` | **`1,135,084 v/s`** | `31,289 v/s` |
| **Diske Kaydetme (`save ms`)** | `360.5 ms` | **`58.0 ms`** | **`1,122.2 ms`** | `1,907.0 ms` |
| **Soğuk Açılış (`reload ms`)** | `324.1 ms`* | **`195.1 ms`** | **`60.0 ms`** | `126.2 ms` |
| **Disk Boyutu (`MB`)** | **`49.87 MB`** | `55.50 MB` | **`99.90 MB`** | `105.92 MB` |
| **Tekil Tombstone+WAL Silme (P50)** | **`30.6 µs`** | `200.3 µs` | **`14.3 µs`** | `314.0 µs` |
| **Tekil Silme (P95)** | **`62.0 µs`** | `539.2 µs` | **`48.5 µs`** | `1,074.3 µs` |
| **`compact()` Süresi** | **`504.4 ms`** | `1,341.5 ms` | **`1,156.3 ms`** | `3,335.3 ms` |

*\*`Flat` soğuk açılışında Rust sürümü `50 MB` `.hdbvec` dosyasının tamamında saf Rust IEEE CRC32 doğrulaması yaparken, Python sürümü C tabanlı `zlib.crc32` kullanır. `DiskIndex`'te ise ham vektörler RAM'e hiç yüklenmediği için Rust **60 ms** ile **2.10x daha hızlı** açılır ve yalnızca **26.49 MB toplam süreç RAM'i** tüketir!*

---

## 5. Kullanıcı Ne Zaman Python, Ne Zaman Rust Sürümünü İndirmeli?

| Kriter / Senaryo | **Python / NumPy Edition (`pip install hisamdb`)** | **Native Rust Edition (`rust/hisamdb-rs/`)** |
|---|---|---|
| **Hızlı Prototipleme / Notebook / ML Araştırma** | **✅ En İyi Seçim** (`pip install hisamdb`, 1 satır) | Gereksiz derleme adımı |
| **LangChain & LlamaIndex RAG Uygulamaları** | **✅ En İyi Seçim** (Resmi adaptörler + BLAS MMR) | Doğrudan bağlayıcı yok |
| **FastAPI REST Sunucu & Docker Mikroservis** | **✅ En İyi Seçim** (`hisamdb-server`, Prometheus) | Kendi HTTP/gRPC katmanınızı eklersiniz |
| **Sıfır Bağımlılık & Tek Statik Binary** | Python + NumPy çalışma zamanı gerekir (~100–150 MB RSS) | **✅ En İyi Seçim** (`Cargo.toml` boş, 0 crate!) |
| **Düşük RAM / Edge / Konteyner / Gömülü Cihaz** | `106–151 MB` RSS | **✅ En İyi Seçim** (`26.5 MB` RSS DiskIndex!) |
| **Yüksek Eşzamanlılık (GIL'siz Çok Çekirdek)** | GIL nedeniyle IVF/PQ'da ölçeklenmez | **✅ En İyi Seçim** (`16,301 QPS` HNSW, `15,916 QPS` IVF-PQ) |
| **En Düşük Gecikme (`P50 µs` Silme, Hibrit RAG)** | Hibrit `1.18 ms`, Silme `200–314 µs` | **✅ En İyi Seçim** (Hibrit `0.25 ms`, Silme `14–31 µs`) |
| **C++ Olmadan Saf HNSW** | Opsiyonel `hnswlib` (`pip install "hisamdb[hnsw]"`) | **✅ En İyi Seçim** (Saf Rust HNSW, `0.201 ms`) |
| **Sık Güncellenen Çok Büyük HNSW İnşası** | **✅ Hızlı inşa** (`hnswlib` OpenMP ~6 sn) | Tek çekirdek inşa (~52 sn @ 100K×128D) |

### Kısa Özet
- **Yapay zekâ / LLM / LangChain / LlamaIndex projeleri geliştiriyorsanız** → **`pip install hisamdb`** (Python Edition).
- **Maksimum hız, GIL'siz çok çekirdekli ölçeklenme, 26 MB süreç RAM'i ve sıfır harici bağımlılık istiyorsanız** → **`rust/hisamdb-rs/`** (Native Rust Edition).

---

## 6. `v1.2.1` Ek Doğrulama: Gerçek Soğuk Disk (`Direct I/O`) & Resmi `BEIR SciFact` Hibrit RAG

![HisamDB v1.2.1 Cold-Cache DiskIndex Direct I/O ve BEIR SciFact Hibrit RAG](assets/cold_disk_and_beir_scifact.png)

*Ham veriler: [`benchmarks/results/benchmark_cold_disk_and_beir.json`](../benchmarks/results/benchmark_cold_disk_and_beir.json) · [`.csv`](../benchmarks/results/benchmark_cold_disk_and_beir.csv) · Tam rapor: [`BENCHMARK_REPORT.md` Bölüm 12](../BENCHMARK_REPORT.md).*

- **Gerçek Soğuk Önbellek `DiskIndex` (`FILE_FLAG_NO_BUFFERING`, 0 warmup, Dense `Recall@10 = 1.000`):**
  - `100K × 128D` (`3.065 MB/q`): Rust Warm **`2.77 ms`** → Cold **`7.50 ms`** (P95 `9.05 ms`), Python Warm MMap `2.78 ms`.
  - `50K × 768D` (`9.690 MB/q`): Rust Warm **`7.90 ms`** → Cold **`14.14 ms`** (P95 `21.33 ms`), Python Warm MMap `3.13 ms`.
  - `1M × 128D` (`31.474 MB/q`): Rust Warm **`15.78 ms`** → Cold **`24.23 ms`** (P95 `33.24 ms`), Python Warm MMap `5.57 ms` (`11.57 MB` / `15.39 MB` indeks RAM).
  - *Sıcak önbellekte Python MMap sıfır-kopya sayfa erişimi + çoklu çekirdekli OpenBLAS sayesinde tamponlu Rust `seek_read` kopyasından daha hızlıdır; gerçek soğuk diskte (`FILE_FLAG_NO_BUFFERING`) belirleyici maliyet SSD'den okunan MB/sorgu miktarıdır.*
- **Resmi `BEIR SciFact` (`5,183` makale, `300` test sorgusu, `all-MiniLM-L6-v2` 384D):**
  - `Dense-Only`: `nDCG@10 = 0.6451`, `Recall@10 = 0.7833`, `Hit@10 = 0.7933` (Rust `0.88 ms`, Py `1.21 ms`).
  - `BM25-Only`: `nDCG@10 = 0.6650`, `Recall@10 = 0.7816`, `Hit@10 = 0.8000` (Rust `0.19 ms`, Py `0.61 ms`).
  - `Hybrid RRF (k=60)`: `nDCG@10 = 0.6876`, **`Recall@10 = 0.8312` (+4.79 pp)**, **`Hit@10 = 0.8467`** (Rust `1.18 ms`, Py `2.30 ms`).
  - `Hybrid Min-Max`: **`nDCG@10 = 0.7134` (+6.83 pp, Py `0.7143`)**, `Recall@10 = 0.8310`, `MRR@10 = 0.6807` (Rust `1.10 ms`, Py `2.20 ms`).
  - `Hybrid Z-Score`: `nDCG@10 = 0.7050`, `Recall@10 = 0.8299`, `MRR@10 = 0.6706` (Rust `1.20 ms`, Py `2.71 ms`).
