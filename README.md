# HyperRAG

**HyperRAG** is a memory-efficient, 10,000-dimensional vector retrieval and neuro-symbolic reasoning engine built in Python and C++ (OpenMP + pybind11). It replaces standard `float32` cosine similarity with **bitwise `XOR` and `POPCOUNT`** operations on 8:1 bit-packed hypervectors, paired with a compact CSR SimHash LSH router and a zero-LLM VSA reasoning engine.

---

## Architecture Overview

### Core Retrieval Engine (Phases 1–8)
1. **10,000-D Bipolar VSA/HDC Encoding (`HybridTextEncoder`):**
   - **Lexical/Subword (`NGramEncoder`):** Encodes character 3-grams using Vector Symbolic Architecture (VSA) circular permutation (`np.roll`) and Hadamard binding, then bundles them via majority vote.
   - **Semantic (`SemanticProjectionEncoder`):** Projects 384-D `all-MiniLM-L6-v2` embeddings through a fixed `(10000, 384)` Gaussian matrix and thresholds via `np.sign` into $\{-1, +1\}^{10000}$.
   - **Hybrid Fusion:** Combines both signals (`0.4 * ngram + 0.6 * semantic`) into a single 10,000-D bipolar vector.
2. **8:1 Bit-Packing (`1,250` bytes/vector):**
   - `HypervectorEngine.pack()` packs 10,000 bipolar dimensions into `1,250` `uint8` bytes (`np.packbits`), cutting memory by **8x** vs. unpacked `int8` and **32x** vs. unpacked `float32`.
3. **Hardware `XOR + POPCOUNT` Search (`VectorArena` + `hyper_cpp`):**
   - `VectorArena` stores packed vectors in a contiguous `(N, 1250)` `uint8` buffer and passes zero-copy slices to `fast_batch_hamming_search`.
   - On Linux/MSVC toolchains with a C++ compiler, `hyper_cpp` releases the Python GIL (`py::gil_scoped_release`) and scans rows in parallel via OpenMP (`std::popcount` / `__popcnt64` / `__builtin_popcountll`).
   - When `hyper_cpp` is not compiled, `hyperrag` falls back automatically to NumPy's `np.bitwise_count(np.bitwise_xor(...)).sum(axis=1)`.

### Sub-Linear Routing & Neuro-Symbolic Reasoning (Phases 9–12)
4. **CSR SimHash LSH Router (`SimHashLSHIndex`):**
   - Uses `24 × 10`-bit random-bit LSH tables (`num_tables=24`, `bits_per_table=10`, 1,024 buckets/table) backed by flat `uint32` CSR arrays (`bucket_offsets` of shape `(24, 1025)` and `bucket_indices` of shape `(24 * N,)`), eliminating Python dict/list object overhead.
   - Extracts bucket keys directly from packed `uint8` bytes and scores only deduplicated candidate rows via `fast_batch_hamming_search`.
5. **Neuro-Symbolic Triple Extractor (`TripleExtractor`):**
   - Extracts structured `(subject, predicate, object)` triples via Ollama structured JSON Schema (`http://localhost:11434/api/chat`, `temperature: 0`), with a deterministic regex/clause pattern extractor as an offline fallback.
6. **Zero-LLM Role-Filler VSA Reasoning (`VSAReasoningEngine`):**
   - Encodes facts using three orthogonal role basis vectors ($R_{\text{subj}}, R_{\text{pred}}, R_{\text{obj}}$) as $(R_{\text{subj}} \otimes V_s) \otimes (R_{\text{pred}} \otimes V_p) \otimes (R_{\text{obj}} \otimes V_o)$ and bundles them into a composite 10,000-D memory state.
   - Answers symbolic queries with zero LLM calls in $O(1)$ algebraic unbinding + packed `VectorArena` codebook lookup.

---

## Repository Structure

```text
hyperrag/
├── csrc/
│   ├── hyper_kernel.hpp              # Cross-platform POPCOUNT (C++20 / MSVC / GCC) + OpenMP batch scan
│   └── hyper_pybind.cpp              # pybind11 zero-copy NumPy bridge with GIL release
├── src/hyperrag/
│   ├── __init__.py
│   ├── engine.py                     # HypervectorEngine (10,000-D VSA algebra & bit-packing)
│   ├── encoders.py                   # NGramEncoder, SemanticProjectionEncoder, HybridTextEncoder
│   ├── arena.py                      # VectorArena, ProductionHyperRAGIndex, fast_batch_hamming_search
│   ├── routing.py                    # SimHashLSHIndex (24 x 10-bit uint32 CSR LSH router)
│   ├── extractor.py                  # TripleExtractor (Ollama JSON Schema + offline rule fallback)
│   ├── reasoner.py                   # VSAReasoningEngine (zero-LLM role-filler algebraic Q&A)
│   ├── storage.py                    # PersistentVectorStore (np.memmap) & TombstoneManager
│   └── benchmark.py                  # BEIRDataLoader & HyperRAGEvaluator
├── tests/
│   ├── test_core.py                  # Bit-packing, Hamming-cosine equivalence, VectorArena search
│   ├── test_routing.py               # SimHashLSHIndex CSR lookup, clustered recall & scan reduction
│   └── test_reasoning.py             # TripleExtractor & VSAReasoningEngine algebraic recovery
├── benchmarks/
│   ├── run_scifact.py                # End-to-end BEIR SciFact benchmark runner
│   ├── phase9_baseline.py            # FP32 cosine vs. Gaussian/QR binary projection fidelity
│   ├── run_msmarco_1m.py             # 1M MS-MARCO scale benchmark (FAISS FP32 vs. HyperRAG)
│   └── phase12_reasoning_demo.py     # End-to-end text -> triples -> VSA bundling -> algebraic Q&A
├── docs/
│   └── msmarco_1m_benchmark.png      # 1M MS-MARCO comparison chart
├── phase10_msmarco_1m_kaggle.ipynb   # Ready-to-run Kaggle GPU T4 x2 notebook for 1M benchmark
├── pyproject.toml                    # PEP 517 build metadata
└── setup.py                          # Optional C++ extension build with pure-Python fallback
```

---

## Benchmarks

### 1. 1M MS-MARCO Scale Benchmark (`N = 1,000,000`)

Measured on **1,000,000** MS-MARCO passages (`all-MiniLM-L6-v2` 384-D baseline vs. 10,000-D bit-packed `VectorArena` + `24 × 10`-bit CSR `SimHashLSHIndex`):

![1M Benchmark](docs/msmarco_1m_benchmark.png)

| System | Total Index RAM (MB) | p50 Query Latency (ms) | Avg Corpus Scan % | Recall@10 |
| :--- | ---: | ---: | ---: | ---: |
| **FAISS FP32 (`IndexFlatIP`)** | 1,464.84 | 126.89 | 100.00% | 100.00% |
| **HyperRAG (`VectorArena` + CSR LSH)** | **1,283.74** | **24.75** (**5.1x faster**) | **2.71%** | **69.15%** |

### 2. BEIR SciFact Retrieval (`N = 1,000` docs, 70 queries, `NumPy bitwise_count`)

| Metric | Value |
| :--- | :--- |
| **Recall@10** | **87.14%** (61 / 70 hits) |
| **Search Latency** | **7.68 ms / query** |
| **End-to-End Latency** | **48.60 ms / query** |
| **VectorArena RAM (1,250 B/vec)** | **1.22 MB** (`1,250,000` bytes — **8.0x** vs. `int8`, **32.0x** vs. `float32`) |

---

## Quickstart & Testing

### 1. Install
```bash
pip install -e . --no-build-isolation
# Optional benchmark dependencies (faiss-cpu, matplotlib, datasets):
pip install -e ".[benchmark]" --no-build-isolation
```
*(If a C++17/C++20 compiler is available, `hyper_cpp` builds automatically; otherwise `setup.py` logs a warning and installs `hyperrag` with the `np.bitwise_count` backend.)*

### 2. Run Full Test Suite
```bash
pytest -v
```

### 3. Run Benchmarks & Reasoning Demo
```bash
# Phase 12 zero-LLM VSA reasoning demo
python benchmarks/phase12_reasoning_demo.py

# BEIR SciFact retrieval benchmark
python benchmarks/run_scifact.py

# 1M MS-MARCO scale benchmark (or run phase10_msmarco_1m_kaggle.ipynb on Kaggle GPU)
python benchmarks/run_msmarco_1m.py --num-docs 1000000 --num-queries 200 --batch-size 512
```
