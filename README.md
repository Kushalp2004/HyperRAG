# HyperRAG

**HyperRAG** is a memory-efficient, 10,000-dimensional vector retrieval engine built in Python and C++ (OpenMP + pybind11) that replaces standard `float32` cosine similarity with **bitwise `XOR` and `POPCOUNT`** operations on 8:1 bit-packed hypervectors.

---

## Architecture Overview

1. **10,000-D Bipolar VSA/HDC Encoding (`HybridTextEncoder`):**
   - **Lexical/Subword (`NGramEncoder`):** Encodes character 3-grams using Vector Symbolic Architecture (VSA) circular permutation (`np.roll`) and Hadamard binding, then bundles them via majority vote.
   - **Semantic (`SemanticProjectionEncoder`):** Projects 384-D `all-MiniLM-L6-v2` embeddings through a fixed `(10000, 384)` Gaussian matrix and thresholds via `np.sign` into $\{-1, +1\}^{10000}$.
   - **Hybrid Fusion:** Combines both signals (`0.4 * ngram + 0.6 * semantic`) into a single 10,000-D bipolar vector.
2. **8:1 Bit-Packing (1,250 bytes/vector):**
   - `HypervectorEngine.pack()` packs 10,000 bipolar dimensions into `1,250` `uint8` bytes (`np.packbits`), cutting memory by **8x** vs. unpacked `int8` and **32x** vs. unpacked `float32`.
3. **Hardware `XOR + POPCOUNT` Search (`VectorArena` + `hyper_cpp`):**
   - `VectorArena` stores packed vectors in a contiguous `(N, 1250)` `uint8` buffer and passes zero-copy slices to `fast_batch_hamming_search`.
   - On Linux/MSVC toolchains with a C++ compiler, `hyper_cpp` releases the Python GIL (`py::gil_scoped_release`) and scans rows in parallel via OpenMP (`std::popcount` / `__popcnt64` / `__builtin_popcountll`).
   - When `hyper_cpp` is not compiled, `hyperrag` falls back automatically to NumPy's `np.bitwise_count(np.bitwise_xor(...)).sum(axis=1)`.

---

## Repository Structure

```text
hyperrag/
├── csrc/
│   ├── hyper_kernel.hpp       # Cross-platform POPCOUNT (C++20 / MSVC / GCC) + OpenMP batch scan
│   └── hyper_pybind.cpp       # pybind11 zero-copy NumPy bridge with GIL release
├── src/hyperrag/
│   ├── __init__.py
│   ├── engine.py              # HypervectorEngine (10,000-D VSA algebra & bit-packing)
│   ├── encoders.py            # NGramEncoder, SemanticProjectionEncoder, HybridTextEncoder
│   ├── arena.py               # VectorArena, ProductionHyperRAGIndex, fast_batch_hamming_search
│   ├── storage.py             # PersistentVectorStore (np.memmap) & TombstoneManager
│   └── benchmark.py           # BEIRDataLoader & HyperRAGEvaluator
├── tests/
│   └── test_core.py           # pytest suite (compression, Hamming-cosine equivalence, arena, search)
├── benchmarks/
│   └── run_scifact.py         # End-to-end BEIR SciFact benchmark runner
├── phase1_vsa_math_core.ipynb # Original Phase 1–8 development notebooks
├── ...
├── pyproject.toml             # PEP 517 build metadata
└── setup.py                   # Optional C++ extension build with pure-Python fallback
```

---

## Verified BEIR SciFact Benchmark

Measured on the **BEIR SciFact** subset (**1,000** corpus documents, **70** matching test queries, `Top-10` retrieval, `NumPy (bitwise_count)` backend):

| Metric | Value |
| :--- | :--- |
| **Recall@10** | **87.14%** (61 / 70 hits) |
| **Search Latency** | **7.68 ms / query** |
| **Encode Latency** | **40.72 ms / query** |
| **End-to-End Latency** | **48.60 ms / query** |
| **VectorArena RAM (1,250 B/vec)** | **1.22 MB** (`1,250,000` bytes / `1,220.70 KB`) |
| **vs. Unpacked `int8` (10,000-D)** | `9.54 MB` (**8.0x** memory reduction) |
| **vs. Unpacked `float32` (10,000-D)** | `38.15 MB` (**32.0x** memory reduction) |

---

## Quickstart & Testing

### 1. Install
```bash
pip install -e . --no-build-isolation
```
*(If a C++17/C++20 compiler is available, `hyper_cpp` builds automatically; otherwise `setup.py` logs a warning and installs `hyperrag` with the `np.bitwise_count` backend.)*

Runtime dependencies: `numpy`, `sentence-transformers` (with compatible `torch` / `transformers`), `requests`, and `pytest` for testing.

### 2. Run Core Tests
```bash
pytest -v
```

### 3. Reproduce BEIR SciFact Benchmark
```bash
python benchmarks/run_scifact.py
```
