import argparse
import os
import sys
import time

import faiss
import matplotlib
import numpy as np
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hyperrag import SimHashLSHIndex, VectorArena  # noqa: E402


def stream_msmarco(num_docs: int, num_queries: int) -> tuple[list[str], list[str]]:
    """Streams passages and queries from MS-MARCO with automatic dataset fallbacks."""
    passages: list[str] = []
    queries: list[str] = []

    # 1. Try BeIR/msmarco
    try:
        print("Streaming MS-MARCO from 'BeIR/msmarco'...")
        corpus_ds = load_dataset("BeIR/msmarco", "corpus", split="corpus", streaming=True)
        for row in corpus_ds:
            text = f"{row.get('title', '')} {row.get('text', '')}".strip()
            if text:
                passages.append(text)
                if len(passages) >= num_docs:
                    break

        queries_ds = load_dataset("BeIR/msmarco", "queries", split="queries", streaming=True)
        for row in queries_ds:
            q = str(row.get("text", "")).strip()
            if q:
                queries.append(q)
                if len(queries) >= num_queries:
                    break

        if len(passages) == num_docs and len(queries) == num_queries:
            return passages, queries
    except Exception as exc:
        print(f"  'BeIR/msmarco' unavailable ({exc}); trying fallback...")

    # 2. Try irds/msmarco-passage
    passages.clear()
    queries.clear()
    try:
        print("Streaming MS-MARCO from 'irds/msmarco-passage'...")
        docs_ds = load_dataset("irds/msmarco-passage", "docs", split="docs", streaming=True)
        for row in docs_ds:
            text = str(row.get("text", "")).strip()
            if text:
                passages.append(text)
                if len(passages) >= num_docs:
                    break

        queries_ds = load_dataset("irds/msmarco-passage", "queries", split="queries", streaming=True)
        for row in queries_ds:
            q = str(row.get("text", "")).strip()
            if q:
                queries.append(q)
                if len(queries) >= num_queries:
                    break

        if len(passages) == num_docs and len(queries) == num_queries:
            return passages, queries
    except Exception as exc:
        print(f"  'irds/msmarco-passage' unavailable ({exc}); trying fallback...")

    # 3. Fallback: microsoft/ms_marco
    print("Streaming MS-MARCO from 'microsoft/ms_marco' (v1.1)...")
    passages.clear()
    queries.clear()
    seen_passages: set[str] = set()
    ds = load_dataset("microsoft/ms_marco", "v1.1", split="train", streaming=True)
    for row in ds:
        q = str(row.get("query", "")).strip()
        if q and len(queries) < num_queries:
            queries.append(q)

        for p in row.get("passages", {}).get("passage_text", []):
            p_clean = str(p).strip()
            if p_clean and p_clean not in seen_passages and len(passages) < num_docs:
                seen_passages.add(p_clean)
                passages.append(p_clean)

        if len(passages) >= num_docs and len(queries) >= num_queries:
            break

    return passages, queries


def estimate_lsh_bytes(lsh: SimHashLSHIndex) -> int:
    """Returns exact memory footprint of CSR LSH arrays in bytes."""
    total = 0
    if lsh.bucket_offsets is not None:
        total += int(lsh.bucket_offsets.nbytes)
    if lsh.bucket_indices is not None:
        total += int(lsh.bucket_indices.nbytes)
    return total


def plot_benchmark(
    output_path: str,
    faiss_mb: float,
    hyper_arena_mb: float,
    hyper_total_mb: float,
    faiss_p50_ms: float,
    hyper_p50_ms: float,
    hyper_recall_pct: float,
    num_docs: int,
):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(
        f"FAISS FP32 vs. HyperRAG Bit-Packed + SimHash LSH (N={num_docs:,} docs)",
        fontsize=13,
        fontweight="bold",
    )

    # Panel 1: Memory Footprint
    ax = axes[0]
    labels = ["FAISS FP32", "HyperRAG\n(Arena)", "HyperRAG\n(Arena+LSH)"]
    vals = [faiss_mb, hyper_arena_mb, hyper_total_mb]
    bars = ax.bar(labels, vals, color=["#4C72B0", "#55A868", "#8172B3"])
    ax.set_ylabel("Memory (MB)")
    ax.set_title("Memory Footprint")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            f"{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Panel 2: p50 Query Latency
    ax = axes[1]
    labels = ["FAISS FP32", "HyperRAG LSH"]
    vals = [faiss_p50_ms, hyper_p50_ms]
    bars = ax.bar(labels, vals, color=["#4C72B0", "#55A868"])
    ax.set_ylabel("Latency (ms)")
    ax.set_title("p50 Query Latency")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            f"{v:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # Panel 3: Recall@10
    ax = axes[2]
    labels = ["FAISS FP32\n(Reference)", "HyperRAG LSH"]
    vals = [100.0, hyper_recall_pct]
    bars = ax.bar(labels, vals, color=["#4C72B0", "#55A868"])
    ax.set_ylabel("Recall@10 (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Recall@10 vs. Dense Exact")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 10: 1M-Scale FAISS FP32 vs. HyperRAG Bit-Packed + SimHash LSH Benchmark"
    )
    parser.add_argument("--num-docs", type=int, default=1_000_000)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--output-dir", type=str, default="artifacts/msmarco_1m")
    parser.add_argument("--bits-per-table", type=int, default=10)
    parser.add_argument("--num-tables", type=int, default=24)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} | Target Docs: {args.num_docs:,} | Queries: {args.num_queries}")

    passages, queries = stream_msmarco(args.num_docs, args.num_queries)
    n_docs = len(passages)
    n_queries = len(queries)
    print(f"Loaded {n_docs:,} passages and {n_queries:,} queries.")

    model = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    dense_dim = model.get_sentence_embedding_dimension()
    hyper_dim = 10000
    packed_bytes = hyper_dim // 8

    rng = np.random.default_rng(42)
    w_proj = rng.normal(0.0, 1.0, size=(hyper_dim, dense_dim)).astype(np.float32)

    faiss_index = faiss.IndexFlatIP(dense_dim)
    arena = VectorArena(initial_capacity=max(n_docs, 1), dim_bytes=packed_bytes)

    faiss_build_sec = 0.0
    hyper_pack_sec = 0.0

    print("Encoding passages in batches...")
    for start in range(0, n_docs, args.batch_size):
        end = min(start + args.batch_size, n_docs)
        batch_texts = passages[start:end]
        batch_embs = model.encode(
            batch_texts,
            batch_size=args.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)

        t_f = time.perf_counter()
        faiss_index.add(batch_embs)
        faiss_build_sec += time.perf_counter() - t_f

        t_h = time.perf_counter()
        projected = batch_embs @ w_proj.T
        packed_batch = np.packbits(projected > 0, axis=1)
        arena.data[start:end] = packed_batch
        arena.size = end
        hyper_pack_sec += time.perf_counter() - t_h

    t_lsh = time.perf_counter()
    arena_view = arena.get_active_memory_view()
    lsh = SimHashLSHIndex(
        dim=hyper_dim,
        num_tables=args.num_tables,
        bits_per_table=args.bits_per_table,
        seed=42,
    ).build(arena_view)
    lsh_build_sec = time.perf_counter() - t_lsh
    hyper_build_sec = hyper_pack_sec + lsh_build_sec

    # Encode queries
    query_embs = model.encode(
        queries,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    query_packed_mat = np.packbits((query_embs @ w_proj.T) > 0, axis=1)

    top_k = 10
    faiss_latencies_ms: list[float] = []
    hyper_latencies_ms: list[float] = []
    candidate_counts: list[int] = []
    recalls: list[float] = []

    for i in range(n_queries):
        q_f = query_embs[i : i + 1]
        t0 = time.perf_counter()
        _, f_ids = faiss_index.search(q_f, top_k)
        faiss_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        dense_top_k = set(int(idx) for idx in f_ids[0] if idx != -1)

        q_h = query_packed_mat[i]
        t1 = time.perf_counter()
        cands = lsh.query_candidates(q_h)
        h_res = lsh.search(q_h, top_k=top_k)
        hyper_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        candidate_counts.append(int(len(cands)))
        hyper_top_k = {idx for idx, _ in h_res}
        if dense_top_k:
            recalls.append(len(dense_top_k & hyper_top_k) / len(dense_top_k))

    faiss_bytes = n_docs * dense_dim * 4
    hyper_arena_bytes = int(arena_view.nbytes)
    hyper_lsh_bytes = estimate_lsh_bytes(lsh)
    hyper_total_bytes = hyper_arena_bytes + hyper_lsh_bytes

    faiss_mb = faiss_bytes / (1024.0 * 1024.0)
    hyper_arena_mb = hyper_arena_bytes / (1024.0 * 1024.0)
    hyper_total_mb = hyper_total_bytes / (1024.0 * 1024.0)

    faiss_p50 = float(np.percentile(faiss_latencies_ms, 50))
    faiss_p95 = float(np.percentile(faiss_latencies_ms, 95))
    hyper_p50 = float(np.percentile(hyper_latencies_ms, 50))
    hyper_p95 = float(np.percentile(hyper_latencies_ms, 95))
    avg_scan_pct = (float(np.mean(candidate_counts)) / n_docs * 100.0) if n_docs else 0.0
    mean_recall_pct = float(np.mean(recalls) * 100.0) if recalls else 0.0

    chart_path = os.path.join(args.output_dir, "msmarco_1m_benchmark.png")
    plot_benchmark(
        chart_path,
        faiss_mb,
        hyper_arena_mb,
        hyper_total_mb,
        faiss_p50,
        hyper_p50,
        mean_recall_pct,
        n_docs,
    )

    print(f"\nSaved comparison chart: {chart_path}\n")
    print("| System | Index RAM (MB) | Build Time (s) | p50 Latency (ms) | p95 Latency (ms) | Avg Scan % | Recall@10 |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| FAISS FP32 (`IndexFlatIP`) | {faiss_mb:.2f} | {faiss_build_sec:.3f} | "
        f"{faiss_p50:.3f} | {faiss_p95:.3f} | 100.00% | 100.00% |"
    )
    print(
        f"| HyperRAG (`VectorArena` + LSH) | {hyper_total_mb:.2f} ({hyper_arena_mb:.2f} arena) | "
        f"{hyper_build_sec:.3f} | {hyper_p50:.3f} | {hyper_p95:.3f} | {avg_scan_pct:.2f}% | {mean_recall_pct:.2f}% |"
    )


if __name__ == "__main__":
    main()
