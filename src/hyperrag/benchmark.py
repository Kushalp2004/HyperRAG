import json
import os
import time
import zipfile
from typing import Optional

import requests

from .arena import HAS_CPP, ProductionHyperRAGIndex, VectorArena
from .encoders import HybridTextEncoder
from .engine import HypervectorEngine


class BEIRDataLoader:
    """Downloads and parses BEIR datasets (Corpus, Queries, and Qrels) for benchmarking."""

    def __init__(self, dataset_name: str = "scifact", data_dir: str = "./datasets"):
        self.dataset_name = dataset_name
        self.data_dir = data_dir
        self.dataset_path = os.path.join(data_dir, dataset_name)

    def download_and_extract(self):
        """Fetches the dataset from the official public BEIR repository."""
        os.makedirs(self.data_dir, exist_ok=True)
        zip_path = os.path.join(self.data_dir, f"{self.dataset_name}.zip")

        if not os.path.exists(self.dataset_path):
            print(f"Downloading {self.dataset_name} dataset...")
            url = (
                f"https://public.ukp.informatik.tu-darmstadt.de/"
                f"thakur/BEIR/datasets/{self.dataset_name}.zip"
            )
            with requests.get(url, stream=True, timeout=120) as resp:
                resp.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)

            print(f"Extracting {self.dataset_name}.zip...")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(self.data_dir)

            os.remove(zip_path)

        print(f"Dataset '{self.dataset_name}' is ready at {self.dataset_path}")

    def load_corpus(self) -> dict[str, str]:
        """Loads the documents into a {doc_id: text} dictionary."""
        corpus_file = os.path.join(self.dataset_path, "corpus.jsonl")
        corpus: dict[str, str] = {}
        with open(corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                doc = json.loads(line)
                corpus[doc["_id"]] = f"{doc.get('title', '')} {doc.get('text', '')}".strip()
        return corpus

    def load_queries(self) -> dict[str, str]:
        """Loads the test queries into a {query_id: text} dictionary."""
        queries_file = os.path.join(self.dataset_path, "queries.jsonl")
        queries: dict[str, str] = {}
        with open(queries_file, "r", encoding="utf-8") as f:
            for line in f:
                q = json.loads(line)
                queries[q["_id"]] = q["text"]
        return queries

    def load_qrels(self, split: str = "test") -> dict[str, list[str]]:
        """Loads ground-truth relevance judgments from qrels/<split>.tsv."""
        qrels: dict[str, list[str]] = {}
        qrels_file = os.path.join(self.dataset_path, "qrels", f"{split}.tsv")
        if not os.path.exists(qrels_file):
            return qrels

        with open(qrels_file, "r", encoding="utf-8") as f:
            next(f)  # skip header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 3:
                    q_id, doc_id, score = parts
                elif len(parts) == 4:
                    q_id, _, doc_id, score = parts
                else:
                    continue

                if int(score) > 0:
                    qrels.setdefault(q_id, []).append(doc_id)
        return qrels


class HyperRAGEvaluator:
    """End-to-End Evaluation Pipeline using 1,250-byte bit-packed VectorArena."""

    def __init__(
        self,
        engine: Optional[HypervectorEngine] = None,
        encoder: Optional[HybridTextEncoder] = None,
        dim: int = 10000,
    ):
        self.engine = engine or HypervectorEngine(dim=dim)
        self.encoder = encoder or HybridTextEncoder(self.engine)
        self.dim = self.engine.dim
        self.index = ProductionHyperRAGIndex(dim_bytes=self.engine.packed_bytes)
        self.corpus_id_set: set[str] = set()

    def ingest_corpus(self, corpus: dict[str, str], limit: int = 1000) -> float:
        """Encodes, bit-packs (1,250 bytes), and stores documents in VectorArena."""
        items = list(corpus.items())[:limit]
        self.index = ProductionHyperRAGIndex(dim_bytes=self.engine.packed_bytes)
        self.index.arena = VectorArena(
            initial_capacity=max(len(items), 1), dim_bytes=self.engine.packed_bytes
        )
        self.corpus_id_set.clear()

        print(f"Ingesting {len(items)} documents into 1,250-byte VectorArena...")
        t0 = time.perf_counter()
        for idx, (doc_id, text) in enumerate(items):
            bipolar_hv = self.encoder.encode(text)
            packed_hv = self.engine.pack(bipolar_hv)
            self.index.ingest(doc_id, packed_hv)
            self.corpus_id_set.add(doc_id)

            if (idx + 1) % 250 == 0:
                print(f"  Encoded & packed {idx + 1}/{len(items)}...")

        ingest_time = time.perf_counter() - t0
        print(f"Ingestion complete in {ingest_time:.2f}s.")
        return ingest_time

    def evaluate(
        self,
        queries: dict[str, str],
        qrels: dict[str, list[str]],
        k: int = 10,
        limit: int = 100,
    ) -> dict:
        """Evaluates Recall@K, query latency, and bit-packed arena RAM footprint."""
        print(f"\nEvaluating up to {limit} queries (Top-{k} Retrieval)...")
        hits = 0
        total = 0
        encode_time_sec = 0.0
        search_time_sec = 0.0

        t_eval_start = time.perf_counter()
        for q_id, query_text in queries.items():
            if total >= limit:
                break
            if q_id not in qrels:
                continue

            valid_targets = [tid for tid in qrels[q_id] if tid in self.corpus_id_set]
            if not valid_targets:
                continue

            total += 1

            t_enc = time.perf_counter()
            query_packed = self.engine.pack(self.encoder.encode(query_text))
            encode_time_sec += time.perf_counter() - t_enc

            t_srch = time.perf_counter()
            top_results = self.index.search(query_packed, top_k=k)
            search_time_sec += time.perf_counter() - t_srch

            top_k_doc_ids = [doc_id for doc_id, _ in top_results]
            if any(target in top_k_doc_ids for target in valid_targets):
                hits += 1

        eval_time_sec = time.perf_counter() - t_eval_start
        recall_at_k = (hits / total) if total > 0 else 0.0
        active_bytes = int(self.index.arena.get_active_memory_view().nbytes)
        num_docs = self.index.arena.size

        return {
            "backend": "hyper_cpp (OpenMP)" if HAS_CPP else "NumPy (bitwise_count)",
            "num_docs": num_docs,
            "total_evaluated": total,
            "hits": hits,
            "recall_at_k": recall_at_k,
            "eval_time_sec": eval_time_sec,
            "encode_time_sec": encode_time_sec,
            "search_time_sec": search_time_sec,
            "avg_search_ms": (search_time_sec / total * 1000.0) if total > 0 else 0.0,
            "avg_e2e_ms": (eval_time_sec / total * 1000.0) if total > 0 else 0.0,
            "arena_bytes": active_bytes,
            "unpacked_int8_bytes": num_docs * self.dim,
            "unpacked_f32_bytes": num_docs * self.dim * 4,
        }
