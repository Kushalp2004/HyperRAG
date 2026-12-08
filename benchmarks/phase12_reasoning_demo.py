import time

from hyperrag import TripleExtractor, VSAReasoningEngine


def main():
    passage = (
        "HyperRAG replaces float32 cosine similarity. "
        "The database caused OOM crash. "
        "OpenMP accelerates Hamming search. "
        "Bit-packing reduced memory footprint. "
        "SimHash enables sub-linear routing."
    )

    print("=== PHASE 11: NEURO-SYMBOLIC TRIPLE EXTRACTION ===")
    extractor = TripleExtractor(backend="auto", timeout=0.5)
    triples = extractor.extract(passage)
    print(f"Backend used : {extractor.last_backend_used}")
    print(f"Extracted    : {len(triples)} triples")
    for t in triples:
        print(f"  ({t['subject']}, {t['predicate']}, {t['object']})")

    print("\n=== PHASE 12: ROLE-FILLER VSA REASONING ===")
    reasoner = VSAReasoningEngine(dim=10000, seed=42)
    ingested = reasoner.ingest_triples(triples)
    print(
        f"Bundled {ingested} facts into 10,000-D memory "
        f"(codebook: {len(reasoner.idx_to_symbol)} symbols, "
        f"{reasoner.codebook_arena.get_active_memory_view().nbytes:,} bytes packed)"
    )

    queries = [
        {"subject": "database", "predicate": "caused"},
        {"predicate": "replaces", "object": "float32 cosine similarity"},
        {"subject": "OpenMP", "object": "Hamming search"},
        {"subject": "Bit-packing", "predicate": "reduced"},
    ]

    print("\n--- ZERO-LLM ALGEBRAIC Q&A ---")
    for q in queries:
        t0 = time.perf_counter()
        results = reasoner.query(**q, top_k=3)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        top_symbol, dist, sim = results[0]
        print(
            f"Query {q} -> '{top_symbol}' "
            f"(Hamming={dist}, Sim={sim:.4f}, Latency={latency_ms:.3f} ms)"
        )


if __name__ == "__main__":
    main()
