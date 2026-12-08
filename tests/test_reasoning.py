import time

from hyperrag import TripleExtractor, VSAReasoningEngine


def test_triple_extractor_offline_and_schema():
    passage = (
        "HyperRAG replaces float32 cosine similarity. "
        "The database caused OOM crash. "
        "OpenMP accelerates Hamming search. "
        "Bit-packing reduced memory footprint."
    )
    extractor = TripleExtractor(backend="rule")
    triples = extractor.extract(passage)

    assert extractor.last_backend_used == "rule"
    assert len(triples) == 4
    for t in triples:
        assert set(t.keys()) == {"subject", "predicate", "object"}
        assert all(isinstance(v, str) and len(v) > 0 for v in t.values())

    assert triples[0] == {
        "subject": "HyperRAG",
        "predicate": "replaces",
        "object": "float32 cosine similarity",
    }
    assert triples[1] == {
        "subject": "database",
        "predicate": "caused",
        "object": "OOM crash",
    }


def test_triple_extractor_auto_fallback_when_ollama_unreachable():
    extractor = TripleExtractor(
        ollama_url="http://127.0.0.1:19999/api/chat",
        backend="auto",
        timeout=0.2,
    )
    triples = extractor.extract("HyperRAG uses bitwise XOR.")
    assert extractor.last_backend_used == "rule"
    assert triples == [
        {"subject": "HyperRAG", "predicate": "uses", "object": "bitwise XOR"}
    ]


def test_vsa_single_and_multi_fact_recovery():
    # Single-fact exact recovery
    single = VSAReasoningEngine(dim=10000, seed=42)
    single.ingest_triples(
        [{"subject": "database", "predicate": "caused", "object": "OOM crash"}]
    )
    res = single.query(subject="database", predicate="caused", top_k=3)
    assert res[0][0] == "oom crash"
    assert res[0][1] == 0
    assert res[0][2] == 1.0

    # Multi-fact bundled recovery
    triples = [
        {"subject": "database", "predicate": "caused", "object": "OOM crash"},
        {
            "subject": "HyperRAG",
            "predicate": "replaces",
            "object": "float32 cosine similarity",
        },
        {"subject": "OpenMP", "predicate": "accelerates", "object": "Hamming search"},
        {"subject": "Bit-packing", "predicate": "reduced", "object": "memory footprint"},
        {"subject": "SimHash", "predicate": "enables", "object": "sub-linear routing"},
    ]
    reasoner = VSAReasoningEngine(dim=10000, seed=42)
    reasoner.ingest_triples(triples)

    q1 = reasoner.query(subject="database", predicate="caused", top_k=3)
    assert q1[0][0] == "oom crash"

    q2 = reasoner.query(
        predicate="replaces", object="float32 cosine similarity", top_k=3
    )
    assert q2[0][0] == "hyperrag"

    q3 = reasoner.query(subject="OpenMP", object="Hamming search", top_k=3)
    assert q3[0][0] == "accelerates"


def test_vsa_submillisecond_query_latency():
    triples = [
        {"subject": f"entity_{i}", "predicate": "relates_to", "object": f"target_{i}"}
        for i in range(15)
    ]
    reasoner = VSAReasoningEngine(dim=10000, seed=42)
    reasoner.ingest_triples(triples)

    # Warm-up
    reasoner.query(subject="entity_0", predicate="relates_to", top_k=3)

    t0 = time.perf_counter()
    iterations = 50
    for _ in range(iterations):
        res = reasoner.query(subject="entity_7", predicate="relates_to", top_k=3)
        assert res[0][0] == "target_7"
    avg_ms = (time.perf_counter() - t0) / iterations * 1000.0

    assert avg_ms < 1.0, f"Expected sub-millisecond query, got {avg_ms:.4f} ms"
