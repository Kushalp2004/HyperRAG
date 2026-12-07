import numpy as np

from hyperrag import (
    HAS_CPP,
    HybridTextEncoder,
    HypervectorEngine,
    ProductionHyperRAGIndex,
    VectorArena,
    fast_batch_hamming_search,
)


def test_bit_packing_compression():
    engine = HypervectorEngine(dim=10000)
    bipolar = engine.generate()
    packed = engine.pack(bipolar)

    assert bipolar.shape == (10000,)
    assert bipolar.dtype == np.int8
    assert packed.shape == (1250,)
    assert packed.dtype == np.uint8
    assert packed.nbytes == 1250
    # 8x smaller than int8 (10,000 B), 32x smaller than float32 (40,000 B)
    assert bipolar.nbytes / packed.nbytes == 8.0


def test_hamming_vs_cosine_equivalence():
    np.random.seed(123)
    engine = HypervectorEngine(dim=10000)
    query_bipolar = engine.generate()
    query_packed = engine.pack(query_bipolar)

    docs_bipolar = [engine.generate() for _ in range(10)]
    docs_bipolar[0] = query_bipolar.copy()
    docs_bipolar[1] = -query_bipolar.copy()

    matrix = np.vstack([engine.pack(d) for d in docs_bipolar])
    batch_distances = fast_batch_hamming_search(matrix, query_packed)

    assert batch_distances.shape == (10,)
    assert batch_distances[0] == 0
    assert batch_distances[1] == 10000

    for i, doc_bipolar in enumerate(docs_bipolar):
        cosine_sim = engine.similarity(query_bipolar, doc_bipolar)
        hamming_dist = int(batch_distances[i])
        sim_from_hamming = 1.0 - (2.0 * hamming_dist / engine.dim)
        assert hamming_dist == engine.hamming_distance(query_packed, matrix[i])
        assert np.isclose(cosine_sim, sim_from_hamming, atol=1e-6)


def test_vector_arena_growth_and_search():
    np.random.seed(7)
    engine = HypervectorEngine(dim=10000)
    arena = VectorArena(initial_capacity=2, dim_bytes=engine.packed_bytes)

    vectors = [engine.pack(engine.generate()) for _ in range(5)]
    for v in vectors:
        arena.add(v)

    assert arena.size == 5
    assert arena.capacity >= 5
    view = arena.get_active_memory_view()
    assert view.shape == (5, 1250)
    assert view.dtype == np.uint8

    distances = fast_batch_hamming_search(view, vectors[3])
    assert int(np.argmin(distances)) == 3
    assert int(distances[3]) == 0


def test_five_sentence_semantic_search():
    sentences = [
        "HyperRAG compresses 10,000-D vectors into 1,250 bytes using bit-packing.",
        "Bitwise XOR and POPCOUNT replace floating-point cosine similarity.",
        "PostgreSQL uses B-tree indexes for fast relational database lookups.",
        "Sourdough bread fermentation relies on wild yeast and lactobacilli.",
        "OpenMP parallelizes Hamming distance scans across multiple CPU cores.",
    ]

    engine = HypervectorEngine(dim=10000)
    encoder = HybridTextEncoder(engine)
    index = ProductionHyperRAGIndex(dim_bytes=engine.packed_bytes)

    for idx, text in enumerate(sentences):
        packed = engine.pack(encoder.encode(text))
        assert packed.shape == (1250,)
        index.ingest(f"doc_{idx}", packed)

    query = "How does HyperRAG speed up vector similarity search with XOR and POPCOUNT?"
    query_packed = engine.pack(encoder.encode(query))
    results = index.search(query_packed, top_k=5)

    assert isinstance(HAS_CPP, bool)
    assert len(results) == 5
    top_2_ids = {doc_id for doc_id, _ in results[:2]}
    # Top 2 results must come from the 3 HyperRAG/vector-search sentences (not PostgreSQL/sourdough)
    assert top_2_ids.issubset({"doc_0", "doc_1", "doc_4"})
    assert "doc_3" not in top_2_ids
    dists = [dist for _, dist in results]
    assert dists == sorted(dists)
