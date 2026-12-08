import numpy as np

from hyperrag import (
    HypervectorEngine,
    SimHashLSHIndex,
    VectorArena,
    fast_batch_hamming_search,
)


def _make_clustered_arena(
    num_clusters: int = 20,
    per_cluster: int = 50,
    flip_prob: float = 0.08,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    engine = HypervectorEngine(dim=10000)
    arena = VectorArena(initial_capacity=num_clusters * per_cluster, dim_bytes=1250)

    centers = []
    for _ in range(num_clusters):
        center = rng.choice([-1, 1], size=10000).astype(np.int8)
        centers.append(center)
        for _ in range(per_cluster):
            flips = rng.random(10000) < flip_prob
            vec = np.where(flips, -center, center).astype(np.int8)
            arena.add(engine.pack(vec))

    return engine, arena, centers


def test_lsh_exact_match_lookup():
    rng = np.random.default_rng(123)
    engine = HypervectorEngine(dim=10000)
    arena = VectorArena(initial_capacity=500, dim_bytes=1250)

    for _ in range(500):
        vec = rng.choice([-1, 1], size=10000).astype(np.int8)
        arena.add(engine.pack(vec))

    matrix = arena.get_active_memory_view()
    lsh = SimHashLSHIndex(dim=10000, num_tables=24, bits_per_table=10, seed=42).build(
        matrix
    )

    assert lsh.bucket_offsets is not None and lsh.bucket_offsets.dtype == np.uint32
    assert lsh.bucket_offsets.shape == (24, 1025)
    assert lsh.bucket_indices is not None and lsh.bucket_indices.dtype == np.uint32
    assert lsh.bucket_indices.shape == (24 * len(matrix),)

    target_idx = 275
    query = matrix[target_idx]
    candidates = lsh.query_candidates(query)

    assert target_idx in candidates
    assert len(candidates) < len(matrix)

    results = lsh.search(query, top_k=5)
    assert results[0] == (target_idx, 0)


def test_lsh_clustered_recall_and_scan_reduction():
    engine, arena, centers = _make_clustered_arena(
        num_clusters=20, per_cluster=50, flip_prob=0.04, seed=99
    )
    matrix = arena.get_active_memory_view()
    N = matrix.shape[0]

    lsh = SimHashLSHIndex(dim=10000, num_tables=24, bits_per_table=10, seed=42).build(
        matrix
    )

    rng = np.random.default_rng(7)
    top_k = 10
    recalls = []
    candidate_counts = []

    for center in centers:
        flips = rng.random(10000) < 0.04
        query = engine.pack(np.where(flips, -center, center).astype(np.int8))

        brute_dists = fast_batch_hamming_search(matrix, query)
        brute_top_k = set(np.argsort(brute_dists)[:top_k].tolist())

        candidates = lsh.query_candidates(query)
        candidate_counts.append(len(candidates))

        lsh_results = lsh.search(query, top_k=top_k)
        lsh_top_k = {idx for idx, _ in lsh_results}

        recalls.append(len(brute_top_k & lsh_top_k) / top_k)

    mean_recall = float(np.mean(recalls))
    mean_candidates = float(np.mean(candidate_counts))

    assert mean_recall > 0.90, f"Expected >90% recall vs brute-force, got {mean_recall:.2%}"
    assert mean_candidates < N * 0.25, (
        f"Expected significant scan reduction, scanned {mean_candidates:.1f}/{N}"
    )
