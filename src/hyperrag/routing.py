from collections import defaultdict
import numpy as np

from .arena import fast_batch_hamming_search


class SimHashLSHIndex:
    """Multi-table SimHash LSH router operating on packed (N, 1250) uint8 vectors."""

    def __init__(
        self,
        dim: int = 10000,
        num_tables: int = 12,
        bits_per_table: int = 16,
        seed: int = 42,
    ):
        if bits_per_table > 16:
            raise ValueError("bits_per_table must be <= 16 to fit in uint16 bucket keys.")
        self.dim = dim
        self.num_tables = num_tables
        self.bits_per_table = bits_per_table
        self.seed = seed

        rng = np.random.default_rng(seed)
        bit_positions = rng.choice(
            dim, size=(num_tables, bits_per_table), replace=False
        )
        self.byte_indices = bit_positions // 8
        # np.packbits defaults to bitorder="big" (MSB is bit 0)
        self.bit_shifts = (7 - (bit_positions % 8)).astype(np.uint8)
        self.weights = (1 << np.arange(bits_per_table, dtype=np.uint32)).astype(
            np.uint16
        )

        self.packed_matrix: np.ndarray | None = None
        self.tables: list[dict[int, list[int]]] = []

    def _compute_keys(self, packed_vectors: np.ndarray) -> np.ndarray:
        """Extracts num_tables uint16 bucket keys directly from packed uint8 bytes."""
        single = packed_vectors.ndim == 1
        mat = packed_vectors[np.newaxis, :] if single else packed_vectors
        bits = (mat[:, self.byte_indices] >> self.bit_shifts) & 1
        keys = np.sum(
            bits.astype(np.uint16) * self.weights, axis=2, dtype=np.uint16
        )
        return keys[0] if single else keys

    def build(self, packed_matrix: np.ndarray) -> "SimHashLSHIndex":
        """Indexes a packed (N, packed_bytes) uint8 matrix into LSH tables."""
        if packed_matrix.ndim != 2:
            raise ValueError("packed_matrix must be 2-dimensional [N, packed_bytes].")
        self.packed_matrix = packed_matrix
        keys = self._compute_keys(packed_matrix)

        self.tables = [defaultdict(list) for _ in range(self.num_tables)]
        for row_idx in range(packed_matrix.shape[0]):
            row_keys = keys[row_idx]
            for t in range(self.num_tables):
                self.tables[t][int(row_keys[t])].append(row_idx)
        return self

    def query_candidates(self, packed_query: np.ndarray) -> np.ndarray:
        """Returns deduplicated candidate row indices matching any LSH bucket."""
        if self.packed_matrix is None:
            return np.empty(0, dtype=np.int64)

        q_keys = self._compute_keys(packed_query)
        candidates: list[int] = []
        for t in range(self.num_tables):
            bucket = self.tables[t].get(int(q_keys[t]))
            if bucket:
                candidates.extend(bucket)

        if not candidates:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.asarray(candidates, dtype=np.int64))

    def search(
        self, packed_query: np.ndarray, top_k: int = 10
    ) -> list[tuple[int, int]]:
        """Scores LSH candidates with fast_batch_hamming_search and returns top_k."""
        candidates = self.query_candidates(packed_query)
        if candidates.size == 0 or self.packed_matrix is None:
            return []

        candidate_matrix = self.packed_matrix[candidates]
        distances = fast_batch_hamming_search(candidate_matrix, packed_query)
        order = np.argsort(distances)[: min(top_k, len(distances))]
        return [(int(candidates[i]), int(distances[i])) for i in order]
