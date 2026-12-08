import numpy as np

from .arena import fast_batch_hamming_search


class SimHashLSHIndex:
    """Multi-table SimHash LSH router backed by compact uint32 CSR arrays."""

    def __init__(
        self,
        dim: int = 10000,
        num_tables: int = 24,
        bits_per_table: int = 10,
        seed: int = 42,
    ):
        if bits_per_table > 16:
            raise ValueError("bits_per_table must be <= 16 to fit in uint16 bucket keys.")
        self.dim = dim
        self.num_tables = num_tables
        self.bits_per_table = bits_per_table
        self.num_buckets = 1 << bits_per_table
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
        self.bucket_offsets: np.ndarray | None = None
        self.bucket_indices: np.ndarray | None = None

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
        """Indexes a packed (N, packed_bytes) uint8 matrix into CSR LSH tables."""
        if packed_matrix.ndim != 2:
            raise ValueError("packed_matrix must be 2-dimensional [N, packed_bytes].")
        self.packed_matrix = packed_matrix
        n_rows = packed_matrix.shape[0]
        keys = self._compute_keys(packed_matrix)

        self.bucket_offsets = np.zeros(
            (self.num_tables, self.num_buckets + 1), dtype=np.uint32
        )
        self.bucket_indices = np.empty(self.num_tables * n_rows, dtype=np.uint32)

        for t in range(self.num_tables):
            table_keys = keys[:, t]
            order = np.argsort(table_keys, kind="mergesort").astype(np.uint32)
            counts = np.bincount(table_keys, minlength=self.num_buckets)

            base = t * n_rows
            self.bucket_offsets[t, 0] = base
            self.bucket_offsets[t, 1:] = base + np.cumsum(counts, dtype=np.uint32)
            self.bucket_indices[base : base + n_rows] = order

        return self

    def query_candidates(self, packed_query: np.ndarray) -> np.ndarray:
        """Returns deduplicated candidate row indices matching any LSH bucket."""
        if (
            self.packed_matrix is None
            or self.bucket_offsets is None
            or self.bucket_indices is None
        ):
            return np.empty(0, dtype=np.int64)

        q_keys = self._compute_keys(packed_query)
        slices = []
        for t in range(self.num_tables):
            k = int(q_keys[t])
            start = int(self.bucket_offsets[t, k])
            end = int(self.bucket_offsets[t, k + 1])
            if end > start:
                slices.append(self.bucket_indices[start:end])

        if not slices:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(slices)).astype(np.int64)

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
