import numpy as np

try:
    import hyper_cpp

    HAS_CPP = True
except ImportError:
    hyper_cpp = None
    HAS_CPP = False


def fast_batch_hamming_search(matrix: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Compute Hamming distances using hyper_cpp if available, else NumPy bitwise_count."""
    if HAS_CPP:
        return hyper_cpp.fast_batch_hamming_search(matrix, query)
    xor_result = np.bitwise_xor(matrix, query)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(xor_result).sum(axis=1, dtype=np.uint32)
    return np.unpackbits(xor_result, axis=1).sum(axis=1, dtype=np.uint32)


class VectorArena:
    """Contiguous pre-allocated uint8 memory arena with amortized O(1) growth."""

    def __init__(self, initial_capacity: int = 1024, dim_bytes: int = 1250):
        self.capacity = initial_capacity
        self.dim_bytes = dim_bytes
        self.data = np.zeros((self.capacity, self.dim_bytes), dtype=np.uint8)
        self.size = 0

    def add(self, packed_vector: np.ndarray):
        """Amortized O(1) insertion."""
        if self.size >= self.capacity:
            new_capacity = self.capacity * 2
            new_data = np.zeros((new_capacity, self.dim_bytes), dtype=np.uint8)
            new_data[: self.size] = self.data
            self.data = new_data
            self.capacity = new_capacity

        self.data[self.size] = packed_vector
        self.size += 1

    def get_active_memory_view(self) -> np.ndarray:
        """Returns a zero-copy slice of only the filled rows."""
        return self.data[: self.size]


class ProductionHyperRAGIndex:
    """Production index backed by VectorArena and hyper_cpp (with NumPy fallback)."""

    def __init__(self, dim_bytes: int = 1250):
        self.arena = VectorArena(initial_capacity=10000, dim_bytes=dim_bytes)
        self.doc_metadata: list[str] = []

    def ingest(self, doc_id: str, packed_vector: np.ndarray):
        """O(1) ingestion using the Memory Arena."""
        self.arena.add(packed_vector)
        self.doc_metadata.append(doc_id)

    def search(self, query_packed: np.ndarray, top_k: int = 5) -> list[tuple[str, int]]:
        """Zero-copy memory pass to the active Hamming search backend."""
        memory_view = self.arena.get_active_memory_view()
        if memory_view.shape[0] == 0:
            return []

        distances = fast_batch_hamming_search(memory_view, query_packed)
        top_indices = np.argsort(distances)[: min(top_k, len(distances))]
        return [(self.doc_metadata[idx], int(distances[idx])) for idx in top_indices]
