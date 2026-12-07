import os
import numpy as np


class PersistentVectorStore:
    """Disk-backed hypervector storage using OS-level memory mapping."""

    def __init__(self, filepath: str, capacity: int = 100_000, row_bytes: int = 1280):
        self.filepath = filepath
        self.capacity = capacity
        self.row_bytes = row_bytes

        mode = "r+" if os.path.exists(filepath) else "w+"
        self.mmap_view = np.memmap(
            self.filepath,
            dtype=np.uint8,
            mode=mode,
            shape=(self.capacity, self.row_bytes),
        )

    def write_vector(self, index: int, vector_aligned: np.ndarray):
        """Writes a packed/aligned vector directly to disk."""
        self.mmap_view[index, :] = vector_aligned
        self.mmap_view.flush()

    def read_vector(self, index: int) -> np.ndarray:
        """Reads directly from disk (OS handles caching automatically)."""
        return self.mmap_view[index, :]

    def close(self):
        """Safely closes the memory map."""
        if hasattr(self, "mmap_view"):
            del self.mmap_view


class TombstoneManager:
    """O(1) Soft Deletion manager tracking active rows via a boolean mask."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.active_mask = np.zeros(capacity, dtype=np.bool_)
        self.doc_id_to_idx: dict[str, int] = {}
        self.idx_to_doc_id: dict[int, str] = {}

    def add(self, doc_id: str, index: int):
        """Marks a row as active and maps its ID."""
        self.active_mask[index] = True
        self.doc_id_to_idx[doc_id] = index
        self.idx_to_doc_id[index] = doc_id

    def delete(self, doc_id: str):
        """O(1) Soft Delete. Instantly removes the document from search viability."""
        if doc_id not in self.doc_id_to_idx:
            raise KeyError(f"Document {doc_id} not found.")

        idx = self.doc_id_to_idx[doc_id]
        self.active_mask[idx] = False
        del self.doc_id_to_idx[doc_id]
        del self.idx_to_doc_id[idx]

    def apply_tombstones(self, distances: np.ndarray) -> np.ndarray:
        """Masks out deleted/empty rows by setting their distance to Infinity."""
        masked_dists = distances.astype(np.float32)
        masked_dists[~self.active_mask] = np.inf
        return masked_dists
