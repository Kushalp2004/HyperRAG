import numpy as np


class HypervectorEngine:
    """Production-Grade Vector Symbolic Architecture Engine (Phase 1 Capstone).
    Supports 10,000-D Bipolar (-1, +1) and Packed Binary uint8 Hypervectors.
    """

    def __init__(self, dim: int = 10000):
        if dim % 8 != 0:
            raise ValueError("Dimension must be divisible by 8 for bit-packing.")
        self.dim = dim
        self.packed_bytes = dim // 8

    def generate(self) -> np.ndarray:
        """Generates a random D-dimensional bipolar (-1, +1) hypervector."""
        return np.random.choice([-1, 1], size=self.dim).astype(np.int8)

    def similarity(self, u: np.ndarray, v: np.ndarray) -> float:
        """Computes normalized cosine similarity, upcasting to int64 to avoid overflow."""
        dot_prod = np.dot(u.astype(np.int64), v.astype(np.int64))
        return float(dot_prod / self.dim)

    def bind(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Binds two hypervectors via Hadamard product."""
        return (u * v).astype(np.int8)

    def unbind(self, bound_hv: np.ndarray, key_hv: np.ndarray) -> np.ndarray:
        """Unbinds a key hypervector using self-inversion."""
        return (bound_hv * key_hv).astype(np.int8)

    def bundle(self, vectors: list[np.ndarray]) -> np.ndarray:
        """Bundles multiple hypervectors into a single superposition vector."""
        summed = np.sum(vectors, axis=0, dtype=np.int32)
        zeros = (summed == 0)
        if np.any(zeros):
            summed[zeros] = np.random.choice([-1, 1], size=np.sum(zeros))
        return np.sign(summed).astype(np.int8)

    def permute(self, u: np.ndarray, shift: int = 1) -> np.ndarray:
        """Permutes hypervector via circular bit-shift."""
        return np.roll(u, shift)

    def unpermute(self, u: np.ndarray, shift: int = 1) -> np.ndarray:
        """Reverses circular bit-shift permutation."""
        return np.roll(u, -shift)

    def pack(self, bipolar_hv: np.ndarray) -> np.ndarray:
        """Packs a bipolar (-1, +1) vector into uint8 bit-array."""
        return np.packbits((bipolar_hv > 0).astype(np.uint8))

    def hamming_distance(self, u_packed: np.ndarray, v_packed: np.ndarray) -> int:
        """Calculates exact Hamming distance between packed uint8 hypervectors."""
        xor_res = np.bitwise_xor(u_packed, v_packed)
        return int(np.sum(np.unpackbits(xor_res)))

    def query_memory(self, memory_hv: np.ndarray, key_hv: np.ndarray) -> np.ndarray:
        """Unbinds a key hypervector from a bundled superposition memory hypervector."""
        return self.unbind(memory_hv, key_hv)
