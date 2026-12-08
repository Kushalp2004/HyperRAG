import hashlib
from typing import Optional

import numpy as np

from .arena import VectorArena, fast_batch_hamming_search
from .engine import HypervectorEngine


def _normalize_symbol(text: str) -> str:
    return " ".join(text.strip().lower().split())


class VSAReasoningEngine:
    """Role-Filler VSA Reasoning Engine over 10,000-D bipolar & 1,250-B packed memory."""

    def __init__(self, dim: int = 10000, seed: int = 42):
        self.engine = HypervectorEngine(dim=dim)
        self.dim = dim
        self.seed = seed

        rng = np.random.default_rng(seed)
        self.R_subj = self._random_bipolar(rng)
        self.R_pred = self._random_bipolar(rng)
        self.R_obj = self._random_bipolar(rng)

        self.symbol_to_bipolar: dict[str, np.ndarray] = {}
        self.symbol_to_idx: dict[str, int] = {}
        self.idx_to_symbol: list[str] = []
        self.codebook_arena = VectorArena(
            initial_capacity=256, dim_bytes=self.engine.packed_bytes
        )

        self.fact_vectors: list[np.ndarray] = []
        self.memory_hv: Optional[np.ndarray] = None

    def _random_bipolar(self, rng: np.random.Generator) -> np.ndarray:
        return rng.choice([-1, 1], size=self.dim).astype(np.int8)

    def _get_or_create_symbol(self, label: str) -> np.ndarray:
        norm = _normalize_symbol(label)
        if norm in self.symbol_to_bipolar:
            return self.symbol_to_bipolar[norm]

        # Deterministic per-symbol seed so symbols are order-independent
        digest = hashlib.blake2b(norm.encode("utf-8"), digest_size=8).digest()
        sym_seed = int.from_bytes(digest, "little") ^ self.seed
        sym_rng = np.random.default_rng(sym_seed)
        bipolar = self._random_bipolar(sym_rng)
        packed = self.engine.pack(bipolar)

        idx = len(self.idx_to_symbol)
        self.symbol_to_bipolar[norm] = bipolar
        self.symbol_to_idx[norm] = idx
        self.idx_to_symbol.append(norm)
        self.codebook_arena.add(packed)
        return bipolar

    def ingest_triples(self, triples: list[dict[str, str]]) -> int:
        """Encodes each triple as (R_subj*V_s) * (R_pred*V_p) * (R_obj*V_o)."""
        count = 0
        for triple in triples:
            v_s = self._get_or_create_symbol(triple["subject"])
            v_p = self._get_or_create_symbol(triple["predicate"])
            v_o = self._get_or_create_symbol(triple["object"])

            role_s = self.engine.bind(self.R_subj, v_s)
            role_p = self.engine.bind(self.R_pred, v_p)
            role_o = self.engine.bind(self.R_obj, v_o)

            fact_hv = self.engine.bind(self.engine.bind(role_s, role_p), role_o)
            self.fact_vectors.append(fact_hv)
            count += 1

        if self.fact_vectors:
            self.bundle_memory()
        return count

    def bundle_memory(self) -> np.ndarray:
        """Superposes all ingested fact vectors into a single 10,000-D memory state."""
        if not self.fact_vectors:
            raise ValueError("No facts ingested to bundle.")
        self.memory_hv = self.engine.bundle(self.fact_vectors)
        return self.memory_hv

    def query(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        object: Optional[str] = None,
        top_k: int = 5,
    ) -> list[tuple[str, int, float]]:
        """Zero-LLM algebraic query: exactly one of (subject, predicate, object) is None."""
        if self.memory_hv is None:
            raise ValueError("Memory is empty. Call ingest_triples() first.")

        none_count = sum(x is None for x in (subject, predicate, object))
        if none_count != 1:
            raise ValueError(
                "Exactly one of (subject, predicate, object) must be None."
            )

        known_terms: list[np.ndarray] = []
        if subject is not None:
            known_terms.append(
                self.engine.bind(self.R_subj, self._get_or_create_symbol(subject))
            )
        if predicate is not None:
            known_terms.append(
                self.engine.bind(self.R_pred, self._get_or_create_symbol(predicate))
            )
        if object is not None:
            known_terms.append(
                self.engine.bind(self.R_obj, self._get_or_create_symbol(object))
            )

        if subject is None:
            target_role = self.R_subj
        elif predicate is None:
            target_role = self.R_pred
        else:
            target_role = self.R_obj

        # Unbind both known role-filler terms and target role basis
        recovered = self.engine.unbind(self.memory_hv, known_terms[0])
        recovered = self.engine.unbind(recovered, known_terms[1])
        recovered = self.engine.unbind(recovered, target_role)

        recovered_packed = self.engine.pack(recovered)
        codebook_view = self.codebook_arena.get_active_memory_view()
        distances = fast_batch_hamming_search(codebook_view, recovered_packed)

        order = np.argsort(distances)[: min(top_k, len(distances))]
        results: list[tuple[str, int, float]] = []
        for idx in order:
            dist = int(distances[idx])
            sim = 1.0 - (2.0 * dist / self.dim)
            results.append((self.idx_to_symbol[int(idx)], dist, round(sim, 4)))
        return results
