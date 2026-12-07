import numpy as np

from .engine import HypervectorEngine


class NGramEncoder:
    """Deterministic Character N-Gram Text Encoder using VSA Permutation & Binding."""

    def __init__(self, engine: HypervectorEngine, n: int = 3):
        self.engine = engine
        self.n = n
        self.alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 "
        self.char_map = {}

        np.random.seed(42)
        for char in self.alphabet:
            self.char_map[char] = self.engine.generate()

    def encode_ngram(self, ngram_str: str) -> np.ndarray:
        ngram_str = ngram_str.lower()
        hv_acc = None
        for pos, char in enumerate(ngram_str):
            char_hv = self.char_map.get(char, self.char_map[" "])
            permuted_char = self.engine.permute(char_hv, shift=pos)
            if hv_acc is None:
                hv_acc = permuted_char
            else:
                hv_acc = self.engine.bind(hv_acc, permuted_char)
        return hv_acc

    def encode_text_ngrams(self, text: str) -> np.ndarray:
        text = text.lower()
        if len(text) < self.n:
            return self.encode_ngram(text.ljust(self.n))
        ngram_hvs = []
        for i in range(len(text) - self.n + 1):
            sub_str = text[i:i + self.n]
            ngram_hvs.append(self.encode_ngram(sub_str))
        return self.engine.bundle(ngram_hvs)


class SemanticProjectionEncoder:
    """Projects 384-D dense neural embeddings into 10,000-D bipolar hypervectors."""

    def __init__(
        self,
        engine: HypervectorEngine,
        model_name: str = "all-MiniLM-L6-v2",
        target_dim: int = 10000,
    ):
        from sentence_transformers import SentenceTransformer

        self.engine = engine
        self.target_dim = target_dim
        self.model = SentenceTransformer(model_name)
        self.dense_dim = self.model.get_sentence_embedding_dimension()

        np.random.seed(42)
        self.W = np.random.normal(0.0, 1.0, size=(self.target_dim, self.dense_dim)).astype(
            np.float32
        )

    def encode_semantic_text(self, text: str) -> np.ndarray:
        dense_emb = self.model.encode(text, convert_to_numpy=True).astype(np.float32)
        projected = np.dot(self.W, dense_emb)
        bipolar_hv = np.sign(projected)
        zeros = (bipolar_hv == 0)
        if np.any(zeros):
            bipolar_hv[zeros] = 1
        return bipolar_hv.astype(np.int8)


class HybridTextEncoder:
    """Unified Hybrid Neural-Symbolic Text Encoder."""

    def __init__(
        self,
        engine: HypervectorEngine,
        ngram_weight: float = 0.4,
        semantic_weight: float = 0.6,
    ):
        self.engine = engine
        self.ngram_weight = ngram_weight
        self.semantic_weight = semantic_weight
        self.ngram_encoder = NGramEncoder(engine, n=3)
        self.semantic_encoder = SemanticProjectionEncoder(engine, target_dim=engine.dim)

    def encode(self, text: str) -> np.ndarray:
        hv_ngram = self.ngram_encoder.encode_text_ngrams(text)
        hv_semantic = self.semantic_encoder.encode_semantic_text(text)
        weighted_sum = (self.ngram_weight * hv_ngram.astype(np.float32)) + (
            self.semantic_weight * hv_semantic.astype(np.float32)
        )
        bipolar_hybrid = np.sign(weighted_sum)
        zeros = (bipolar_hybrid == 0)
        if np.any(zeros):
            bipolar_hybrid[zeros] = 1
        return bipolar_hybrid.astype(np.int8)
