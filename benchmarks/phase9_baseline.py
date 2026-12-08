import numpy as np
from sentence_transformers import SentenceTransformer

from hyperrag import HypervectorEngine


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def project_and_pack(
    engine: HypervectorEngine, proj_matrix: np.ndarray, emb: np.ndarray
) -> np.ndarray:
    projected = np.dot(proj_matrix, emb)
    bipolar = np.sign(projected)
    bipolar[bipolar == 0] = 1
    return engine.pack(bipolar.astype(np.int8))


def spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(np.dot(rx, ry) / denom) if denom > 0 else 0.0


def main():
    pairs = [
        (
            "paraphrase",
            "Bitwise XOR and POPCOUNT replace floating-point cosine similarity.",
            "Binary XOR and population count compute vector similarity without floats.",
        ),
        (
            "paraphrase",
            "HyperRAG compresses 10,000-D vectors into 1,250 bytes.",
            "10,000-dimensional embeddings are bit-packed into 1.25 KB arrays.",
        ),
        (
            "paraphrase",
            "Memory-mapped files persist vector stores directly on disk.",
            "OS mmap backs large hypervector arrays on SSD storage.",
        ),
        (
            "related",
            "OpenMP parallelizes Hamming distance scans across CPU cores.",
            "Multi-core CPU threads accelerate binary similarity search.",
        ),
        (
            "unrelated",
            "Bitwise XOR and POPCOUNT replace floating-point cosine similarity.",
            "Sourdough bread fermentation relies on wild yeast and lactobacilli.",
        ),
        (
            "unrelated",
            "Memory-mapped files persist vector stores directly on disk.",
            "The Amazon rainforest produces a vast variety of tropical flora.",
        ),
        (
            "unrelated",
            "PostgreSQL uses B-tree indexes for relational database queries.",
            "Classical violin concertos require years of bow technique practice.",
        ),
        (
            "unrelated",
            "Neural sentence transformers encode text into 384-D embeddings.",
            "Astronomers observed a distant exoplanet orbiting a red dwarf star.",
        ),
    ]

    model = SentenceTransformer("all-MiniLM-L6-v2")
    dense_dim = model.get_sentence_embedding_dimension()
    engine = HypervectorEngine(dim=10000)

    rng = np.random.default_rng(42)
    w_gauss = rng.normal(0.0, 1.0, size=(engine.dim, dense_dim)).astype(np.float32)
    w_qr, _ = np.linalg.qr(w_gauss)
    w_qr = w_qr.astype(np.float32)

    fp32_scores = []
    gauss_scores = []
    qr_scores = []

    print(f"{'Category':<11} | {'FP32 Cos':>8} | {'Gauss Bin':>9} | {'QR Bin':>8} | Pair")
    print("-" * 82)
    for category, s1, s2 in pairs:
        e1 = model.encode(s1, convert_to_numpy=True).astype(np.float32)
        e2 = model.encode(s2, convert_to_numpy=True).astype(np.float32)

        fp32_cos = cosine_similarity(e1, e2)

        g1 = project_and_pack(engine, w_gauss, e1)
        g2 = project_and_pack(engine, w_gauss, e2)
        gauss_sim = 1.0 - 2.0 * engine.hamming_distance(g1, g2) / engine.dim

        q1 = project_and_pack(engine, w_qr, e1)
        q2 = project_and_pack(engine, w_qr, e2)
        qr_sim = 1.0 - 2.0 * engine.hamming_distance(q1, q2) / engine.dim

        fp32_scores.append(fp32_cos)
        gauss_scores.append(gauss_sim)
        qr_scores.append(qr_sim)

        print(
            f"{category:<11} | {fp32_cos:>8.4f} | {gauss_sim:>9.4f} | {qr_sim:>8.4f} | {s1[:28]}..."
        )

    fp32_arr = np.asarray(fp32_scores)
    gauss_arr = np.asarray(gauss_scores)
    qr_arr = np.asarray(qr_scores)

    print("\n--- PHASE 9 PROJECTION FIDELITY SUMMARY ---")
    print(f"Gaussian MAE vs FP32      : {np.mean(np.abs(gauss_arr - fp32_arr)):.4f}")
    print(f"QR-Ortho MAE vs FP32      : {np.mean(np.abs(qr_arr - fp32_arr)):.4f}")
    print(f"Gaussian Spearman Rank r  : {spearman_rank_corr(fp32_arr, gauss_arr):.4f}")
    print(f"QR-Ortho Spearman Rank r  : {spearman_rank_corr(fp32_arr, qr_arr):.4f}")
    print(f"Gaussian Pearson r        : {np.corrcoef(fp32_arr, gauss_arr)[0, 1]:.4f}")
    print(f"QR-Ortho Pearson r        : {np.corrcoef(fp32_arr, qr_arr)[0, 1]:.4f}")


if __name__ == "__main__":
    main()
