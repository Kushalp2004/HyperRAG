from hyperrag import BEIRDataLoader, HyperRAGEvaluator


def main():
    loader = BEIRDataLoader(dataset_name="scifact", data_dir="./datasets")
    loader.download_and_extract()

    corpus = loader.load_corpus()
    queries = loader.load_queries()
    qrels = loader.load_qrels(split="test")

    evaluator = HyperRAGEvaluator(dim=10000)
    ingest_sec = evaluator.ingest_corpus(corpus, limit=1000)
    results = evaluator.evaluate(queries, qrels, k=10, limit=100)

    arena_kb = results["arena_bytes"] / 1024.0
    int8_mb = results["unpacked_int8_bytes"] / (1024.0 * 1024.0)
    f32_mb = results["unpacked_f32_bytes"] / (1024.0 * 1024.0)

    print("\n--- HYPERRAG BEIR SCIFACT BENCHMARK (1,250-BYTE BIT-PACKED) ---")
    print(f"Backend               : {results['backend']}")
    print(f"Corpus Docs Indexed   : {results['num_docs']}")
    print(f"Ingestion Time        : {ingest_sec:.3f} s")
    print(f"Total Queries Tested  : {results['total_evaluated']}")
    print(f"Total Hits (Top-10)   : {results['hits']}")
    print(f"Recall@10             : {results['recall_at_k'] * 100:.2f}%")
    print(f"Total Eval Time       : {results['eval_time_sec']:.3f} s")
    print(f"  Avg Encode Latency  : {results['encode_time_sec'] / results['total_evaluated'] * 1000:.2f} ms/query")
    print(f"  Avg Search Latency  : {results['avg_search_ms']:.4f} ms/query")
    print(f"  Avg E2E Latency     : {results['avg_e2e_ms']:.2f} ms/query")
    print(f"VectorArena RAM       : {results['arena_bytes']:,} bytes ({arena_kb:.2f} KB)")
    print(f"  vs. Unpacked int8   : {int8_mb:.2f} MB (8.0x reduction)")
    print(f"  vs. Unpacked f32    : {f32_mb:.2f} MB (32.0x reduction)")


if __name__ == "__main__":
    main()
