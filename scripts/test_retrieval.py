from pathlib import Path

from rag.retrieval import (
    ChunkStore,
    load_dense_index,
    load_bm25_searcher,
    load_cross_encoder,
    hybrid_search_with_rerank,
)


def main():
    chunks_path = Path("data/parsed/chunks.jsonl")
    dense_index_dir = Path("data/index")
    bm25_index_dir = Path("data/index/bm25")

    print("Loading chunk store...")
    store = ChunkStore(chunks_path)

    print("Loading dense index + encoder...")
    faiss_index, chunk_ids, encoder = load_dense_index(dense_index_dir)

    print("Loading BM25 searcher...")
    bm25 = load_bm25_searcher(bm25_index_dir)

    print("Loading cross-encoder...")
    ce = load_cross_encoder()

    # Example questions — you can tweak or add more
    questions = [
        "What is the core idea behind DeepVariant for variant calling?",
        "What problem does scVI solve in single-cell RNA-seq analysis?",
        "How does AlphaFold use deep learning for protein structure prediction?",
    ]

    for q in questions:
        print("\n" + "=" * 80)
        print(f"Question: {q}")
        print("-" * 80)

        results = hybrid_search_with_rerank(
            query=q,
            chunk_store=store,
            bm25_searcher=bm25,
            faiss_index=faiss_index,
            dense_chunk_ids=chunk_ids,
            encoder=encoder,
            cross_encoder=ce,
            top_k=5,
            bm25_candidates=50,
            dense_candidates=50,
        )

        for i, r in enumerate(results, start=1):
            print(f"\n[{i}] chunk_id={r.chunk_id}")
            print(f"    doc_id       : {r.doc_id}")
            print(f"    section      : {r.section_header}")
            print(f"    type         : {r.chunk_type}")
            print(f"    bm25_score   : {r.bm25_score}")
            print(f"    dense_score  : {r.dense_score}")
            print(f"    rerank_score : {r.rerank_score}")
            snippet = r.text[:400].replace("\n", " ")
            print(f"    text         : {snippet}...")
        print("=" * 80)


if __name__ == "__main__":
    main()
