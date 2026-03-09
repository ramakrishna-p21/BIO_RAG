import argparse
from pathlib import Path
import json

from rag.pipeline import RAGPipeline, RAGConfig, LlamaConfig


def main():
    parser = argparse.ArgumentParser(description="Ask a question to the RAG system.")
    parser.add_argument(
        "--question",
        type=str,
        required=False,
        help="Question to ask. If omitted, you will be prompted.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for Llama (for reproducibility).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.2,
        help="Sampling temperature for Llama.",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of context chunks to use.",
    )
    parser.add_argument(
        "--show-metadata",
        action="store_true",
        help="Print retrieval metadata as JSON at the end.",
    )

    args = parser.parse_args()

    question = args.question
    if not question:
        question = input("Enter your question: ").strip()

    if not question:
        print("No question provided.")
        return

    chunks_path = Path("data/parsed/chunks.jsonl")
    dense_index_dir = Path("data/index")
    bm25_index_dir = Path("data/index/bm25")

    pipeline = RAGPipeline(
        chunks_path=chunks_path,
        dense_index_dir=dense_index_dir,
        bm25_index_dir=bm25_index_dir,
    )

    llama_cfg = LlamaConfig(
        model="llama3:8b",
        temperature=args.temperature,
        top_p=0.9,
        max_tokens=512,
        seed=args.seed,
    )

    rag_cfg = RAGConfig(
        top_k=args.top_k,
        bm25_candidates=50,
        dense_candidates=50,
        llama=llama_cfg,
        max_context_chars=8000,
    )

    result = pipeline.answer(question, cfg=rag_cfg)

    print("\n" + "=" * 80)
    print(f"Question: {result.question}")
    print("=" * 80)
    print("\nAnswer:\n")
    print(result.answer)
    print("\n" + "-" * 80)
    print("Retrieval (top chunks):")
    for i, r in enumerate(result.retrieved, start=1):
        print(
            f"[{i}] doc_id={r['doc_id']} | section={r['section_header']} | "
            f"type={r['chunk_type']} | rerank_score={r['rerank_score']}"
        )

    if args.show_metadata:
        print("\nFull metadata (JSON):")
        print(json.dumps(result.__dict__, indent=2))


if __name__ == "__main__":
    main()
