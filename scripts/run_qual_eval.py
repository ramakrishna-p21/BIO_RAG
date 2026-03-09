import json
from pathlib import Path

from tqdm import tqdm

from rag.pipeline import RAGPipeline, RAGConfig, LlamaConfig


def main():
    questions_path = Path("configs/questions_qual.json")
    out_dir = Path("experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qual_eval.jsonl"

    if not questions_path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_path}")

    with questions_path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    if not questions:
        print("No questions found in questions_qual.json")
        return

    chunks_path = Path("data/parsed/chunks.jsonl")
    dense_index_dir = Path("data/index")
    bm25_index_dir = Path("data/index/bm25")

    # Initialize pipeline once
    pipeline = RAGPipeline(
        chunks_path=chunks_path,
        dense_index_dir=dense_index_dir,
        bm25_index_dir=bm25_index_dir,
    )

    # Fixed config for qualitative eval (consistent, low randomness)
    llama_cfg = LlamaConfig(
        model="llama3.2:3b",  # adjust if you use a different model name
        temperature=0.2,
        top_p=0.9,
        max_tokens=512,
        seed=1,
    )

    rag_cfg = RAGConfig(
        top_k=5,
        bm25_candidates=50,
        dense_candidates=50,
        llama=llama_cfg,
        max_context_chars=8000,
    )

    with out_path.open("w", encoding="utf-8") as fout:
        for q in tqdm(questions, desc="Running qualitative eval"):
            qid = q["id"]
            qtext = q["question"]

            result = pipeline.answer(qtext, cfg=rag_cfg)

            record = {
                "question_id": qid,
                "question": result.question,
                "answer": result.answer,
                "context": result.context,      # full context string
                "retrieved": result.retrieved,  # list of chunk metadata
                "config": result.config,
            }

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Qualitative eval results written to {out_path}")


if __name__ == "__main__":
    main()
