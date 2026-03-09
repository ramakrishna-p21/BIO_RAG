import json
from pathlib import Path

from tqdm import tqdm

from rag.pipeline import RAGPipeline, RAGConfig, LlamaConfig, default_system_prompt
from rag.retrieval import ChunkStore


def system_prompt_template(template_id: str) -> str:
    """Two simple prompt variants A and B."""
    if template_id == "A":
        # Baseline: same as default
        return default_system_prompt()
    elif template_id == "B":
        # Slightly more didactic / tutor-like
        return (
            "You are an expert bioinformatics tutor specializing in AI/ML methods. "
            "You will be given a question and a set of context passages from scientific articles. "
            "Use ONLY the information in the context to answer the question. "
            "If the context does not contain the answer, explicitly say "
            "'I do not know based on the provided context.' "
            "Explain things clearly but concisely, and do not invent facts."
        )
    else:
        raise ValueError(f"Unknown template_id: {template_id}")


def main():
    questions_path = Path("configs/repro_questions.json")
    out_dir = Path("experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mini_repro.jsonl"

    if not questions_path.exists():
        raise FileNotFoundError(f"Repro questions file not found: {questions_path}")

    with questions_path.open("r", encoding="utf-8") as f:
        questions = json.load(f)

    if not questions:
        print("No questions found in repro_questions.json")
        return

    chunks_path = Path("data/parsed/chunks.jsonl")
    dense_index_dir = Path("data/index")
    bm25_index_dir = Path("data/index/bm25")

    # Initialize pipeline and a chunk store (for chunk texts)
    pipeline = RAGPipeline(
        chunks_path=chunks_path,
        dense_index_dir=dense_index_dir,
        bm25_index_dir=bm25_index_dir,
    )
    chunk_store = ChunkStore(chunks_path)

    # Fixed index/LLM settings, varying only template / temp / seed
    base_llama_cfg = LlamaConfig(
        model="llama3.2:3b",  # or "llama3.2:1b" if you prefer
        temperature=0.2,      # will override per run
        top_p=0.9,
        max_tokens=512,
        seed=1,               # will override per run
    )

    base_rag_cfg = RAGConfig(
        top_k=5,
        bm25_candidates=50,
        dense_candidates=50,
        llama=base_llama_cfg,
        max_context_chars=8000,
    )

    prompt_templates = ["A", "B"]
    temperatures = [0.0, 0.5]
    seeds = [1, 2, 3]

    with out_path.open("w", encoding="utf-8") as fout:
        for q in questions:
            qid = q["id"]
            qtext = q["question"]

            print(f"\n=== Question {qid}: {qtext}")
            for tmpl in prompt_templates:
                sys_prompt = system_prompt_template(tmpl)

                for temp in temperatures:
                    for seed in seeds:
                        # Clone config for this run
                        llama_cfg = LlamaConfig(
                            model=base_rag_cfg.llama.model,
                            temperature=temp,
                            top_p=base_rag_cfg.llama.top_p,
                            max_tokens=base_rag_cfg.llama.max_tokens,
                            seed=seed,
                        )
                        rag_cfg = RAGConfig(
                            top_k=base_rag_cfg.top_k,
                            bm25_candidates=base_rag_cfg.bm25_candidates,
                            dense_candidates=base_rag_cfg.dense_candidates,
                            llama=llama_cfg,
                            max_context_chars=base_rag_cfg.max_context_chars,
                        )

                        # Run RAG
                        print(f"  [tmpl={tmpl} temp={temp} seed={seed}]")
                        result = pipeline.answer(
                            qtext,
                            cfg=rag_cfg,
                            system_prompt_override=sys_prompt,
                        )

                        # Collect chunk texts for reproducibility logging
                        chunk_records = []
                        for r in result.retrieved:
                            cid = r.get("chunk_id")
                            doc_id = r.get("doc_id")
                            record = chunk_store.get(cid) if cid else None
                            if record is None:
                                continue
                            text = (record.get("text") or "").strip()
                            # Truncate to keep JSON size reasonable
                            if len(text) > 500:
                                text_snip = text[:500] + " ..."
                            else:
                                text_snip = text
                            chunk_records.append(
                                {
                                    "chunk_id": cid,
                                    "doc_id": doc_id,
                                    "text": text_snip,
                                }
                            )

                        run_record = {
                            "question_id": qid,
                            "question": qtext,
                            "prompt_template": tmpl,
                            "system_prompt": sys_prompt,
                            "temperature": temp,
                            "seed": seed,
                            "answer": result.answer,
                            "context": result.context,
                            "retrieved": result.retrieved,
                            "chunks": chunk_records,
                            "config": result.config,
                        }

                        fout.write(json.dumps(run_record, ensure_ascii=False) + "\n")

    print(f"\nMini reproducibility logs written to {out_path}")


if __name__ == "__main__":
    main()
