import json
import re
from pathlib import Path

import numpy as np
from tqdm import tqdm

from rag.embeddings import load_encoder, encode_texts
from rag.retrieval import ChunkStore


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1D vectors."""
    a = a.reshape(-1)
    b = b.reshape(-1)
    num = float(np.dot(a, b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    return num / denom


def split_sentences(text: str):
    """Very simple sentence splitter, good enough for our use here."""
    text = text.strip()
    if not text:
        return []
    # Split on ., ?, ! followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def main():
    qual_path = Path("experiments/qual_eval.jsonl")
    out_dir = Path("experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "qual_accuracy.jsonl"

    if not qual_path.exists():
        raise FileNotFoundError(f"Qual eval file not found: {qual_path}")

    # Load qualitative eval records
    records = []
    with qual_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    if not records:
        print("No records found in qual_eval.jsonl")
        return

    # Load encoder (SPECTER2) and chunk store
    encoder = load_encoder()
    chunk_store = ChunkStore(Path("data/parsed/chunks.jsonl"))

    results = []

    for rec in tqdm(records, desc="Computing accuracy-style metrics"):
        qid = rec["question_id"]
        qtext = rec["question"]
        ans = rec["answer"]
        ctx = rec["context"]
        retrieved_meta = rec.get("retrieved", [])

        # Encode question, answer, full context
        texts = [qtext, ans, ctx]
        emb = encode_texts(encoder, texts, batch_size=3)
        q_emb, a_emb, c_emb = emb[0], emb[1], emb[2]

        # 1) Context relevance & faithfulness (already had)
        context_relevance = cosine(q_emb, c_emb)
        faithfulness = cosine(a_emb, c_emb)

        # 2) Answer–question relevance
        answer_question_rel = cosine(a_emb, q_emb)

        # 3) Chunk-level relevance / utilization
        chunk_texts = []
        chunk_ids = []

        for r in retrieved_meta:
            cid = r.get("chunk_id")
            if not cid:
                continue
            record = chunk_store.get(cid)
            if record is None:
                continue
            text = (record.get("text") or "").strip()
            if not text:
                continue
            chunk_texts.append(text)
            chunk_ids.append(cid)

        if chunk_texts:
            # Embed all chunk texts
            chunk_embs = encode_texts(encoder, chunk_texts, batch_size=16)

            # Chunk relevance: question ↔ each chunk
            q_chunk_sims = np.array([cosine(q_emb, ce) for ce in chunk_embs], dtype="float32")
            chunk_rel_mean = float(q_chunk_sims.mean())
            chunk_rel_max = float(q_chunk_sims.max())

            # Context utilization: answer ↔ chunks, mean of top-k
            a_chunk_sims = np.array([cosine(a_emb, ce) for ce in chunk_embs], dtype="float32")
            k = min(3, len(a_chunk_sims))
            topk_indices = np.argsort(-a_chunk_sims)[:k]
            util_top3_mean = float(a_chunk_sims[topk_indices].mean())

            # Sentence-level coverage: each answer sentence supported by some chunk
            sentences = split_sentences(ans)
            if sentences:
                sent_embs = encode_texts(encoder, sentences, batch_size=16)
                sent_max_sims = []
                for se in sent_embs:
                    sims = [cosine(se, ce) for ce in chunk_embs]
                    sent_max_sims.append(max(sims))
                coverage = float(np.mean(sent_max_sims))
            else:
                coverage = 0.0
        else:
            # No chunk texts available (shouldn't happen often)
            chunk_rel_mean = 0.0
            chunk_rel_max = 0.0
            util_top3_mean = 0.0
            coverage = 0.0

        # 4) Length ratio (conciseness)
        answer_tokens = ans.split()
        context_tokens = ctx.split()
        length_ratio = float(len(answer_tokens) / (len(context_tokens) + 1e-8))

        out_rec = {
            "question_id": qid,
            "question": qtext,
            "context_relevance": context_relevance,
            "faithfulness": faithfulness,
            "answer_question_relevance": answer_question_rel,
            "chunk_relevance_mean": chunk_rel_mean,
            "chunk_relevance_max": chunk_rel_max,
            "coverage": coverage,
            "context_utilization_top3": util_top3_mean,
            "length_ratio": length_ratio,
        }
        results.append(out_rec)

    # Write JSONL
    with out_path.open("w", encoding="utf-8") as fout:
        for r in results:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Accuracy-style metrics written to {out_path}")

    # Also print a compact table to console
    print("\nQuestion\tChunkRelMean\tAns-Q Rel\tCoverage\tUtilTop3\tCtxRel\tFaith\tLenRatio")
    for r in results:
        q_short = r["question"]
        if len(q_short) > 40:
            q_short = q_short[:37] + "..."
        print(
            f"{q_short}\t"
            f"{r['chunk_relevance_mean']:.3f}\t"
            f"{r['answer_question_relevance']:.3f}\t"
            f"{r['coverage']:.3f}\t"
            f"{r['context_utilization_top3']:.3f}\t"
            f"{r['context_relevance']:.3f}\t"
            f"{r['faithfulness']:.3f}\t"
            f"{r['length_ratio']:.3f}"
        )


if __name__ == "__main__":
    main()
