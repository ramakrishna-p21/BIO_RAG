import json
import itertools
from pathlib import Path
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from rag.embeddings import load_encoder, encode_texts


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    num = float(np.dot(a, b))
    denom = float(np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
    return num / denom


def jaccard(a, b) -> float:
    a = set(a)
    b = set(b)
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    if union == 0:
        return 0.0
    return inter / union


def main():
    repro_path = Path("experiments/mini_repro.jsonl")
    out_dir = Path("experiments")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mini_repro_stats.jsonl"

    if not repro_path.exists():
        raise FileNotFoundError(f"Repro log file not found: {repro_path}")

    # Load all runs
    runs_by_qid = defaultdict(list)
    with repro_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            qid = rec["question_id"]
            runs_by_qid[qid].append(rec)

    if not runs_by_qid:
        print("No runs found in mini_repro.jsonl")
        return

    encoder = load_encoder()
    stats = []

    for qid, runs in runs_by_qid.items():
        question_text = runs[0]["question"] if runs else ""

        # Answer stability: embed all answers, compute mean pairwise cosine
        answers = [r["answer"] for r in runs]
        if len(answers) > 1:
            ans_embs = encode_texts(encoder, answers, batch_size=16)
            pair_sims = []
            for i, j in itertools.combinations(range(len(answers)), 2):
                sim = cosine(ans_embs[i], ans_embs[j])
                pair_sims.append(sim)
            answer_stability = float(np.mean(pair_sims))
        else:
            answer_stability = 1.0

        # Citation / evidence stability: Jaccard of doc_id sets
        doc_sets = []
        for r in runs:
            doc_ids = []
            # Prefer doc_ids from chunks (same as used in logging)
            for c in r.get("chunks", []):
                did = c.get("doc_id")
                if did:
                    doc_ids.append(did)
            if not doc_ids:
                # fallback to doc_ids from retrieved metadata
                for c in r.get("retrieved", []):
                    did = c.get("doc_id")
                    if did:
                        doc_ids.append(did)
            doc_sets.append(doc_ids)

        if len(doc_sets) > 1:
            jaccs = []
            for i, j in itertools.combinations(range(len(doc_sets)), 2):
                jacc = jaccard(doc_sets[i], doc_sets[j])
                jaccs.append(jacc)
            doc_stability = float(np.mean(jaccs))
        else:
            doc_stability = 1.0

        stat = {
            "question_id": qid,
            "question": question_text,
            "answer_stability": answer_stability,
            "docset_stability": doc_stability,
            "num_runs": len(runs),
        }
        stats.append(stat)

    # Write JSONL
    with out_path.open("w", encoding="utf-8") as fout:
        for s in stats:
            fout.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"Repro stability stats written to {out_path}")

    # Also print a small table
    print("\nQuestion\tAnsStab\tDocSetStab\tRuns")
    for s in stats:
        q_short = s["question"]
        if len(q_short) > 40:
            q_short = q_short[:37] + "..."
        print(
            f"{q_short}\t"
            f"{s['answer_stability']:.3f}\t"
            f"{s['docset_stability']:.3f}\t"
            f"{s['num_runs']}"
        )


if __name__ == "__main__":
    main()
