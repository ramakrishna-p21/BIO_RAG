import json
import subprocess
import sys
from pathlib import Path

from tqdm import tqdm


def build_bm25_corpus(chunks_path: Path, corpus_dir: Path) -> None:
    """
    Build a JsonCollection-compatible corpus for Pyserini from chunks.jsonl.
    Each line is a JSON object with 'id' and 'contents'.
    """
    corpus_dir.mkdir(parents=True, exist_ok=True)
    out_path = corpus_dir / "corpus.jsonl"

    count = 0

    with chunks_path.open("r", encoding="utf-8") as fin, out_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line in tqdm(fin, desc="Preparing BM25 corpus"):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj["chunk_id"]
            text = (obj.get("text") or "").strip()
            if not text:
                continue

            doc = {
                "id": cid,
                "contents": text,
            }
            fout.write(json.dumps(doc, ensure_ascii=False) + "\n")
            count += 1

    print(f"BM25 corpus written to {out_path} with {count} documents")


def run_pyserini_index(corpus_dir: Path, index_dir: Path) -> None:
    """
    Call Pyserini's Lucene indexer via CLI, using the current Python executable
    (so it runs inside the active virtualenv).
    """
    index_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,                   # <-- use venv python here
        "-m",
        "pyserini.index.lucene",
        "--collection",
        "JsonCollection",
        "--generator",
        "DefaultLuceneDocumentGenerator",
        "--input",
        str(corpus_dir),
        "--index",
        str(index_dir),
        "--storePositions",
        "--storeDocvectors",
        "--storeRaw",
    ]

    print("Running Pyserini indexer:")
    print(" ".join(cmd))

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("Pyserini indexing failed.")
        print("STDOUT:\n", result.stdout)
        print("STDERR:\n", result.stderr)
        raise RuntimeError("Pyserini indexing error")

    print("Pyserini indexing completed.")


def main():
    chunks_path = Path("data/parsed/chunks.jsonl")
    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    corpus_dir = Path("data/index/bm25_corpus")
    index_dir = Path("data/index/bm25")

    build_bm25_corpus(chunks_path, corpus_dir)
    run_pyserini_index(corpus_dir, index_dir)


if __name__ == "__main__":
    main()
