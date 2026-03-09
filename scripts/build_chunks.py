import json
from pathlib import Path

from tqdm import tqdm

from rag.chunking import make_chunks_for_doc, write_chunks_jsonl


def main():
    docs_dir = Path("data/parsed/docs")
    out_path = Path("data/parsed/chunks.jsonl")

    doc_paths = sorted(docs_dir.glob("*.json"))
    print(f"Found {len(doc_paths)} parsed documents")

    all_chunks = []

    for doc_path in tqdm(doc_paths, desc="Chunking docs"):
        with doc_path.open("r", encoding="utf-8") as f:
            doc_json = json.load(f)
        chunks = make_chunks_for_doc(doc_json)
        all_chunks.extend(chunks)

    write_chunks_jsonl(all_chunks, out_path)
    print(f"Total chunks written: {len(all_chunks)}")
    print(f"Chunks file: {out_path}")


if __name__ == "__main__":
    main()
