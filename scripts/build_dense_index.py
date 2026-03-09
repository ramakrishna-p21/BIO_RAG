import json
from pathlib import Path

import faiss
import numpy as np

from tqdm import tqdm

from rag.embeddings import load_encoder, encode_texts


def main():
    chunks_path = Path("data/parsed/chunks.jsonl")
    index_dir = Path("data/index")
    index_dir.mkdir(parents=True, exist_ok=True)

    if not chunks_path.exists():
        raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

    print(f"Reading chunks from {chunks_path}")

    chunk_ids = []
    texts = []

    # Read all chunks into memory; this is fine for a few thousand documents.
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            cid = obj["chunk_id"]
            text = (obj.get("text") or "").strip()
            if not text:
                continue
            chunk_ids.append(cid)
            texts.append(text)

    print(f"Loaded {len(texts)} chunks for embedding")

    if not texts:
        print("No non-empty chunks found. Aborting.")
        return

    # Load encoder (SPECTER2 by default, uses GPU if available)
    encoder = load_encoder()

    # Compute embeddings
    embeddings = encode_texts(encoder, texts, batch_size=16)
    print(f"Embeddings shape: {embeddings.shape}")

    # Save raw embeddings and ids
    emb_path = index_dir / "embeddings.npy"
    ids_path = index_dir / "chunk_ids.json"
    meta_path = index_dir / "dense_index_meta.json"

    np.save(emb_path, embeddings)
    with ids_path.open("w", encoding="utf-8") as f:
        json.dump(chunk_ids, f)

    meta = {
        "model_name": "allenai/specter2_base",
        "num_chunks": len(chunk_ids),
        "embedding_dim": int(embeddings.shape[1]),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved embeddings to {emb_path}")
    print(f"Saved chunk ids to {ids_path}")
    print(f"Saved metadata to {meta_path}")

    # Build FAISS index (inner product on normalized vectors)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"FAISS index size: {index.ntotal} vectors")

    faiss_path = index_dir / "faiss.index"
    faiss.write_index(index, str(faiss_path))
    print(f"Saved FAISS index to {faiss_path}")


if __name__ == "__main__":
    main()
