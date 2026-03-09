from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder
from pyserini.search.lucene import LuceneSearcher

from rag.embeddings import load_encoder, encode_texts, get_device


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    section_header: str
    chunk_type: str
    text: str
    bm25_score: float | None
    dense_score: float | None
    rerank_score: float | None


class ChunkStore:
    """
    Simple in-memory store for chunk metadata and text.
    Backed by data/parsed/chunks.jsonl.
    """

    def __init__(self, chunks_path: Path):
        self._chunks: Dict[str, Dict[str, Any]] = {}
        self._load(chunks_path)

    def _load(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Chunks file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                cid = obj["chunk_id"]
                self._chunks[cid] = obj
        print(f"ChunkStore: loaded {len(self._chunks)} chunks from {path}")

    def get(self, chunk_id: str) -> Dict[str, Any] | None:
        return self._chunks.get(chunk_id)


def load_dense_index(index_dir: Path):
    """
    Load FAISS index, chunk ids, and query encoder (SPECTER2).
    """
    faiss_path = index_dir / "faiss.index"
    ids_path = index_dir / "chunk_ids.json"

    if not faiss_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {faiss_path}")
    if not ids_path.exists():
        raise FileNotFoundError(f"chunk_ids.json not found: {ids_path}")

    print(f"Loading FAISS index from {faiss_path}")
    index = faiss.read_index(str(faiss_path))

    with ids_path.open("r", encoding="utf-8") as f:
        chunk_ids = json.load(f)

    print(f"Loaded {len(chunk_ids)} chunk ids")

    encoder = load_encoder()  # SPECTER2 by default
    return index, chunk_ids, encoder


def load_bm25_searcher(index_dir: Path) -> LuceneSearcher:
    """
    Load a Pyserini LuceneSearcher for BM25.
    """
    if not index_dir.exists():
        raise FileNotFoundError(f"BM25 index directory not found: {index_dir}")
    searcher = LuceneSearcher(str(index_dir))
    return searcher


def load_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> CrossEncoder:
    """
    Load a cross-encoder reranker.

    This is a general MS MARCO-style reranker; later you can swap in a more
    scientific reranker if desired.
    """
    device = get_device()
    print(f"Loading cross-encoder '{model_name}' on device: {device}")
    ce = CrossEncoder(model_name, device=device)
    return ce


def dense_search(
    query: str,
    encoder,
    faiss_index,
    chunk_ids: List[str],
    top_k: int = 50,
) -> List[Tuple[str, float]]:
    """
    Dense retrieval: encode query with SPECTER2, search FAISS, return (chunk_id, score).
    """
    emb = encode_texts(encoder, [query], batch_size=1)
    scores, idx = faiss_index.search(emb, top_k)
    scores = scores[0]
    idx = idx[0]

    results: List[Tuple[str, float]] = []
    for i, score in zip(idx, scores):
        if i < 0 or i >= len(chunk_ids):
            continue
        cid = chunk_ids[i]
        results.append((cid, float(score)))
    return results


def bm25_search(
    query: str,
    searcher: LuceneSearcher,
    top_k: int = 50,
) -> List[Tuple[str, float]]:
    """
    BM25 retrieval via Pyserini, returning (chunk_id, score).
    """
    hits = searcher.search(query, k=top_k)
    results: List[Tuple[str, float]] = []
    for h in hits:
        results.append((h.docid, float(h.score)))
    return results


def hybrid_search_with_rerank(
    query: str,
    chunk_store: ChunkStore,
    bm25_searcher: LuceneSearcher,
    faiss_index,
    dense_chunk_ids: List[str],
    encoder,
    cross_encoder: CrossEncoder,
    top_k: int = 5,
    bm25_candidates: int = 50,
    dense_candidates: int = 50,
) -> List[RetrievedChunk]:
    """
    Hybrid retrieval:
      - get BM25 and dense candidates
      - merge by chunk_id
      - rerank with cross-encoder on (query, chunk_text)
    Returns top_k RetrievedChunk.
    """
    bm25_results = bm25_search(query, bm25_searcher, top_k=bm25_candidates)
    dense_results = dense_search(query, encoder, faiss_index, dense_chunk_ids, top_k=dense_candidates)

    # Merge candidates by chunk_id
    scores: Dict[str, Dict[str, float]] = {}

    for cid, s in bm25_results:
        scores.setdefault(cid, {})["bm25"] = s

    for cid, s in dense_results:
        scores.setdefault(cid, {})["dense"] = s

    # Build pairs for reranker
    pairs = []
    ids_for_rerank: List[str] = []

    for cid in scores.keys():
        record = chunk_store.get(cid)
        if record is None:
            continue
        text = (record.get("text") or "").strip()
        if not text:
            continue
        pairs.append((query, text))
        ids_for_rerank.append(cid)

    if not pairs:
        return []

    # Cross-encoder scores
    rerank_scores = cross_encoder.predict(pairs, batch_size=16)
    rerank_scores = rerank_scores.tolist()

    # Build RetrievedChunk objects
    retrieved: List[RetrievedChunk] = []

    for cid, rr in zip(ids_for_rerank, rerank_scores):
        record = chunk_store.get(cid)
        if record is None:
            continue

        bm25_score = scores.get(cid, {}).get("bm25")
        dense_score = scores.get(cid, {}).get("dense")

        retrieved.append(
            RetrievedChunk(
                chunk_id=cid,
                doc_id=record["doc_id"],
                section_header=record.get("section_header", ""),
                chunk_type=record.get("chunk_type", "text"),
                text=record.get("text", ""),
                bm25_score=bm25_score,
                dense_score=dense_score,
                rerank_score=float(rr),
            )
        )

    # Sort by rerank_score descending
    retrieved.sort(key=lambda x: x.rerank_score if x.rerank_score is not None else 0.0, reverse=True)

    return retrieved[:top_k]
