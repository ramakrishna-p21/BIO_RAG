from __future__ import annotations

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List, Dict, Any, Optional

from rag.retrieval import (
    ChunkStore,
    load_dense_index,
    load_bm25_searcher,
    load_cross_encoder,
    hybrid_search_with_rerank,
    RetrievedChunk,
)
from rag.generation import LlamaConfig, call_llama_ollama


@dataclass
class RAGConfig:
    # retrieval
    top_k: int = 5
    bm25_candidates: int = 50
    dense_candidates: int = 50

    # generation
    llama: LlamaConfig = field(default_factory=LlamaConfig)

    # context limits (rough, by characters)
    max_context_chars: int = 8000


@dataclass
class RAGAnswer:
    question: str
    answer: str
    config: Dict[str, Any]
    retrieved: List[Dict[str, Any]]
    context: str


def build_context_from_chunks(
    chunks: List[RetrievedChunk],
    max_chars: int,
) -> str:
    """
    Build a context string from retrieved chunks, with simple headers per chunk.
    We stop when we exceed max_chars.
    """
    parts: List[str] = []
    total_chars = 0

    for c in chunks:
        header = f"[DOC: {c.doc_id}; SECTION: {c.section_header}; TYPE: {c.chunk_type}]"
        body = c.text.strip()
        block = header + "\n" + body + "\n\n"

        if total_chars + len(block) > max_chars:
            break
        parts.append(block)
        total_chars += len(block)

    return "".join(parts).strip()


def default_system_prompt() -> str:
    return (
        "You are a scientific assistant focused on AI/ML methods in bioinformatics. "
        "You will be given a question and a set of context passages from the literature. "
        "Use ONLY the information in the context to answer the question. "
        "If the context does not contain the answer, say you do not know. "
        "Cite key tools, methods, or models by name when relevant."
    )


def make_user_prompt(question: str, context: str) -> str:
    return (
        f"Question:\n{question}\n\n"
        "Context:\n"
        f"{context}\n\n"
        "Answer in a concise, well-structured paragraph or two. "
        "Do not invent facts that are not supported by the context."
    )


class RAGPipeline:
    def __init__(
        self,
        chunks_path: Path,
        dense_index_dir: Path,
        bm25_index_dir: Path,
    ):
        # Load retrieval components
        print("Initializing RAG pipeline...")
        self.chunk_store = ChunkStore(chunks_path)
        self.faiss_index, self.chunk_ids, self.encoder = load_dense_index(dense_index_dir)
        self.bm25_searcher = load_bm25_searcher(bm25_index_dir)
        self.cross_encoder = load_cross_encoder()
        print("RAG pipeline ready.")

    def answer(
        self,
        question: str,
        cfg: Optional[RAGConfig] = None,
        system_prompt_override: Optional[str] = None,
    ) -> RAGAnswer:
        if cfg is None:
            cfg = RAGConfig()

        # 1) Retrieval
        retrieved_chunks = hybrid_search_with_rerank(
            query=question,
            chunk_store=self.chunk_store,
            bm25_searcher=self.bm25_searcher,
            faiss_index=self.faiss_index,
            dense_chunk_ids=self.chunk_ids,
            encoder=self.encoder,
            cross_encoder=self.cross_encoder,
            top_k=cfg.top_k,
            bm25_candidates=cfg.bm25_candidates,
            dense_candidates=cfg.dense_candidates,
        )

        # 2) Build context
        context = build_context_from_chunks(retrieved_chunks, max_chars=cfg.max_context_chars)

        # 3) Prepare prompts
        if system_prompt_override is not None:
            system_prompt = system_prompt_override
        else:
            system_prompt = default_system_prompt()

        user_prompt = make_user_prompt(question, context)

        # 4) Call Llama
        answer_text = call_llama_ollama(system_prompt, user_prompt, cfg.llama)

        # 5) Pack retrieved info
        retrieved_serialized: List[Dict[str, Any]] = []
        for c in retrieved_chunks:
            retrieved_serialized.append(
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "section_header": c.section_header,
                    "chunk_type": c.chunk_type,
                    "bm25_score": c.bm25_score,
                    "dense_score": c.dense_score,
                    "rerank_score": c.rerank_score,
                }
            )

        rag_answer = RAGAnswer(
            question=question,
            answer=answer_text,
            config=asdict(cfg),
            retrieved=retrieved_serialized,
            context=context,
        )
        return rag_answer
