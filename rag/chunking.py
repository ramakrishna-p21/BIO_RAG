from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    section_id: str
    section_header: str
    position: int
    chunk_type: str  # "text" or "table"
    domain_tags: List[str]
    text: str


def _split_into_chunks(
    paragraphs: List[str],
    target_tokens: int = 800,
    overlap_ratio: float = 0.1,
) -> List[List[str]]:
    """
    Simple paragraph-based chunker:
    - concatenates paragraphs until ~target_tokens words
    - then starts a new chunk
    - keeps an overlap of ~overlap_ratio * target_tokens words between chunks
    """
    chunks: List[List[str]] = []
    current: List[str] = []
    current_tokens = 0

    overlap_tokens = int(target_tokens * overlap_ratio)

    for para in paragraphs:
        tokens = len(para.split())
        if current_tokens + tokens > target_tokens and current:
            # close current chunk
            chunks.append(current)

            # overlap: keep last overlap_tokens words from the closed chunk
            flat = " ".join(current).split()
            if overlap_tokens > 0 and len(flat) > overlap_tokens:
                overlap_text = " ".join(flat[-overlap_tokens:])
                current = [overlap_text]
                current_tokens = len(overlap_text.split())
            else:
                current = []
                current_tokens = 0

        current.append(para)
        current_tokens += tokens

    if current:
        chunks.append(current)

    return chunks


def make_chunks_for_doc(doc_json: Dict[str, Any]) -> List[ChunkRecord]:
    doc_id = doc_json["doc_id"]
    domain_tags = doc_json.get("domain_tags", [])
    chunks: List[ChunkRecord] = []
    chunk_idx = 0

    # text sections
    for sec in doc_json.get("sections", []):
        section_id = sec["section_id"]
        header = sec.get("header", "")
        paragraphs = sec.get("text_blocks", [])

        if not paragraphs:
            continue

        para_chunks = _split_into_chunks(paragraphs)

        for pos, para_chunk in enumerate(para_chunks):
            text = "\n".join(para_chunk).strip()
            if not text:
                continue

            chunk_id = f"{doc_id}_c{chunk_idx}"
            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    section_id=section_id,
                    section_header=header,
                    position=pos,
                    chunk_type="text",
                    domain_tags=domain_tags,
                    text=text,
                )
            )
            chunk_idx += 1

    # tables
    for tbl in doc_json.get("tables", []):
        section_id = tbl.get("section_id") or "unknown"
        header = "Table"
        text = (tbl.get("as_text") or "").strip()
        if not text:
            continue

        chunk_id = f"{doc_id}_c{chunk_idx}"
        chunks.append(
            ChunkRecord(
                chunk_id=chunk_id,
                doc_id=doc_id,
                section_id=section_id,
                section_header=header,
                position=0,
                chunk_type="table",
                domain_tags=domain_tags,
                text=text,
            )
        )
        chunk_idx += 1

    return chunks


def write_chunks_jsonl(chunks: List[ChunkRecord], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            f.write(json.dumps(asdict(ch), ensure_ascii=False) + "\n")
