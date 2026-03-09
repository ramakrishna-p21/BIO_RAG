from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

from lxml import etree
import pdfplumber


@dataclass
class TableRecord:
    table_id: str
    section_id: Optional[str]
    caption: str
    as_text: str
    cells: List[List[str]]


@dataclass
class SectionRecord:
    section_id: str
    header: str
    text_blocks: List[str]


@dataclass
class ParsedDocument:
    doc_id: str
    title: str
    year: Optional[int]
    source: str
    domain_tags: List[str]
    sections: List[SectionRecord]
    tables: List[TableRecord]


def parse_pmcoa_xml(path: Path, doc_id: str, domain_tags: List[str]) -> ParsedDocument:
    """Parse a PMCOA-style XML file into a ParsedDocument."""
    tree = etree.parse(str(path))
    root = tree.getroot()

    title_el = root.find(".//article-title")
    if title_el is not None and title_el.text:
        title = title_el.text.strip()
    else:
        title = doc_id

    year_el = root.find(".//pub-date/year")
    if year_el is not None and (year_el.text or "").isdigit():
        year = int(year_el.text)
    else:
        year = None

    sections: List[SectionRecord] = []
    tables: List[TableRecord] = []

    sec_idx = 0
    tbl_idx = 0

    for sec in root.findall(".//sec"):
        header_el = sec.find("./title")
        if header_el is not None and header_el.text:
            header = header_el.text.strip()
        else:
            header = f"Section {sec_idx + 1}"

        text_blocks: List[str] = []
        for p in sec.findall(".//p"):
            text = " ".join(p.itertext()).strip()
            if text:
                text_blocks.append(text)

        if not text_blocks:
            continue

        section_id = f"s{sec_idx}"
        sections.append(
            SectionRecord(
                section_id=section_id,
                header=header,
                text_blocks=text_blocks,
            )
        )
        sec_idx += 1

        for tbl in sec.findall(".//table-wrap"):
            caption_el = tbl.find(".//caption")
            if caption_el is not None:
                caption = " ".join(caption_el.itertext()).strip()
            else:
                caption = ""

            rows: List[List[str]] = []
            for tr in tbl.findall(".//tr"):
                row_cells: List[str] = []
                for cell in tr.findall("./td") + tr.findall("./th"):
                    cell_text = " ".join(cell.itertext()).strip()
                    if cell_text:
                        row_cells.append(cell_text)
                if row_cells:
                    rows.append(row_cells)

            flat_rows = [" | ".join(r) for r in rows] if rows else []
            if flat_rows:
                as_text = (caption + ". " if caption else "") + " ; ".join(flat_rows)
            else:
                as_text = caption

            table_id = f"t{tbl_idx}"
            tables.append(
                TableRecord(
                    table_id=table_id,
                    section_id=section_id,
                    caption=caption,
                    as_text=as_text,
                    cells=rows,
                )
            )
            tbl_idx += 1

    return ParsedDocument(
        doc_id=doc_id,
        title=title,
        year=year,
        source="pmcoa",
        domain_tags=domain_tags,
        sections=sections,
        tables=tables,
    )


def parse_pdf_basic(path: Path, doc_id: str, domain_tags: List[str]) -> ParsedDocument:
    """Very simple PDF parsing: treat each page as a 'section'."""
    sections: List[SectionRecord] = []

    with pdfplumber.open(str(path)) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                continue

            blocks = [p.strip() for p in text.split("\n\n") if p.strip()]
            sections.append(
                SectionRecord(
                    section_id=f"s{i}",
                    header=f"Page {i + 1}",
                    text_blocks=blocks,
                )
            )

    return ParsedDocument(
        doc_id=doc_id,
        title=doc_id,
        year=None,
        source="pdf",
        domain_tags=domain_tags,
        sections=sections,
        tables=[],
    )


def save_parsed_doc(doc: ParsedDocument, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{doc.doc_id}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(doc), f, ensure_ascii=False, indent=2)
