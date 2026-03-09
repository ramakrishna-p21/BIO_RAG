from pathlib import Path
import json

from tqdm import tqdm

from rag.parsing import parse_pmcoa_xml, parse_pdf_basic, save_parsed_doc


def main():
    raw_root = Path("data/raw")
    out_root = Path("data/parsed/docs")
    out_root.mkdir(parents=True, exist_ok=True)

    pmc_dir = raw_root / "pmc_xml"
    pdf_dir = raw_root / "arxiv_pdf"

    error_log = Path("data/parsed/parse_errors.log")
    error_log.parent.mkdir(parents=True, exist_ok=True)

    failures = []

    # Parse PMCOA-style XML files
    pmc_files = sorted(pmc_dir.glob("*.xml"))
    print(f"Found {len(pmc_files)} PMCOA XML files")
    for xml_path in tqdm(pmc_files, desc="PMCOA XML"):
        doc_id = xml_path.stem
        try:
            doc = parse_pmcoa_xml(xml_path, doc_id=doc_id, domain_tags=[])
            if not doc.sections and not doc.tables:
                failures.append((str(xml_path), "empty document"))
                continue
            save_parsed_doc(doc, out_root)
        except Exception as e:
            failures.append((str(xml_path), repr(e)))

    # Parse arXiv PDFs (basic)
    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    print(f"Found {len(pdf_files)} PDF files")
    for pdf_path in tqdm(pdf_files, desc="PDF"):
        doc_id = pdf_path.stem
        try:
            doc = parse_pdf_basic(pdf_path, doc_id=doc_id, domain_tags=[])
            if not doc.sections:
                failures.append((str(pdf_path), "no sections extracted"))
                continue
            save_parsed_doc(doc, out_root)
        except Exception as e:
            failures.append((str(pdf_path), repr(e)))

    if failures:
        with error_log.open("w", encoding="utf-8") as f:
            for path, msg in failures:
                f.write(json.dumps({"path": path, "error": msg}) + "\n")
        print(f"\nParsing finished with {len(failures)} failure(s). See {error_log}")
    else:
        print("\nParsing finished with no errors.")


if __name__ == "__main__":
    main()
