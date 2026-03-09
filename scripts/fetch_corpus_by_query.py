import time
from pathlib import Path
from typing import List, Dict, Set

import requests
import feedparser
from tqdm import tqdm

PMC_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PMC_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
ARXIV_PDF_URL = "https://arxiv.org/pdf/{arxiv_id}.pdf"


# ------------------------
# Helpers
# ------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def search_pmc(term: str, max_results: int, email: str | None = None) -> List[str]:
    """
    Search PMCOA via ESearch and return a list of PMCIDs (e.g. ['PMC6029831', ...]).
    """
    params = {
        "db": "pmc",
        "term": term,
        "retmode": "json",
        "retmax": max_results,
    }
    if email:
        params["email"] = email

    resp = requests.get(PMC_ESEARCH_URL, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    id_list = data.get("esearchresult", {}).get("idlist", [])
    pmc_ids = [f"PMC{pmcid}" for pmcid in id_list]
    return pmc_ids


def fetch_pmc_xml(pmc_id: str, out_dir: Path, email: str | None = None) -> bool:
    """
    Fetch a single PMCOA article as XML and save it.
    """
    ensure_dir(out_dir)

    numeric_id = pmc_id
    if pmc_id.upper().startswith("PMC"):
        numeric_id = pmc_id[3:]

    params = {
        "db": "pmc",
        "id": numeric_id,
        "rettype": "full",
    }
    if email:
        params["email"] = email

    try:
        resp = requests.get(PMC_EFETCH_URL, params=params, timeout=30)
    except Exception as e:
        print(f"[PMCOA] {pmc_id}: request failed: {e}")
        return False

    if resp.status_code != 200:
        print(f"[PMCOA] {pmc_id}: HTTP {resp.status_code}")
        return False

    text = resp.text.strip()
    if not text.startswith("<"):
        print(f"[PMCOA] {pmc_id}: response does not look like XML")
        return False

    out_path = out_dir / f"{pmc_id}.xml"
    out_path.write_text(text, encoding="utf-8")
    return True


def search_arxiv(term: str, max_results: int) -> List[str]:
    """
    Search arXiv with a simple 'all:<term>' query and return arxiv IDs like '1906.XXXX'.
    """
    params = {
        "search_query": f"all:{term}",
        "start": 0,
        "max_results": max_results,
    }

    resp = requests.get(ARXIV_API_URL, params=params, timeout=30)
    resp.raise_for_status()

    feed = feedparser.parse(resp.text)
    ids: List[str] = []
    for entry in feed.entries:
        full_id = entry.id  # e.g. 'http://arxiv.org/abs/1906.XXXXv1'
        if "/abs/" in full_id:
            arxiv_id = full_id.split("/abs/")[1]
        else:
            arxiv_id = full_id.rsplit("/", 1)[-1]
        # strip version suffix (v1, v2, ...)
        if "v" in arxiv_id:
            arxiv_id = arxiv_id.split("v")[0]
        ids.append(arxiv_id)

    return ids


def download_arxiv_pdf(arxiv_id: str, out_dir: Path) -> bool:
    """
    Download arXiv PDF for a given ID (without version).
    """
    ensure_dir(out_dir)

    url = ARXIV_PDF_URL.format(arxiv_id=arxiv_id)
    try:
        resp = requests.get(url, stream=True, timeout=60)
    except Exception as e:
        print(f"[arXiv] {arxiv_id}: request failed: {e}")
        return False

    if resp.status_code != 200:
        print(f"[arXiv] {arxiv_id}: HTTP {resp.status_code}")
        return False

    safe_id = arxiv_id.replace("/", "_")
    out_path = out_dir / f"{safe_id}.pdf"

    try:
        with out_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
    except Exception as e:
        print(f"[arXiv] {arxiv_id}: failed to write PDF: {e}")
        return False

    return True


# ------------------------
# Main logic
# ------------------------

def main():
    project_root = Path(".").resolve()
    raw_root = project_root / "data" / "raw"
    pmc_xml_dir = raw_root / "pmc_xml"
    arxiv_pdf_dir = raw_root / "arxiv_pdf"

    ensure_dir(pmc_xml_dir)
    ensure_dir(arxiv_pdf_dir)

    # -----------------
    # PMCOA queries: AI/ML methods, tools & applications in bioinformatics
    # -----------------
    pmc_queries: Dict[str, int] = {
        # Genomics / variant calling – methods
        '("machine learning"[Title/Abstract] OR "deep learning"[Title/Abstract] OR "neural network"[Title/Abstract]) '
        'AND (genomics[Title/Abstract] OR "whole genome sequencing"[Title/Abstract]) '
        'AND ("variant calling"[Title/Abstract] OR "variant caller"[Title/Abstract])':
            40,

        '("deep learning"[Title/Abstract] OR "convolutional neural network"[Title/Abstract]) '
        'AND (SNVs[Title/Abstract] OR "single nucleotide variant"[Title/Abstract] OR indels[Title/Abstract])':
            25,

        # Genomics / variant calling – tool names (DeepVariant, GATK)
        '(DeepVariant[Title/Abstract] OR "Deep Variant"[Title/Abstract]) '
        'AND ("variant calling"[Title/Abstract] OR "whole genome sequencing"[Title/Abstract])':
            30,

        '("Genome Analysis Toolkit"[Title/Abstract] OR GATK[Title/Abstract]) '
        'AND ("variant calling"[Title/Abstract] OR "best practices"[Title/Abstract])':
            30,

        # Single-cell / transcriptomics – methods + tools
        '("variational autoencoder"[Title/Abstract] OR VAE[Title/Abstract] OR scVI[Title/Abstract] OR scANVI[Title/Abstract]) '
        'AND ("single-cell RNA-seq"[Title/Abstract] OR "single cell RNA sequencing"[Title/Abstract])':
            35,

        '("deep learning"[Title/Abstract] OR "representation learning"[Title/Abstract]) '
        'AND ("single-cell"[Title/Abstract] OR "cell atlas"[Title/Abstract])':
            30,

        # Structural biology / protein structure prediction – methods + tools
        '("protein structure prediction"[Title/Abstract] OR AlphaFold[Title/Abstract] OR ESMFold[Title/Abstract]) '
        'AND ("deep learning"[Title/Abstract] OR "neural network"[Title/Abstract])':
            35,

        '("graph neural network"[Title/Abstract] OR GNN[Title/Abstract]) '
        'AND (protein[Title/Abstract] OR "protein structure"[Title/Abstract] OR "protein interface"[Title/Abstract])':
            25,

        # Sequence models / transformers / language models for bio – methods + tool families
        '("transformer"[Title/Abstract] OR "language model"[Title/Abstract]) '
        'AND (genomics[Title/Abstract] OR DNA[Title/Abstract] OR "amino acid"[Title/Abstract] OR "protein sequence"[Title/Abstract])':
            35,

        '(DNABERT[Title/Abstract] OR BioBERT[Title/Abstract] OR "ESM-1b"[Title/Abstract] OR ProtBert[Title/Abstract])':
            25,

        # Multi-omics / integrative models
        '("multi-omics"[Title/Abstract] OR "integrative omics"[Title/Abstract]) '
        'AND ("deep learning"[Title/Abstract] OR "representation learning"[Title/Abstract])':
            30,

        # General AI/ML in bioinformatics – catch-all
        '("deep learning"[Title/Abstract] OR "machine learning"[Title/Abstract]) '
        'AND (bioinformatics[Title/Abstract] OR "computational biology"[Title/Abstract])':
            40,
    }

    # -----------------
    # arXiv queries: AI/ML methods + named tools across genomics, single-cell, structure, multi-omics
    # -----------------
    arxiv_queries: Dict[str, int] = {
        # Genomics / variant calling – methods + tools
        "deep learning genomics variant calling": 25,
        "neural network variant caller whole genome sequencing": 25,
        "DeepVariant variant calling deep learning": 20,
        "GATK best practices variant calling": 20,

        # Sequence models / transformers
        "DNA sequence transformer genomics": 25,
        "DNABERT genomic sequence modeling": 20,
        "language models for biological sequences genomics": 25,

        # Single-cell / transcriptomics
        "variational autoencoder single cell RNA-seq": 25,
        "deep generative model single cell transcriptomics": 25,
        "representation learning single cell omics": 20,
        "scVI single-cell RNA-seq variational autoencoder": 20,

        # Structural biology / protein structure
        "protein structure prediction deep learning": 25,
        "graph neural network protein interface": 20,
        "ESMFold AlphaFold protein folding transformer": 20,

        # Multi-omics / integrative models / general AI+bio
        "deep learning multi-omics integration": 25,
        "self-supervised learning biological sequences": 25,
        "language models for proteins and genomics": 25,
    }

    # Optional: NCBI recommends including an email
    ncbi_email = "ramakrishna.pudota@sjsu.edu"

    # -----------------
    # PMCOA side
    # -----------------
    collected_pmc_ids: Set[str] = set()

    for query, max_results in pmc_queries.items():
        print(f"\n[PMCOA] Searching for: {query} (max {max_results})")
        try:
            ids = search_pmc(query, max_results=max_results, email=ncbi_email)
        except Exception as e:
            print(f"[PMCOA] search failed for '{query}': {e}")
            continue

        print(f"  found {len(ids)} IDs")
        for pmc_id in ids:
            if pmc_id in collected_pmc_ids:
                continue
            collected_pmc_ids.add(pmc_id)

    print(f"\n[PMCOA] Total unique PMC IDs collected: {len(collected_pmc_ids)}")

    for pmc_id in tqdm(sorted(collected_pmc_ids), desc="Downloading PMCOA XML"):
        ok = fetch_pmc_xml(pmc_id, pmc_xml_dir, email=ncbi_email)
        if not ok:
            print(f"  -> failed: {pmc_id}")
        time.sleep(0.34)  # be nice to NCBI

    # -----------------
    # arXiv side
    # -----------------
    collected_arxiv_ids: Set[str] = set()

    for query, max_results in arxiv_queries.items():
        print(f"\n[arXiv] Searching for: {query} (max {max_results})")
        try:
            ids = search_arxiv(query, max_results=max_results)
        except Exception as e:
            print(f"[arXiv] search failed for '{query}': {e}")
            continue

        print(f"  found {len(ids)} IDs")
        for arxiv_id in ids:
            if arxiv_id in collected_arxiv_ids:
                continue
            collected_arxiv_ids.add(arxiv_id)

    print(f"\n[arXiv] Total unique arXiv IDs collected: {len(collected_arxiv_ids)}")

    for arxiv_id in tqdm(sorted(collected_arxiv_ids), desc="Downloading arXiv PDFs"):
        ok = download_arxiv_pdf(arxiv_id, arxiv_pdf_dir)
        if not ok:
            print(f"  -> failed: {arxiv_id}")
        time.sleep(0.2)  # be polite to arXiv


if __name__ == "__main__":
    main()
