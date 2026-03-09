# BIO_RAG

A bioinformatics retrieval-augmented generation (RAG) project that:

- collects papers from PubMed Central Open Access + arXiv
- parses XML/PDF documents into structured JSON
- builds hybrid retrieval (BM25 + dense FAISS + cross-encoder reranking)
- answers questions with a local Llama model via Ollama

## Repository layout

- `rag/`: core package modules (parsing, chunking, embeddings, retrieval, generation, pipeline)
- `scripts/`: runnable workflows for data prep, indexing, eval, and QA
- `configs/`: question sets for reproducibility/quality evaluation
- `data/`: corpus + parsed docs + retrieval indexes (local artifacts)
- `experiments/`: evaluation/repro outputs (local artifacts)

## Requirements

- Python 3.12+ (project was checked with Python 3.12.5)
- Java (required by Pyserini/Lucene indexing)
- Ollama running locally for generation (`http://localhost:11434`)
- Python dependencies from `requirements.txt`

Install:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Pipeline commands

1. Fetch corpus (optional, if starting from scratch):

```powershell
python scripts/fetch_corpus_by_query.py
```

2. Parse XML/PDF into JSON docs:

```powershell
python scripts/parse_corpus.py
```

3. Build chunks:

```powershell
python scripts/build_chunks.py
```

4. Build dense index:

```powershell
python scripts/build_dense_index.py
```

5. Build BM25 index:

```powershell
python scripts/build_bm25_index.py
```

6. Ask a question:

```powershell
python scripts/answer_question.py --question "What is the core idea behind DeepVariant for variant calling?"
```

## Repro/eval scripts

- `python scripts/run_mini_repro.py`
- `python scripts/analyze_mini_repro.py`
- `python scripts/run_qual_accuracy.py`
- `python scripts/run_qual_eval.py`

## Health check status (this run)

The following checks were run in this environment:

- `python scripts/check_env.py`: failed imports for `torch`, `sentence_transformers`, `faiss`, `pyserini`, `pdfplumber`, `lxml` (dependencies not installed in active interpreter)
- `python -m compileall rag scripts`: passed (no syntax-level errors detected)

Important note:

- A `.venv` folder exists in this workspace, but its interpreter target was not executable in this sandbox, so runtime validation had to use system Python.
- Because the required dependencies are missing in system Python, end-to-end RAG execution (retrieval + generation) was not runnable here.

## Current local dataset snapshot

Observed file counts:

- `data/raw/pmc_xml`: 228 files
- `data/raw/arxiv_pdf`: 267 files
- `data/parsed/docs`: 483 files

