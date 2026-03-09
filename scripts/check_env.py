import sys

def main():
    print("Python:", sys.version)
    print("-" * 40)

    # Torch + CUDA
    try:
        import torch
        print("[OK] torch imported")
        print("    torch version:", torch.__version__)
        print("    CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("    CUDA device:", torch.cuda.get_device_name(0))
    except Exception as e:
        print("[FAIL] torch import failed:", repr(e))

    print("-" * 40)

    # Sentence Transformers
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        print("[OK] sentence-transformers imported and model loaded")
        emb = model.encode(["test sentence"], convert_to_numpy=True)
        print("    embedding shape:", emb.shape)
    except Exception as e:
        print("[FAIL] sentence-transformers test failed:", repr(e))

    print("-" * 40)

    # FAISS
    try:
        import faiss
        print("[OK] faiss imported")
        d = 8
        index = faiss.IndexFlatL2(d)
        # tiny dummy index
        import numpy as np
        xb = np.random.rand(10, d).astype("float32")
        index.add(xb)
        D, I = index.search(xb[:1], 3)
        print("    faiss test search results:", D.shape, I.shape)
    except Exception as e:
        print("[FAIL] faiss test failed:", repr(e))

    print("-" * 40)

    # Pyserini
    try:
        import pyserini
        from pyserini.search.lucene import LuceneSearcher
        print("[OK] pyserini imported (LuceneSearcher available)")
    except Exception as e:
        print("[FAIL] pyserini import failed:", repr(e))


    print("-" * 40)

    # PDFPlumber
    try:
        import pdfplumber
        print("[OK] pdfplumber imported")
    except Exception as e:
        print("[FAIL] pdfplumber import failed:", repr(e))

    print("-" * 40)

    # lxml
    try:
        from lxml import etree
        print("[OK] lxml imported (etree)")
    except Exception as e:
        print("[FAIL] lxml import failed:", repr(e))

    print("-" * 40)
    print("Env check complete.")


if __name__ == "__main__":
    main()
