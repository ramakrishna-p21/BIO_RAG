from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def get_device() -> str:
    """Return 'cuda' if available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_encoder(model_name: str = "allenai/specter2_base") -> SentenceTransformer:
    """
    Load a sentence-transformers model.

    Default is SPECTER2, which is trained on scientific literature and is a good fit
    for AI/ML + bioinformatics papers.
    """
    device = get_device()
    print(f"Loading encoder '{model_name}' on device: {device}")
    model = SentenceTransformer(model_name, device=device)
    return model


def encode_texts(
    model: SentenceTransformer,
    texts: List[str],
    batch_size: int = 16,
) -> np.ndarray:
    """
    Encode a list of texts into a 2D numpy array of embeddings.

    batch_size is kept modest because SPECTER2 is not tiny and we may be on a 4 GB GPU.
    """
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype="float32")

    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # convenient for inner-product search
    )
    return emb.astype("float32")
