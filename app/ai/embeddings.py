from enum import StrEnum
from functools import cache

import torch
from sentence_transformers import SentenceTransformer

from app.config import settings


@cache
def get_embeddings() -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = SentenceTransformer(
        settings.embedding_model,
        device=device,
        token=settings.hf_token or None,
        local_files_only=settings.hf_hub_offline,
        model_kwargs={
            "torch_dtype": (torch.float16 if device == "cuda" else torch.float32),
        },
    )
    model.max_seq_length = 512

    if model.get_embedding_dimension() != settings.embedding_dimensions:
        raise ValueError("Размерность модели не совпадает с embedding_dimensions")

    return model


def embed(
    texts: list[str],
) -> list[list[float]]:
    if not texts:
        return []

    model = get_embeddings()

    vectors = model.encode(
        texts,
        batch_size=8,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    return vectors.tolist()
