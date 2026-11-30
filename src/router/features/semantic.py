"""Extract normalized Sentence Transformers embeddings in query order."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from router.common.config import Config
from router.features.prompt import format_prompt
from router.features.runtime import run_batches


def extract_semantic(
    texts: Sequence[str], settings: Config, device: torch.device, cache_dir: Path
) -> tuple[np.ndarray, int]:
    """Batch the frozen semantic encoder and return embeddings and token limit."""
    model = SentenceTransformer(
        settings["model"], revision=settings["revision"], cache_folder=str(cache_dir),
        device=str(device), model_kwargs={"use_safetensors": True},
    ).requires_grad_(False).eval()
    if device.type == "cuda":
        model.half()
    features = np.empty((len(texts), model.get_sentence_embedding_dimension()), dtype=np.float16)

    def encode(rows: slice) -> None:
        prompts = [format_prompt(prompt) for prompt in texts[rows]]
        features[rows] = model.encode(
            prompts, batch_size=len(prompts), normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )

    run_batches(len(texts), settings["batch_size"], device, encode)
    return features, model.max_seq_length
