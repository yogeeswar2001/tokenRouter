"""Extract pooled hidden states from a frozen decoder-only backbone."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from router.common.config import Config
from router.common.continuation import Stop
from router.features.prompt import format_prompt
from router.features.runtime import FeatureProgress, run_batches


def truncate_tokens(ids: list[int], max_length: int, head_tokens: int) -> list[int]:
    """Keep the beginning and end of an oversized token sequence."""
    if not 0 <= head_tokens < max_length:
        raise ValueError("Expected 0 <= head_tokens < max_length")
    if len(ids) <= max_length:
        return ids
    return ids[:head_tokens] + ids[-(max_length - head_tokens):]


def pool(hidden: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the last real token and masked mean for either padding side."""
    indices = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last_index = indices.masked_fill(~mask.bool(), -1).amax(dim=1)
    last = hidden[torch.arange(len(mask), device=mask.device), last_index]
    mean = hidden.float().masked_fill(~mask.bool().unsqueeze(-1), 0).sum(dim=1)
    return last, mean / mask.sum(dim=1, keepdim=True)


@dataclass(frozen=True)
class PrefillResult:
    """Features, original token lengths, truncation flags and measured latency."""

    last: np.ndarray
    multi: np.ndarray
    token_count: np.ndarray
    truncated: np.ndarray
    median_latency_ms: float | None
    latency_queries: int


class PrefillEncoder:
    """Versioned Qwen prefill encoder reusable by the gateway."""

    def __init__(
        self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase,
        settings: Config, device: torch.device,
    ) -> None:
        self.model = model.requires_grad_(False).eval()
        self.tokenizer = tokenizer
        self.settings = settings
        self.device = device
        self.hidden_size = model.config.hidden_size
        self.layer_count = model.config.num_hidden_layers
        self.layers = tuple(settings["layers"])
        self.token_chunk_size = settings.get("token_chunk_size")
        if self.token_chunk_size is not None and self.token_chunk_size < 1:
            raise ValueError("token_chunk_size must be positive")
        if not self.layers or len(set(self.layers)) != len(self.layers) or any(
            layer < 1 or layer > self.layer_count for layer in self.layers
        ):
            raise ValueError(f"Pooling layers must be unique and in [1, {self.layer_count}]")

    @classmethod
    def load(cls, settings: Config, device: torch.device, cache_dir: Path) -> PrefillEncoder:
        """Load an exact Hub revision from the shared local cache."""
        options = {"revision": settings["revision"], "cache_dir": cache_dir}
        tokenizer = AutoTokenizer.from_pretrained(settings["model"], **options)
        model = AutoModel.from_pretrained(
            settings["model"], dtype=torch.float16 if device.type == "cuda" else torch.float32,
            use_safetensors=True, **options,
        ).to(device)
        return cls(model, tokenizer, settings, device)

    def tokenize(self, text: str) -> tuple[list[int], int]:
        """Return the retained IDs and the length before truncation."""
        ids = self.tokenizer.encode(format_prompt(text), truncation=False, verbose=False)
        if not ids:
            raise ValueError("Prompt tokenization yielded no tokens")
        return truncate_tokens(ids, self.settings["max_length"], self.settings["head_tokens"]), len(ids)

    @torch.inference_mode()
    def encode_ids(self, ids: Sequence[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run prefill and pool the configured hidden layers."""
        padded = self.tokenizer.pad({"input_ids": list(ids)}, padding=True, return_tensors="pt")
        input_ids = padded["input_ids"].to(self.device)
        mask = padded["attention_mask"].to(self.device)
        positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
        width = input_ids.shape[1]
        layers = tuple(dict.fromkeys((*self.layers, self.layer_count)))
        chunk = self.token_chunk_size or width
        if chunk >= width:
            states, _ = self._forward(
                layers,
                input_ids=input_ids, attention_mask=mask, position_ids=positions,
                use_cache=False,
            )
            pooled = {layer: pool(states[layer], mask) for layer in layers}
            return pooled[self.layer_count][0], torch.cat(
                [value for layer in self.layers for value in pooled[layer]], dim=-1
            )
        return self._encode_chunks(input_ids, mask, positions, layers, chunk)

    def _forward(
        self, layers: tuple[int, ...], **inputs: Any,
    ) -> tuple[dict[int, torch.Tensor], Any]:
        """Capture only the requested layers and always release hooks on failure."""
        states: dict[int, torch.Tensor] = {}

        def capture(layer: int) -> Callable[[torch.nn.Module, tuple[Any, ...], torch.Tensor], None]:
            def save(_module: torch.nn.Module, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
                states[layer] = output

            return save

        # Transformers 4.57's hidden-state recorder installs wrappers that
        # aren't restored when CUDA OOM unwinds the forward pass.
        with ExitStack() as hooks:
            for layer in layers:
                if layer != self.layer_count:
                    handle = self.model.layers[layer - 1].register_forward_hook(capture(layer))
                    hooks.callback(handle.remove)
            output = self.model(**inputs, output_hidden_states=False, return_dict=True)
        states[self.layer_count] = output.last_hidden_state
        return states, output.past_key_values

    def _encode_chunks(
        self, input_ids: torch.Tensor, mask: torch.Tensor, positions: torch.Tensor,
        layers: tuple[int, ...], chunk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Carry the KV cache across token blocks and pool over the whole prompt."""
        past = None
        sums: dict[int, torch.Tensor] = {}
        last: dict[int, torch.Tensor] = {}
        batch = torch.arange(len(mask), device=mask.device)
        for start in range(0, input_ids.shape[1], chunk):
            end = min(start + chunk, input_ids.shape[1])
            states, past = self._forward(
                layers,
                input_ids=input_ids[:, start:end], attention_mask=mask[:, :end],
                position_ids=positions[:, start:end], past_key_values=past,
                use_cache=True,
            )
            current = mask[:, start:end].bool()
            offsets = torch.arange(end - start, device=mask.device)
            indices = offsets.masked_fill(~current, -1).amax(dim=1)
            has_tokens = (indices >= 0).unsqueeze(1)
            for layer in layers:
                hidden = states[layer]
                total = hidden.float().masked_fill(~current.unsqueeze(-1), 0).sum(dim=1)
                newest = hidden[batch, indices.clamp_min(0)]
                if layer in sums:
                    sums[layer] += total
                    last[layer] = torch.where(has_tokens, newest, last[layer])
                else:
                    sums[layer] = total
                    last[layer] = newest
            del states, hidden
        counts = mask.sum(dim=1, keepdim=True)
        multi = torch.cat([value for layer in self.layers for value in (last[layer], sums[layer] / counts)], dim=-1)
        return last[self.layer_count], multi

    def extract(
        self, texts: Sequence[str], rng: np.random.Generator, timing_count: int,
        *, checkpoint: Path | None = None, stop: Stop | None = None,
    ) -> PrefillResult:
        """Sort batches by length and scatter pooled features into original order."""
        tokens, counts = zip(*(self.tokenize(text) for text in texts), strict=True)
        order = np.argsort([len(ids) for ids in tokens], kind="stable")
        progress = FeatureProgress(checkpoint / "vectors" if checkpoint is not None else None, stop)
        last = progress.array("last", (len(texts), self.hidden_size), np.float16)
        multi = progress.array("multi", (len(texts), self.hidden_size * len(self.layers) * 2), np.float16)

        def encode(rows: slice) -> None:
            selected = order[rows]
            final, combined = self.encode_ids([tokens[index] for index in selected])
            last[selected] = final.cpu().numpy()
            multi[selected] = combined.cpu().numpy()

        run_batches(
            len(order), self.settings["batch_size"], self.device, encode,
            start=progress.completed, commit=progress.commit,
        )
        indices = rng.choice(len(texts), size=min(timing_count, len(texts)), replace=False)
        timing = FeatureProgress(checkpoint / "timing" if checkpoint is not None else None, stop)
        timings = timing.array("latency", (len(indices),), np.float64) if len(indices) else np.empty(0)
        for position in range(timing.completed, len(indices)):
            start = perf_counter()
            self.encode_ids([tokens[indices[position]]])
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            timings[position] = (perf_counter() - start) * 1000
            timing.commit(position + 1)
        lengths = np.asarray(counts, dtype=np.int32)
        return PrefillResult(
            last, multi, lengths, lengths > self.settings["max_length"],
            float(np.median(timings)) if len(timings) else None, len(timings),
        )
