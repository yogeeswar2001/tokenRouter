"""Verify feature pooling, padding, truncation and cache alignment."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2Model

from router.features.cache import load_features, save_features
from router.features.prefill import PrefillEncoder, pool, truncate_tokens


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_padding_and_chunking_keep_pooled_features(padding_side: str) -> None:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0}, unk_token="[PAD]")),
        pad_token="[PAD]", padding_side=padding_side,
    )
    model = Qwen2Model(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
    ))
    encoder = PrefillEncoder(model, tokenizer, {"layers": [1, 2]}, torch.device("cpu"))
    prompts = [[2, 3, 4], [5, 6, 7, 8, 9, 10, 11]]
    single = encoder.encode_ids(prompts[:1])
    batched = encoder.encode_ids(prompts)
    raw = tokenizer.pad({"input_ids": prompts}, return_tensors="pt", padding=True)
    mask = raw["attention_mask"]
    with torch.inference_mode():
        states = model(**raw, position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                       use_cache=False, output_hidden_states=True).hidden_states
    expected = torch.cat([value for layer in (1, 2) for value in pool(states[layer], mask)], dim=-1)
    torch.testing.assert_close(batched[1], expected)
    chunked = PrefillEncoder(
        model, tokenizer, {"layers": [1, 2], "token_chunk_size": 2}, torch.device("cpu")
    ).encode_ids(prompts)
    for standalone, padded, streamed in zip(single, batched, chunked, strict=True):
        torch.testing.assert_close(standalone[0], padded[0], rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(streamed, padded, rtol=1e-3, atol=1e-3)
    assert single[0].shape == (1, 16)
    assert single[1].shape == (1, 64)


def test_prefill_releases_capture_hooks_after_oom() -> None:
    model = Qwen2Model(Qwen2Config(
        vocab_size=16, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1,
    ))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0}, unk_token="[PAD]")), pad_token="[PAD]",
    )
    encoder = PrefillEncoder(model, tokenizer, {"layers": [1, 2], "token_chunk_size": 2}, torch.device("cpu"))
    expected = encoder.encode_ids([[1, 2, 3]])
    original_forward = model.layers[0].forward

    def fail(*_args) -> None:
        raise torch.cuda.OutOfMemoryError("simulated GPU exhaustion")

    with model.layers[1].register_forward_pre_hook(fail), pytest.raises(torch.cuda.OutOfMemoryError):
        encoder.encode_ids([[1, 2, 3]])
    assert model.layers[0].forward == original_forward
    assert not model.layers[0]._forward_hooks
    for recovered, previous in zip(encoder.encode_ids([[1, 2, 3]]), expected, strict=True):
        torch.testing.assert_close(recovered, previous)


def test_truncation_keeps_head_and_tail() -> None:
    assert truncate_tokens(list(range(10)), max_length=6, head_tokens=2) == [0, 1, 6, 7, 8, 9]
    assert truncate_tokens([1, 2], max_length=6, head_tokens=2) == [1, 2]


def test_feature_cache_rejects_misalignment(tmp_path) -> None:
    qids = ["first", "second"]
    spec = {"revision": "one", "pooling": "last"}
    original = np.array([[0.25, 1.0], [3.0, 0.125]], dtype=np.float16)
    save_features(tmp_path, original, qids, spec)
    values, _ = load_features(tmp_path, qids, spec)
    np.testing.assert_array_equal(values, original)
    with pytest.raises(ValueError, match="ID order"):
        load_features(tmp_path, qids[::-1], spec)
    with pytest.raises(ValueError, match="configuration"):
        load_features(tmp_path, qids, {**spec, "revision": "two"})
