"""Verify feature pooling, padding, truncation and cache alignment."""

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2Model

from router.features.cache import load_features, save_features
from router.features.prefill import PrefillEncoder, truncate_tokens


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_padding_keeps_pooled_features(padding_side: str) -> None:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[PAD]": 0}, unk_token="[PAD]")),
        pad_token="[PAD]", padding_side=padding_side,
    )
    model = Qwen2Model(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
    ))
    encoder = PrefillEncoder(model, tokenizer, {"layers": [1, 2]}, torch.device("cpu"))
    single = encoder.encode_ids([[2, 3, 4]])
    batched = encoder.encode_ids([[2, 3, 4], [5, 6, 7, 8, 9]])
    for standalone, padded in zip(single, batched, strict=True):
        torch.testing.assert_close(standalone[0], padded[0], rtol=1e-3, atol=1e-3)
    assert single[0].shape == (1, 16)
    assert single[1].shape == (1, 64)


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
