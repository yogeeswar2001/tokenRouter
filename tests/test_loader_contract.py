"""Verify archive alignment, masking, deduplication and persisted data."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from router.common.config import load_config, project_path
from router.data.dedupe import deduplicate
from router.data.loaders.llmrouterbench import LLMRouterBenchLoader, Observation, shared_query_witness
from router.data.schema import RouterDataset


def _write_benchmark(path: Path) -> None:
    records = [
        {"index": 1, "prompt": "Explain an electric field.", "prompt_tokens": 100, "completion_tokens": 50},
        {"index": 2, "prompt": "Sort this deck of cards.", "prompt_tokens": 0, "completion_tokens": 0},
    ]
    with tarfile.open(path, "w:gz") as archive:
        for model, scores in (
            ("m1", [1, 0]), ("m2", [0, 1]), ("m3", [1, None]),
        ):
            payload = json.dumps({
                "dataset_name": "alpha",
                "model_name": model,
                "split": "test",
                "records": [dict(row, score=score) for row, score in zip(records, scores, strict=True)],
            }).encode()
            member = tarfile.TarInfo(f"bench-release/alpha/test/{model}/run.json")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def test_loader_contract_and_round_trip(tmp_path: Path) -> None:
    archive = tmp_path / "bench-release.tar.gz"
    _write_benchmark(archive)
    config = load_config(project_path("configs/data.yaml"), [
        f"paths.archive={archive}",
        "llmrouterbench.archive_sha256=null",
        "llmrouterbench.lightweight_families=[alpha]",
        "llmrouterbench.lightweight_models_b={m1: 7, m2: 8, m3: 9}",
        "llmrouterbench.min_clean_families=1",
        "llmrouterbench.min_shared_models=2",
        "llmrouterbench.min_shared_queries=2",
        "llmrouterbench.min_models_per_query=2",
    ])
    config = {**config, "policy": load_config(project_path("configs/policy.yaml"))}
    dataset = LLMRouterBenchLoader().load(config)
    assert dataset.queries["qid"].is_unique
    assert dataset.queries["n_in_tokens"].iloc[0] == 100
    assert pd.isna(dataset.queries["n_in_tokens"].iloc[1])
    assert dataset.Y.dtype == np.uint8
    assert dataset.mask.dtype == np.bool_
    np.testing.assert_array_equal(dataset.mask, [[True, True, True], [True, True, False]])
    np.testing.assert_array_equal(dataset.Y[dataset.mask], [1, 0, 1, 0, 1])
    assert dataset.cost_kind == "proxy"
    assert dataset.cost is not None
    np.testing.assert_allclose(dataset.cost[0, 0], (100 * .03 + 50 * .09) / 1e6)
    np.testing.assert_allclose(dataset.cost[1, 0], .0001)
    assert np.isnan(dataset.cost[1, 2])

    directory = tmp_path / "processed"
    dataset.save(directory)
    reloaded = RouterDataset.load(directory)
    pd.testing.assert_frame_equal(dataset.queries, reloaded.queries)
    pd.testing.assert_frame_equal(dataset.models, reloaded.models)
    for array in ("Y", "mask", "cost", "tokens_in", "tokens_out"):
        np.testing.assert_array_equal(getattr(dataset, array), getattr(reloaded, array))
    assert reloaded.meta == dataset.meta
    assert reloaded.cost_kind == dataset.cost_kind
    dataset.save(directory)
    with (directory / "arrays.npz").open("ab") as file:
        file.write(b"incomplete")
    with pytest.raises(ValueError, match="manifest"):
        RouterDataset.load(directory)


def test_witness_requires_same_model_columns() -> None:
    example = Observation("prompt", 1, None, None)
    outcomes = {
        "one": {"a": example, "b": example},
        "two": {"a": example, "c": example},
        "three": {"b": example, "c": example},
    }
    assert shared_query_witness(outcomes, model_count=2, query_count=2) == ([], 0)
    assert shared_query_witness(outcomes, model_count=2, query_count=1) == (["a", "b"], 1)


def test_dedupe_groups_reordered_choices_and_near_duplicates() -> None:
    first = "Pick a color.\n\nA) Red\nB) Blue\nC) Green\n\nLet's think step by step."
    swapped = "Pick a color.\n\nA) Blue\nB) Red\nC) Green\n\nLet's think step by step."
    different = "Pick a color.\n\nA) Red\nB) Blue\nC) Violet"
    long_prompt = " ".join(f"identifier{index}" for index in range(180))
    variant = long_prompt.replace("identifier90 ", "variant90 ")
    result = deduplicate(
        [first, swapped, different, long_prompt, variant],
        ["Pick a color."] * 3 + [long_prompt, variant],
        coverage=[15, 20, 20, 19, 20],
        threshold=.95,
        num_perm=128,
        seed=3407,
    )
    assert result.keep == [1, 2, 4]
    assert result.exact_removed == 1
    assert result.near_removed == 1


def test_dedupe_preserves_context_when_question_stems_match() -> None:
    question = 'Encrypt the following plaintext: "O".'
    prompts = [
        f"Use a Caesar cipher and shift each letter by three places.\n\n{question}",
        f"Use an Atbash cipher and reverse the alphabet.\n\n{question}",
    ]
    result = deduplicate(prompts, [question, question], [20, 20], threshold=.95, num_perm=128, seed=3407)
    assert result.keep == [0, 1]
