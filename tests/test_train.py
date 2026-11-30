"""Check masked optimization, learning on known data and bundle recovery."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from huggingface_hub import constants
from huggingface_hub.utils import build_hf_headers

from router.eval.metrics import log_loss
from router.models import hub
from router.models.bundle import load_bundle, save_bundle
from router.models.calibration import probabilities
from router.models.scorer import SharedScorer
from router.train import TrainingRows, fit_shared, masked_bce


@pytest.mark.parametrize(("repo_config", "args", "expected_repo"), [
    ({}, [], None),
    ({"hf_repo": None}, [], None),
    ({"hf_repo": "owner/configured"}, [], "owner/configured"),
    ({"hf_repo": "owner/configured"}, ["--publish-to", "owner/override"], "owner/override"),
    ({"hf_repo": "owner/configured"}, ["--smoke"], None),
    ({"hf_repo": "owner/configured"}, ["--tune"], None),
])
def test_train_uses_optional_yaml_backup_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    repo_config: dict[str, str | None], args: list[str], expected_repo: str | None,
) -> None:
    script = Path(__file__).resolve().parents[1] / "scripts/03_train.py"
    main = runpy.run_path(str(script))["main"]
    namespace = main.__globals__
    feature_config = tmp_path / "features.yaml"
    feature_config.write_text(yaml.safe_dump({"paths": {"processed": str(tmp_path)}}))
    train_config = tmp_path / "train.yaml"
    train_config.write_text(yaml.safe_dump({
        **repo_config, "paths": {"features_config": str(feature_config)},
        "device": "auto", "optimizer": {}, "smoke_epochs": 1,
    }))
    run = tmp_path / "run"
    publications = []

    def train(*args, **kwargs) -> None:
        assert args[-1] == run
        (run / "bundle").mkdir(parents=True)

    def publish(path: Path, repo: str) -> Path:
        assert (path / "bundle").is_dir()
        publications.append(repo)
        return path / "hub_backup.json"

    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(train_config), *args])
    monkeypatch.setitem(namespace, "RouterDataset", SimpleNamespace(load=lambda _: SimpleNamespace(queries=[0])))
    monkeypatch.setitem(namespace, "select_device", lambda _: torch.device("cuda"))
    monkeypatch.setitem(namespace, "load_splits", lambda *_: None)
    monkeypatch.setitem(namespace, "query_rows", lambda *_: np.array([0]))
    monkeypatch.setitem(namespace, "start_run", lambda *_: run)
    monkeypatch.setitem(namespace, "train_one", train)
    monkeypatch.setitem(namespace, "tune", lambda *_, **__: None)
    monkeypatch.setitem(namespace, "publish_bundle", publish)
    assert main() == 0
    assert publications == ([expected_repo] if expected_repo else [])


def test_masked_bce_excludes_values_and_gradients() -> None:
    logits = torch.tensor([[0.1, float("nan")], [0.9, -0.25]], requires_grad=True)
    targets = torch.tensor([[1.0, float("nan")], [1.0, 0.0]])
    mask = torch.tensor([[True, False], [True, True]])
    loss = masked_bce(logits, targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad[0, 1] == 0


def test_training_nears_synthetic_bayes_optimum() -> None:
    rng = np.random.default_rng(14)
    x = rng.normal(size=(4200, 8)).astype(np.float32)
    centered = x - x.mean(axis=1, keepdims=True)
    latent = centered[:, :3] / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
    true_probability = probabilities(latent @ rng.normal(size=(3, 6)) + rng.normal(size=6))
    y = rng.binomial(1, true_probability).astype(np.uint8)
    mask = rng.random(y.shape) > 0.1
    config = {
        "seed": 3407, "model": {"dimension": 3, "width": 48, "dropout": 0.0},
        "optimizer": {
            "lr": 0.006, "weight_decay": 0.0001, "lambda_u": 0.001, "lambda_b": 0.001,
            "batch_size": 256, "epochs": 45, "patience": 8,
        },
    }
    train = TrainingRows(x[:3000], y[:3000], mask[:3000])
    val = TrainingRows(x[3000:], y[3000:], mask[3000:])
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        fit = fit_shared(train, val, config, torch.device("cpu"))
    finally:
        torch.set_num_threads(previous)
    optimum = log_loss(val.y[val.mask], true_probability[3000:][val.mask])
    assert fit.best_val_loss <= 1.05 * optimum
    assert fit.best_val_loss == pytest.approx(min(row["val_log_loss"] for row in fit.curve))


def test_private_backup_retry_and_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = tmp_path / "run-one"
    original = SharedScorer(5, 2, 3).eval()
    bundle = save_bundle(
        run / "bundle", original, ["model-a", "model-b"],
        {"definition": {"model": "encoder", "revision": "revision-one"}},
        {"seed": 42}, 1.2,
    )
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
    login = tmp_path / "token"
    login.write_text("test-token", encoding="utf-8")
    monkeypatch.setattr(constants, "HF_TOKEN_PATH", str(login))
    revision = "a" * 40
    attempts = []

    class PrivateRepo:
        def __init__(self) -> None:
            assert build_hf_headers()["authorization"] == "Bearer test-token"

        def create_repo(self, **kwargs) -> None:
            assert kwargs["private"]

        def repo_info(self, **kwargs):
            return SimpleNamespace(private=True)

        def upload_folder(self, **kwargs):
            assert kwargs["path_in_repo"] == "runs/run-one"
            assert set(kwargs["allow_patterns"]) == {"weights.safetensors", "metadata.json", "manifest.json"}
            attempts.append(kwargs)
            if len(attempts) == 1:
                raise OSError("unavailable")
            return SimpleNamespace(oid=revision)

    def download(**kwargs) -> str:
        assert "token" not in kwargs
        assert kwargs["revision"] == revision
        assert kwargs["subfolder"] == "runs/run-one"
        return str(run / "bundle" / kwargs["filename"])

    monkeypatch.setattr(hub, "HfApi", PrivateRepo)
    monkeypatch.setattr(hub, "hf_hub_download", download)
    with pytest.raises(OSError):
        hub.publish_bundle(run, "owner/router")
    assert load_bundle(run / "bundle").encoder_version == bundle.encoder_version
    assert not (run / "hub_backup.json").exists()
    receipt = hub.publish_bundle(run, "owner/router")
    restored = hub.restore_bundle(receipt, tmp_path / "restored")
    example = torch.randn(6, 5)
    torch.testing.assert_close(bundle.scorer(example), restored.scorer(example), rtol=0, atol=0)
    assert restored.temperature == 1.2
    with (tmp_path / "restored" / "weights.safetensors").open("ab") as corrupted:
        corrupted.write(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_bundle(tmp_path / "restored")
