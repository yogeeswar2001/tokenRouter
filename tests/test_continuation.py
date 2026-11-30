"""Check recovery from safe boundaries and the Slurm warning handshake."""

from __future__ import annotations

import os
import runpy
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from router.common.continuation import Interrupted, Stop, run_with_signals
from router.features.runtime import FeatureProgress, run_batches
from router.train import TrainingRows, fit_shared

ROOT = Path(__file__).resolve().parents[1]


class StopAfterProgress(Stop):
    """Simulate a time warning as soon as a checkpoint has advanced."""

    def check(self) -> None:
        if self.progress:
            self.receive(signal.SIGUSR1, None)
        super().check()


def test_feature_cursor_advances_after_flush(tmp_path: Path) -> None:
    first = FeatureProgress(tmp_path, StopAfterProgress())
    array = first.array("vectors", (4, 2), np.float16)
    with pytest.raises(Interrupted):
        run_batches(
            4, 2, torch.device("cpu"), lambda rows: array.__setitem__(rows, 1), commit=first.commit,
        )
    resumed = FeatureProgress(tmp_path, Stop())
    recovered = resumed.array("vectors", array.shape, np.float16)
    assert resumed.completed == 2
    run_batches(
        4, 2, torch.device("cpu"), lambda rows: recovered.__setitem__(rows, 2),
        start=resumed.completed, commit=resumed.commit,
    )
    np.testing.assert_array_equal(recovered, [[1, 1], [1, 1], [2, 2], [2, 2]])


def test_training_resumes_from_epoch_with_optimizer_and_rng(tmp_path: Path) -> None:
    rng = np.random.default_rng(83)
    x = rng.normal(size=(32, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=(32, 2), dtype=np.uint8)
    train = TrainingRows(x[:24], y[:24], np.ones((24, 2), dtype=bool))
    val = TrainingRows(x[24:], y[24:], np.ones((8, 2), dtype=bool))
    config = {
        "seed": 13, "model": {"dimension": 2, "width": 4, "dropout": 0.1},
        "optimizer": {
            "lr": 0.001, "weight_decay": 0.0001, "lambda_u": 0.001, "lambda_b": 0.001,
            "batch_size": 8, "epochs": 3, "patience": 3,
        },
    }
    device = torch.device("cpu")
    expected = fit_shared(train, val, config, device)
    checkpoint = tmp_path / "training.pt"
    with pytest.raises(Interrupted):
        fit_shared(train, val, config, device, checkpoint=checkpoint, stop=StopAfterProgress())
    assert checkpoint.exists()
    resumed = fit_shared(train, val, config, device, checkpoint=checkpoint, stop=Stop())
    assert resumed.curve == expected.curve
    np.testing.assert_array_equal(resumed.val_logits, expected.val_logits)


def test_tuning_skips_already_completed_trials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tune = runpy.run_path(str(ROOT / "scripts/03_train.py"))["tune"]
    namespace = tune.__globals__
    monkeypatch.setitem(namespace, "load_features", lambda *_: (None, {}))
    monkeypatch.setitem(namespace, "select_training_rows", lambda *_: None)
    seen = []

    def fit(*_, checkpoint: Path, stop: Stop):
        seen.append(checkpoint.name)
        if isinstance(stop, StopAfterProgress):
            stop.check()
        return SimpleNamespace(best_epoch=1, best_val_loss=0.5)

    monkeypatch.setitem(namespace, "fit_shared", fit)
    config = {
        "model": {}, "optimizer": {"epochs": 2},
        "tuning": {"dimensions": [2], "regularization": [0.001], "dropout": [0.1], "epochs": 1},
    }
    dataset = SimpleNamespace(
        queries=pd.DataFrame({"qid": ["a", "b"]}), models=pd.DataFrame({"model_id": ["dev"]}),
    )
    splits = SimpleNamespace(dev_models=[0], train_q=np.array([0]), val_q=np.array([1]))
    features = {
        "paths": {"features": str(tmp_path)}, "semantic": {"model": "test", "revision": "one"},
        "prefill": {"model": "test", "revision": "one", "max_length": 8, "head_tokens": 2, "layers": [1]},
    }
    args = (config, features, dataset, splits, np.array([0, 1]), torch.device("cpu"), tmp_path, None)
    with pytest.raises(Interrupted):
        tune(*args, resume=True, stop=StopAfterProgress())
    assert seen == ["trial-0.pt"]
    tune(*args, resume=True, stop=Stop())
    assert seen == ["trial-0.pt", "trial-1.pt", "trial-2.pt"]
    assert pd.read_parquet(tmp_path / "grid.parquet")["feature"].tolist() == [
        "semantic", "prefill_last", "prefill_multi",
    ]


@pytest.mark.parametrize(("signum", "progress", "code"), [
    (signal.SIGUSR1, True, 75), (signal.SIGUSR1, False, 1), (signal.SIGTERM, True, 1),
])
def test_only_time_warning_with_progress_requests_requeue(signum: int, progress: bool, code: int) -> None:
    def interrupt(stop: Stop) -> None:
        stop.progress = progress
        stop.receive(signum, None)
        stop.check()

    assert run_with_signals(interrupt) == code


@pytest.mark.parametrize(("signum", "expected_requeue"), [
    (signal.SIGUSR1, True), (signal.SIGTERM, False),
])
def test_batch_forwards_signals_and_requeues_only_the_worker(
    tmp_path: Path, signum: int, expected_requeue: bool,
) -> None:
    source = ROOT / "cluster/router_features_train.sbatch"
    batch = tmp_path / "worker.sbatch"
    batch.write_text(source.read_text().replace(". /etc/profile", "module() { :; }"))
    worker = tmp_path / ".venv/bin/python"
    worker.parent.mkdir(parents=True)
    worker.write_text(
        f"#!{sys.executable}\n"
        "import os, signal, sys\nfrom pathlib import Path\n"
        "signal.signal(signal.SIGUSR1, lambda *_: sys.exit(75))\n"
        "signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))\n"
        "Path('ready').write_text(' '.join(sys.argv[1:]) + '\\n' + os.environ['HF_HOME'])\n"
        "signal.pause()\n"
    )
    worker.chmod(0o700)
    scontrol = tmp_path / "scontrol"
    scontrol.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> requeue.log\n')
    scontrol.chmod(0o700)
    process = subprocess.Popen(
        ["bash", str(batch), "train-array", "16"], cwd=tmp_path,
        env={
            **os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "HF_HOME": str(tmp_path / "saved-hf-login"),
            "SLURM_JOB_ID": "314", "SLURM_ARRAY_JOB_ID": "300", "SLURM_ARRAY_TASK_ID": "17",
            "SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_CPUS_PER_TASK": "4",
        },
    )
    try:
        ready = tmp_path / "ready"
        for _ in range(200):
            if (ready.exists() and ready.stat().st_size) or process.poll() is not None:
                break
            time.sleep(0.01)
        launched = ready.read_text()
        assert "--feature prefill_last --fold-index 1" in launched
        assert "--work-dir artifacts/cook_jobs/300_17" in launched
        assert launched.splitlines()[-1] == str(tmp_path / "saved-hf-login")
        process.send_signal(signum)
        assert process.wait(timeout=5) == (0 if expected_requeue else 1)
        record = tmp_path / "requeue.log"
        if expected_requeue:
            assert record.read_text().splitlines() == ["requeue 314"]
        else:
            assert not record.exists()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
