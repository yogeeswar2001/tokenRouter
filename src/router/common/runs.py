"""Record configuration, provenance and results for a pipeline invocation."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from typing import TYPE_CHECKING, Any

import yaml

from router.common.config import PROJECT_ROOT, Config, plain_config, project_path

if TYPE_CHECKING:
    import pandas as pd


def write_text(path: Path, text: str) -> None:
    """Publish a complete text file with a same-directory atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temporary_path = Path(file.name)
        try:
            file.write(text)
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_json(path: Path, value: Any) -> None:
    """Write stable JSON that rejects non-finite values."""
    write_text(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_results(path: Path, results: pd.DataFrame) -> None:
    """Publish a result table in CSV or Parquet format without its row index."""
    if path.suffix not in {".csv", ".parquet"}:
        raise ValueError(f"Result tables require a .csv or .parquet extension: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        if path.suffix == ".csv":
            results.to_csv(staged, index=False)
        else:
            results.to_parquet(staged, index=False, engine="pyarrow")
        staged.replace(path)


def start_run(name: str, config: Config) -> Path:
    """Create a unique run directory and snapshot the effective settings."""
    root = project_path(config["paths"]["runs"])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    run = Path(mkdtemp(prefix=f"{stamp}_{name}_", dir=root))
    write_text(run / "config.yaml", yaml.safe_dump(plain_config(config), sort_keys=True))
    revision = subprocess.run(
        ["git", "rev-parse", "--verify", "HEAD"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    write_text(run / "git_hash.txt", (revision or "no commit") + "\n")
    return run
