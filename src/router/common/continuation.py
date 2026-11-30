"""Cooperative time-limit handling and persistent run directories."""

from __future__ import annotations

import hashlib
import json
import logging
import signal
from collections.abc import Callable, Sequence
from pathlib import Path
from types import FrameType

from router.common.config import Config, plain_config
from router.common.runs import start_run, write_json

LOGGER = logging.getLogger(__name__)
REQUEUE_EXIT = 75


class Interrupted(Exception):
    """A worker reached a safe boundary after receiving a stop signal."""


class Stop:
    """Record a signal and whether this allocation advanced a checkpoint."""

    def __init__(self) -> None:
        self.signum: int | None = None
        self.progress = False

    def receive(self, signum: int, frame: FrameType | None) -> None:
        if self.signum in (None, signal.SIGUSR1):
            self.signum = signum

    def check(self) -> None:
        if self.signum is not None:
            raise Interrupted


def run_with_signals(main: Callable[[Stop], int | None]) -> int:
    """Request requeue only for a time warning with durable progress."""
    stop = Stop()
    handlers = {
        sig: signal.signal(sig, stop.receive)
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)
    }
    try:
        return main(stop) or 0
    except Interrupted:
        if stop.signum == signal.SIGUSR1 and stop.progress:
            LOGGER.info("Time warning received. Saved progress for requeue.")
            return REQUEUE_EXIT
        LOGGER.error("Worker interrupted without checkpoint progress or by cancellation.")
        return 1
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def resume_run(work_dir: Path, name: str, config: Config, inputs: Sequence[Path]) -> Path:
    """Reuse the same run on requeue and reject changes to its inputs."""
    digest = hashlib.sha256(json.dumps(plain_config(config), sort_keys=True).encode())
    for path in inputs:
        with path.open("rb") as file:
            digest.update(hashlib.file_digest(file, "sha256").digest())
    identity = digest.hexdigest()
    pointer = work_dir / "run.json"
    if pointer.exists():
        saved = json.loads(pointer.read_text(encoding="utf-8"))
        if saved["identity"] != identity or saved["stage"] != name:
            raise ValueError(f"Run inputs changed since the checkpoint at {pointer}")
        run = Path(saved["run"])
        if not run.is_dir():
            raise FileNotFoundError(f"Saved run directory is missing: {run}")
        LOGGER.info("Resuming %s", run)
        return run
    run = start_run(name, config)
    write_json(pointer, {"identity": identity, "stage": name, "run": str(run.resolve())})
    return run
