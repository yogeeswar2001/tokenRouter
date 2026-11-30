"""Load immutable YAML configuration and common script arguments."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
Config = Mapping[str, Any]


def project_path(value: str | Path) -> Path:
    """Resolve project-relative paths independently of the working directory."""
    return PROJECT_ROOT / value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def plain_config(value: Any) -> Any:
    """Convert immutable config objects to serializable mappings and sequences."""
    if isinstance(value, Mapping):
        return {key: plain_config(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [plain_config(item) for item in value]
    return value


def load_config(path: Path, overrides: Sequence[str] = ()) -> Config:
    """Read a YAML mapping and replace existing keys using dotted overrides."""
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    for override in overrides:
        key_path, separator, value = override.partition("=")
        if not separator or not key_path:
            raise ValueError(f"Expected an override of the form key=value: {override}")
        *parents, key = key_path.split(".")
        current = config
        for parent in parents:
            current = current.get(parent)
            if not isinstance(current, dict):
                raise ValueError(f"Unknown config key: {key_path}")
        if key not in current:
            raise ValueError(f"Unknown config key: {key_path}")
        current[key] = yaml.safe_load(value)
    return _freeze(config)


def script_parser(description: str, config_path: str = "configs/data.yaml") -> argparse.ArgumentParser:
    """Build an argument parser with common settings for a pipeline entry point."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=project_path(config_path))
    parser.add_argument("--override", action="append", default=[])
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    return parser


def script_config(description: str) -> Config:
    """Parse data-pipeline arguments and configure console logging."""
    args = script_parser(description).parse_args()
    return load_config(args.config, args.override)
