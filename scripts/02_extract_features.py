"""Cache frozen prefill and semantic features for the prepared queries."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from huggingface_hub import snapshot_download

from router.common.config import Config, load_config, project_path, script_parser
from router.common.continuation import Stop, resume_run, run_with_signals
from router.common.runs import start_run, write_json, write_results

LOGGER = logging.getLogger(__name__)


def stage_models(config: Config, cache: Path) -> None:
    """Download only the files needed to load each pinned encoder offline."""
    for section in ("prefill", "semantic"):
        settings = config[section]
        LOGGER.info("Staging %s at %s", settings["model"], settings["revision"])
        snapshot_download(
            repo_id=settings["model"], revision=settings["revision"], cache_dir=cache,
            allow_patterns=["*.json", "model.safetensors", "merges.txt", "vocab.txt", "*.model"],
            token=False,
        )


def extract(
    config: Config, smoke: bool, cache: Path, run: Path,
    *, checkpoint: Path | None = None, stop: Stop | None = None,
) -> None:
    """Run both encoders, verify caches and write measurements."""
    import numpy as np
    import torch

    from router.data.schema import RouterDataset
    from router.data.splits import load_splits
    from router.features.cache import cache_root, definition, load_features, query_rows, save_features
    from router.features.prefill import PrefillEncoder
    from router.features.runtime import select_device
    from router.features.semantic import extract_semantic

    device = select_device(config["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        free, total = torch.cuda.mem_get_info(device)
        LOGGER.info(
            "%s has %.2f GiB free of %.2f GiB before loading the encoders",
            torch.cuda.get_device_name(device), free / 1024**3, total / 1024**3,
        )
    directory = project_path(config["paths"]["processed"])
    dataset = RouterDataset.load(directory)
    splits = load_splits(directory / "splits.json", dataset)
    rows = query_rows(splits, len(dataset.queries), config, smoke)
    queries = dataset.queries.iloc[rows].reset_index(drop=True)
    qids = queries["qid"].tolist()
    texts = queries["text"].tolist()
    root = cache_root(config, smoke)

    encoder = PrefillEncoder.load(config["prefill"], device, cache)
    timing_count = config["prefill"]["latency_queries"]
    LOGGER.info("Extracting Qwen features for %d prompts on %s", len(texts), device)
    prefill = encoder.extract(
        texts, np.random.default_rng(config["seed"]), timing_count,
        checkpoint=checkpoint / "prefill" if checkpoint is not None else None, stop=stop,
    )
    prefill_details = {
        "hidden_size": encoder.hidden_size, "layer_count": encoder.layer_count,
        "token_chunk_size": encoder.token_chunk_size,
    }
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    LOGGER.info("Extracting semantic features for %d prompts", len(texts))
    semantic, max_seq_length = extract_semantic(
        texts, config["semantic"], device, cache,
        checkpoint=checkpoint / "semantic" if checkpoint is not None else None, stop=stop,
    )
    shapes = {}
    for name, values, details in (
        ("prefill_last", prefill.last, prefill_details),
        ("prefill_multi", prefill.multi, prefill_details),
        ("semantic", semantic, {"max_seq_length": max_seq_length}),
    ):
        spec = definition(name, config)
        save_features(root / name, values, qids, spec, {**details, "compute_device": device.type})
        reloaded, _ = load_features(root / name, qids, spec)
        if not np.array_equal(reloaded, values):
            raise RuntimeError(f"Feature cache round-trip failed for {name}")
        shapes[name] = list(values.shape)

    flags = queries[["qid", "family"]].assign(
        n_tokens=prefill.token_count,
        truncated=prefill.truncated,
    )
    write_results(root / "prefill_tokens.parquet", flags)
    peak_bytes = None
    if device.type == "cuda":
        previous = checkpoint / "peak.json" if checkpoint is not None else None
        peak_bytes = torch.cuda.max_memory_allocated(device)
        if previous is not None and previous.exists():
            peak_bytes = max(peak_bytes, json.loads(previous.read_text())["bytes"])
    report = {
        "smoke": smoke, "device": str(device), "queries": len(queries), "shapes": shapes,
        "prefill": prefill_details,
        "truncation_rate_by_family": flags.groupby("family")["truncated"].mean().to_dict(),
        "median_prefill_latency_ms": prefill.median_latency_ms,
        "latency_queries": prefill.latency_queries, "peak_gpu_memory_bytes": peak_bytes,
    }
    name = "features_smoke.json" if smoke else "features.json"
    write_json(project_path(config["paths"]["reports"]) / name, report)
    LOGGER.info("Wrote features to %s. Peak GPU allocation: %s bytes", root, peak_bytes)
    if peak_bytes is not None and peak_bytes >= 12 * 1024**3:
        raise RuntimeError("Feature extraction exceeded the 12 GiB GPU allocation budget")
    write_json(run / "summary.json", report)


def main(stop: Stop | None = None) -> None:
    """Select staging or extraction through the normal CLI."""
    parser = script_parser(__doc__ or "", "configs/features.yaml")
    parser.add_argument("--smoke", action="store_true", help="Sample prompts from every split.")
    parser.add_argument("--stage-models", action="store_true", help="Populate the Hugging Face cache.")
    parser.add_argument("--work-dir", type=Path, help="Persist checkpoints across job allocations.")
    args = parser.parse_args()
    config = load_config(args.config, args.override)
    cache = project_path(config["paths"]["hf_cache"])
    if args.stage_models:
        stage_models(config, cache)
        return

    import torch

    from router.common.seed import set_seed
    from router.features.runtime import select_device

    set_seed(config["seed"])
    resolved = {**config, "smoke": args.smoke}
    checkpoint = None
    if args.work_dir is None:
        run = start_run("extract_features", resolved)
    else:
        dataset = project_path(config["paths"]["processed"])
        run = resume_run(args.work_dir, "extract_features", resolved, (dataset / "meta.json", dataset / "splits.json"))
        checkpoint = args.work_dir / "features"
    if (run / "summary.json").exists():
        return
    try:
        extract(config, args.smoke, cache, run, checkpoint=checkpoint, stop=stop)
    finally:
        if checkpoint is not None and torch.cuda.is_available() and select_device(config["device"]).type == "cuda":
            peak_path = checkpoint / "peak.json"
            previous = json.loads(peak_path.read_text())["bytes"] if peak_path.exists() else 0
            write_json(peak_path, {"bytes": max(previous, torch.cuda.max_memory_allocated())})


if __name__ == "__main__":
    raise SystemExit(run_with_signals(main))
