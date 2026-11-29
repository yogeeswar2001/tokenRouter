"""Read LLMRouterBench results and verify the lightweight pool before use."""

from __future__ import annotations

import hashlib
import json
import logging
import tarfile
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from router.common.config import Config, project_path
from router.data.dedupe import deduplicate
from router.data.loaders.base import Loader
from router.data.schema import RouterDataset

LOGGER = logging.getLogger(__name__)
QueryKey = tuple[str, str, str, str]
RunKey = tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class Observation:
    """One published pass/fail score and the recorded token usage."""

    origin: str
    score: int
    tokens_in: int | None
    tokens_out: int | None


@dataclass
class DatasetInspection:
    """Inspection evidence and aligned observations for the selected pool."""

    summary: dict[str, Any]
    outcomes: dict[QueryKey, dict[str, Observation]]


@dataclass
class FamilyStats:
    """Observed file and record counts for one family in one pool."""

    files: int = 0
    records: int = 0
    prompt_text: int = 0
    tokens: int = 0
    cost: int = 0
    positive_cost: int = 0
    labels: set[str] = field(default_factory=set)
    nonbinary: int = 0
    binary: int = 0

    def add(self, rows: list[dict[str, Any]]) -> None:
        """Aggregate the records in a result file."""
        self.files += 1
        self.records += len(rows)
        for row in rows:
            self.prompt_text += bool(_prompt(row))
            self.tokens += (
                _token(row.get("prompt_tokens")) is not None
                and _token(row.get("completion_tokens")) is not None
            )
            cost = row.get("cost")
            self.cost += cost is not None
            self.positive_cost += isinstance(cost, (int, float)) and cost > 0
            score = row.get("score")
            self.labels.add(json.dumps(score, sort_keys=True))
            if _is_binary(score):
                self.binary += 1
            elif score is not None:
                self.nonbinary += 1

    def summary(self) -> dict[str, Any]:
        """Convert audit statistics to a JSON-safe mapping."""
        return {
            "files": self.files,
            "records": self.records,
            "prompt_text": self.prompt_text,
            "tokens": self.tokens,
            "cost": self.cost,
            "positive_cost": self.positive_cost,
            "labels": sorted(self.labels),
            "binary": bool(self.binary and not self.nonbinary),
        }


def _is_binary(value: Any) -> bool:
    return isinstance(value, (bool, int, float)) and value in (0, 1)


def _prompt(row: Mapping[str, Any]) -> str:
    text = row.get("prompt")
    return text if isinstance(text, str) and text.strip() else ""


def _token(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _result_files(path: Path) -> Iterator[tuple[str, dict[str, Any] | None]]:
    """Read the release sequentially, or read an already extracted tree."""
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.is_file():
                name = file.relative_to(path).as_posix()
                payload = json.loads(file.read_bytes()) if file.suffix == ".json" else None
                yield name, payload
        return
    with tarfile.open(path, "r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            if not member.name.endswith(".json"):
                yield member.name, None
                continue
            file = archive.extractfile(member)
            if file is None:
                raise ValueError(f"Cannot read benchmark result {member.name}")
            with file:
                yield member.name, json.load(file)


def _file_hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def source_hash(path: Path) -> str:
    """Hash the archive or the relative file paths and bytes in an extracted tree."""
    if path.is_file():
        return _file_hash(path)
    if not path.is_dir():
        raise FileNotFoundError(f"Benchmark archive or extracted tree not found: {path}")
    digest = hashlib.sha256()
    for file in sorted(path.rglob("*")):
        if file.is_file():
            digest.update(file.relative_to(path).as_posix().encode() + b"\0")
            digest.update(bytes.fromhex(_file_hash(file)))
    return digest.hexdigest()


def _reduce_run(
    rows: list[dict[str, Any]], *, name: str
) -> dict[tuple[str, str], Observation]:
    outcomes: dict[tuple[str, str], Observation] = {}
    for position, row in enumerate(rows):
        text = _prompt(row)
        score = row.get("score")
        if not text or not _is_binary(score):
            continue
        origin = row.get("origin_query")
        tokens_in = _token(row.get("prompt_tokens"))
        tokens_out = _token(row.get("completion_tokens"))
        # The collector uses zero input tokens when it did not measure usage.
        # An observed binary benchmark score remains a benchmark outcome.
        if tokens_in == 0:
            tokens_in = None
        if tokens_in is None and tokens_out == 0:
            tokens_out = None
        outcome = Observation(origin if isinstance(origin, str) else text, int(score), tokens_in, tokens_out)
        key = str(row.get("index", position)), text
        if key in outcomes and outcomes[key] != outcome:
            raise ValueError(f"Conflicting records for an identical prompt in {name}")
        outcomes[key] = outcome
    return outcomes


def shared_query_witness(
    outcomes: Mapping[str, Mapping[str, Observation]], model_count: int, query_count: int
) -> tuple[list[str], int]:
    """Find a fixed cohort via exact intersections of model coverage bitsets."""
    if model_count < 1 or query_count < 1:
        raise ValueError("The dataset gate requires positive model and query counts")
    coverage: dict[str, int] = defaultdict(int)
    for index, models in enumerate(outcomes.values()):
        for model in models:
            coverage[model] |= 1 << index
    ranked = sorted(
        [model for model, bits in coverage.items() if bits.bit_count() >= query_count],
        key=lambda model: (-coverage[model].bit_count(), model),
    )

    def search(start: int, selected: list[str], common: int) -> tuple[list[str], int]:
        remaining = model_count - len(selected)
        if remaining == 0:
            return selected, common.bit_count()
        for index in range(start, len(ranked) - remaining + 1):
            model = ranked[index]
            intersection = common & coverage[model]
            if intersection.bit_count() >= query_count:
                found, size = search(index + 1, selected + [model], intersection)
                if found:
                    return found, size
        return [], 0

    return search(0, [], (1 << len(outcomes)) - 1)


def _truncated_sample(row: dict[str, Any]) -> dict[str, Any]:
    sample = {}
    for key, value in row.items():
        if isinstance(value, (str, dict, list)):
            text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            sample[key] = text[:100] + ("…" if len(text) > 100 else "")
        else:
            sample[key] = value
    return sample


def inspect_release(cfg: Config) -> DatasetInspection:
    """Audit both pools and verify a common-prompt cohort for the lightweight pool."""
    settings = cfg["llmrouterbench"]
    path = project_path(cfg["paths"]["archive"])
    digest = source_hash(path)
    expected = settings["archive_sha256"]
    if path.is_file() and expected and digest != expected:
        raise ValueError(f"Archive SHA-256 mismatch: expected {expected}, got {digest}")
    lightweight = set(settings["lightweight_models_b"])
    flagship = set(settings["flagship_models"])
    allowed_families = set(settings["lightweight_families"])
    stats: dict[tuple[str, str], FamilyStats] = defaultdict(FamilyStats)
    coverage: dict[str, set[str]] = defaultdict(set)
    samples: dict[str, dict[str, Any]] = {}
    files: list[str] = []
    non_results: list[str] = []
    runs: dict[RunKey, tuple[str, dict[tuple[str, str], Observation]]] = {}
    demo_files = 0
    repeated_runs = 0

    for name, payload in _result_files(path):
        files.append(name)
        if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
            non_results.append(name)
            continue
        if payload.get("demo"):
            demo_files += 1
            continue
        family = payload["dataset_name"]
        model = payload["model_name"]
        split = payload["split"]
        rows = payload["records"]
        pool = "other"
        if model in lightweight:
            pool = "lightweight"
        elif model in flagship:
            pool = "flagship"
        coverage[model].add(family)
        stats[pool, family].add(rows)
        if rows and family not in samples:
            samples[family] = {"model_id": model, "record": _truncated_sample(rows[0])}
        if pool == "lightweight" and family in allowed_families:
            key = family, split, model
            previous = runs.get(key)
            repeated_runs += previous is not None
            if previous is None or name > previous[0]:
                runs[key] = (name, _reduce_run(rows, name=name))

    exclusions: dict[str, str] = {}
    eligible_families = set()
    for family in sorted({family for _, family in stats}):
        if family in settings["exclusions"]:
            exclusions[family] = settings["exclusions"][family]
        elif family not in allowed_families:
            exclusions[family] = "Outside the published lightweight benchmark families"
        elif ("lightweight", family) not in stats:
            exclusions[family] = "No lightweight model results"
        elif not stats["lightweight", family].summary()["binary"]:
            exclusions[family] = "Lightweight scores are not binary correctness labels"
        else:
            eligible_families.add(family)

    outcomes: dict[QueryKey, dict[str, Observation]] = defaultdict(dict)
    for (family, split, model), (_, rows) in sorted(runs.items()):
        if family in eligible_families:
            for (index, text), row in rows.items():
                outcomes[family, split, index, text][model] = row
    distinct_prompts: dict[str, dict[str, Observation]] = {}
    for (*_, text), rows in outcomes.items():
        if len(rows) > len(distinct_prompts.get(text, {})):
            distinct_prompts[text] = rows
    cohort, common_queries = shared_query_witness(
        distinct_prompts, settings["min_shared_models"], settings["min_shared_queries"]
    )
    prompt_text_ok = bool(eligible_families) and all(
        stats["lightweight", family].prompt_text == stats["lightweight", family].records
        for family in eligible_families
    )
    use_primary = (
        prompt_text_ok and len(eligible_families) >= settings["min_clean_families"] and bool(cohort)
    )
    summary = {
        "source": "NPULH/LLMRouterBench",
        "revision": settings["revision"],
        "sha256": digest,
        "source_path": str(cfg["paths"]["archive"]),
        "decision": "llmrouterbench" if use_primary else "embedllm",
        "clean_families": sorted(eligible_families),
        "excluded_families": exclusions,
        "missing_published_families": sorted(allowed_families - {family for _, family in stats}),
        "prompt_text_recoverable": prompt_text_ok,
        "minimum_clean_families": settings["min_clean_families"],
        "minimum_shared_models": settings["min_shared_models"],
        "minimum_shared_queries": settings["min_shared_queries"],
        "shared_cohort": cohort,
        "shared_queries": common_queries,
        "queries_with_at_least_15_models": sum(len(rows) >= 15 for rows in distinct_prompts.values()),
        "files": sorted(files),
        "non_result_files": sorted(non_results),
        "demo_files": demo_files,
        "repeated_runs": repeated_runs,
        "model_coverage": {model: sorted(families) for model, families in sorted(coverage.items())},
        "pool_stats": [
            {"pool": pool, "family": family, **stat.summary()}
            for (pool, family), stat in sorted(stats.items())
        ],
        "samples": samples,
    }
    return DatasetInspection(summary=summary, outcomes=dict(outcomes))


def _proxy_tier(params_b: float, price_tiers: Config) -> str:
    options = sorted(
        (rules["max_params_b"], name)
        for name, rules in price_tiers.items()
        if "max_params_b" in rules
    )
    for maximum_size, name in options:
        if params_b <= maximum_size:
            return name
    raise ValueError(f"No proxy price tier covers {params_b} billion parameters")


class LLMRouterBenchLoader(Loader):
    """Build the lightweight matrix and its token-based proxy costs."""

    def load(self, cfg: Config) -> RouterDataset:
        """Verify the data gate, then filter, align and deduplicate the prompts."""
        audit = inspect_release(cfg)
        if audit.summary["decision"] != "llmrouterbench":
            raise ValueError("LLMRouterBench failed the dataset gate. Inspect the EmbedLLM fallback.")
        settings = cfg["llmrouterbench"]
        max_coverage = max(map(len, audit.outcomes.values()))
        min_models = min(settings["min_models_per_query"], max_coverage)
        selected = [key for key, rows in audit.outcomes.items() if len(rows) >= min_models]
        if not selected:
            raise ValueError(f"No query has the required {min_models} observed model outcomes")
        selected.sort()
        origins = [next(iter(audit.outcomes[key].values())).origin for key in selected]
        duplication = deduplicate(
            [key[-1] for key in selected],
            origins,
            [len(audit.outcomes[key]) for key in selected],
            threshold=cfg["dedupe"]["jaccard_threshold"],
            num_perm=cfg["dedupe"]["num_perm"],
            seed=cfg["seed"],
        )
        keys = [selected[index] for index in duplication.keep]
        model_ids = sorted({model for key in keys for model in audit.outcomes[key]})
        model_index = {name: position for position, name in enumerate(model_ids)}
        params = settings["lightweight_models_b"]
        price_tiers = cfg["policy"]["price_tiers"]
        model_tiers = {model: _proxy_tier(params[model], price_tiers) for model in model_ids}

        shape = len(keys), len(model_ids)
        labels = np.zeros(shape, dtype=np.uint8)
        mask = np.zeros(shape, dtype=bool)
        tokens_in = np.full(shape, np.nan, dtype=np.float32)
        tokens_out = np.full(shape, np.nan, dtype=np.float32)
        cost = np.full(shape, np.nan, dtype=np.float32)
        query_rows = []
        for query_index, key in enumerate(keys):
            recorded_input = []
            for model, row in audit.outcomes[key].items():
                column = model_index[model]
                labels[query_index, column] = row.score
                mask[query_index, column] = True
                if row.tokens_in is not None:
                    tokens_in[query_index, column] = row.tokens_in
                    recorded_input.append(row.tokens_in)
                if row.tokens_out is not None:
                    tokens_out[query_index, column] = row.tokens_out
                tier = price_tiers[model_tiers[model]]
                proxy = tier["flat_per_call"]
                if row.tokens_in is not None and row.tokens_out is not None:
                    proxy = (row.tokens_in * tier["price_in"] + row.tokens_out * tier["price_out"]) / 1e6
                cost[query_index, column] = proxy
            query_rows.append({
                "qid": hashlib.sha256(json.dumps(key).encode()).hexdigest(),
                "text": key[-1],
                "family": key[0],
                "n_in_tokens": int(np.median(recorded_input)) if recorded_input else None,
            })
        queries = pd.DataFrame(query_rows).astype({"n_in_tokens": "Int64"})
        models = pd.DataFrame([
            {"model_id": model, "params_b": float(params[model]), "is_open": True, "tier": model_tiers[model]}
            for model in model_ids
        ])
        excluded = audit.summary["excluded_families"]
        for family, reason in excluded.items():
            LOGGER.info("Excluded %s: %s", family, reason)
        before_dedupe = len(selected)
        LOGGER.info(
            "Loaded %d covered prompts before deduplication. Removed %d exact and %d near duplicates",
            before_dedupe, duplication.exact_removed, duplication.near_removed,
        )
        dataset = RouterDataset(
            queries=queries,
            models=models,
            Y=labels,
            mask=mask,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost=cost,
            cost_kind="proxy",
            meta={
                "schema_version": 1,
                "source": audit.summary["source"],
                "source_revision": audit.summary["revision"],
                "source_sha256": audit.summary["sha256"],
                "pool": "lightweight",
                "excluded_families": excluded,
                "min_models": min_models,
                "queries_before_coverage_filter": len(audit.outcomes),
                "queries_before_deduplication": before_dedupe,
                "dedupe_jaccard_threshold": cfg["dedupe"]["jaccard_threshold"],
                "exact_duplicates_removed": duplication.exact_removed,
                "near_duplicates_removed": duplication.near_removed,
                "query_text": "published model-facing prompt",
                "n_in_tokens": "median of observed input token counts, null if missing",
            },
        )
        dataset.validate()
        return dataset
