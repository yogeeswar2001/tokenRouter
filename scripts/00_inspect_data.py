"""Verify the downloaded LLMRouterBench release against the dataset gate."""

from __future__ import annotations

import json
import logging
from collections import Counter
from typing import Any

from router.common.config import project_path, script_config
from router.common.runs import start_run, write_json, write_text
from router.common.seed import set_seed
from router.data.loaders.llmrouterbench import inspect_release

LOGGER = logging.getLogger(__name__)


def _render(report: dict[str, Any]) -> str:
    families = report["clean_families"]
    cohort = report["shared_cohort"]
    choice = (
        "Use the LLMRouterBench lightweight pool."
        if report["decision"] == "llmrouterbench"
        else "Inspect EmbedLLM as the fallback."
    )
    layout = Counter("/".join(path.split("/")[:2]) for path in report["files"])
    source = f'https://huggingface.co/datasets/NPULH/LLMRouterBench/tree/{report["revision"]}'
    lines = [
        "# Dataset inspection",
        "",
        f"**Decision.** {choice}",
        "",
        f"- Recoverable prompt text across eligible lightweight families: {report['prompt_text_recoverable']}",
        f"- Clean binary families: {len(families)} (minimum {report['minimum_clean_families']})",
        f"- Common prompts with the same {len(cohort)} models: {report['shared_queries']:,} "
        f"(minimum {report['minimum_shared_queries']:,} with {report['minimum_shared_models']} models)",
        f"- Eligible prompts with at least 15 observed models before deduplication: "
        f"{report['queries_with_at_least_15_models']:,}",
        f"- Common-prompt cohort: {', '.join(cohort)}",
        "",
        "## Source and archive layout",
        "",
        f"- Source file: `{report['source_path']}` ([Hugging Face release]({source}))",
        f"- SHA-256: `{report['sha256']}`",
        f"- Result files store a JSON header and a `records` array. Demo files skipped: "
        f"{report['demo_files']}. Repeated lightweight runs: {report['repeated_runs']}.",
        "- Align records with the source family, split, item index and exact model-facing prompt. "
        "The overlap check counts distinct prompt text.",
        "- Pool membership and benchmark scoring methods come from the authors' "
        "[benchmark tables](https://github.com/ynulihao/LLMRouterBench#datasets) and their "
        "[lightweight configuration](https://github.com/ynulihao/LLMRouterBench/blob/main/config/baseline_config.yaml).",
        "- For dataset preparation, normalized matching preserves prompt context and sorts multiple-choice "
        "options. MinHash proposes near-duplicate candidates, which are checked against the configured "
        "Jaccard threshold before a representative is retained.",
        "",
        "| Archive prefix | Files |",
        "| --- | ---: |",
    ]
    lines.extend(f"| `{directory}` | {count} |" for directory, count in sorted(layout.items()))
    if report["non_result_files"]:
        lines += ["", "Files without benchmark records"]
        lines.extend(f"- `{path}`" for path in report["non_result_files"])
    lines += [
        "",
        "## Family decisions",
        "",
        f"Included families are {', '.join(families)}.",
        "",
    ]
    lines.extend(f"- **{family}**. {reason}." for family, reason in report["excluded_families"].items())
    if report["missing_published_families"]:
        lines.append(f"- Absent from release: {', '.join(report['missing_published_families'])}.")
    lines += [
        "",
        "## Labels and field coverage by pool",
        "",
        "Counts cover the non-demo result files in the archive. A token count in this table means both token fields "
        "are present. **Processed cost: proxy.** Raw cost field coverage is included for provenance.",
        "",
        "| Pool | Family | Records | Score values | Binary | Prompt text | Tokens | Cost | Positive cost |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for stat in report["pool_stats"]:
        labels = ", ".join(stat["labels"]).replace("|", "\\|")
        lines.append(
            f"| {stat['pool']} | {stat['family']} | {stat['records']:,} | {labels} | "
            f"{stat['binary']} | {stat['prompt_text']:,} | {stat['tokens']:,} | "
            f"{stat['cost']:,} | {stat['positive_cost']:,} |"
        )
    lines += ["", "## Model coverage", "", "| Model ID | Families |", "| --- | --- |"]
    lines.extend(
        f"| `{model}` | {', '.join(coverage)} |"
        for model, coverage in report["model_coverage"].items()
    )
    lines += ["", "## Sample records", ""]
    for family, sample in sorted(report["samples"].items()):
        lines += [
            f"### {family}",
            "",
            "````json",
            json.dumps(sample, ensure_ascii=False, indent=2),
            "````",
            "",
        ]
    lines += [
        "## Reproduce locally",
        "",
        "From the project root, use Python 3.11 and a copy of the pinned archive.",
        "",
        "```sh",
        "uv sync --locked --all-extras --no-install-project",
        "hf download NPULH/LLMRouterBench bench-release.tar.gz --repo-type dataset "
        f"--revision {report['revision']} --local-dir data/raw",
        "make smoke inspect-data prepare-data test",
        "```",
        "",
        "The preparation run writes the processed dataset and split indices to the configured output "
        "directory and a data summary to `artifacts/reports/data_summary.json`.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    """Save audit evidence, including the fallback decision if the gate fails."""
    config = script_config(__doc__ or "")
    set_seed(config["seed"])
    run = start_run("inspect_data", config)
    audit = inspect_release(config).summary
    write_json(run / "results.json", audit)
    summary_keys = (
        "decision", "sha256", "clean_families", "prompt_text_recoverable", "shared_cohort",
        "shared_queries", "queries_with_at_least_15_models",
    )
    write_json(run / "summary.json", {key: audit[key] for key in summary_keys})
    notes = project_path(config["paths"]["notes"])
    report = _render(audit)
    write_text(notes, report)
    LOGGER.info("%s", report)
    LOGGER.info("Saved dataset notes to %s", notes)
    return 0 if audit["decision"] == "llmrouterbench" else 2


if __name__ == "__main__":
    raise SystemExit(main())
