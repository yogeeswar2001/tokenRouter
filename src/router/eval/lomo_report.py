"""Summarize LOMO predictions and produce paired uncertainty estimates."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from router.common.continuation import Stop
from router.common.runs import write_json, write_results
from router.eval.bootstrap import model_level_bootstrap
from router.eval.metrics import query_hardness, reliability_curve


def difficulty_probe(z, semantic, family, shared_y, shared_mask, samples, seed, stop):
    """Cross-fit within each family and resample the same queries for both probes."""
    hardness = query_hardness(shared_y, shared_mask)
    result = []
    for name in np.unique(family):
        stop.check()
        rows = np.flatnonzero((family == name) & np.isin(hardness, ("easy", "hard")))
        y = (hardness[rows] == "hard").astype(np.uint8)
        size = np.bincount(y, minlength=2)
        if size.min() < 2:
            result.append({"family": name, "queries": len(rows), "hard": int(size[1]), "status": "insufficient_classes"})
            continue
        folds = list(StratifiedKFold(n_splits=min(5, int(size.min())), shuffle=True, random_state=seed).split(rows, y))
        dimension = min(z.shape[1], semantic.shape[1], min(len(train) for train, _ in folds))
        scores = np.zeros((len(rows), 2))
        for train, test in folds:
            for col, values in enumerate((z, semantic)):
                x_train, x_test = values[rows[train]], values[rows[test]]
                if values.shape[1] > dimension:
                    pca = PCA(n_components=dimension, svd_solver="randomized", random_state=seed)
                    x_train = pca.fit_transform(x_train)
                    x_test = pca.transform(x_test)
                scores[test, col] = LogisticRegression(max_iter=500).fit(x_train, y[train]).predict_proba(x_test)[:, 1]
        auc = roc_auc_score(y, scores[:, 0]), roc_auc_score(y, scores[:, 1])
        rng = np.random.default_rng(seed)
        hard, easy = np.flatnonzero(y), np.flatnonzero(1 - y)
        draws = []
        for i in range(samples):
            if i % 32 == 0:
                stop.check()
            idx = np.concatenate((rng.choice(hard, len(hard)), rng.choice(easy, len(easy))))
            draws.append([roc_auc_score(y[idx], scores[idx, col]) for col in range(2)])
        bands = np.percentile(np.column_stack((draws, np.subtract(*np.asarray(draws).T))), [2.5, 97.5], axis=0)
        result.append({
            "family": name, "queries": len(rows), "hard": int(size[1]), "status": "ok", "dimension": dimension,
            "z_auroc": auc[0], "semantic_auroc": auc[1], "difference": auc[0] - auc[1],
            "z_low": bands[0, 0], "z_high": bands[1, 0], "semantic_low": bands[0, 1],
            "semantic_high": bands[1, 1], "difference_low": bands[0, 2], "difference_high": bands[1, 2],
        })
    return result


def storage_paths(run: Path) -> list[Path]:
    return sorted(path.parent for path in (run / "folds").glob("*/*/*/done.json"))


def collect_losses(shards: list[Path], calibration_budget: int, work: Path, stop: Stop) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average anchor seeds within a fold while retaining paired query IDs."""
    columns = ["variant", "held_out", "budget", "strategy", "split", "qid", "y", "p"]
    by_fold, calibration = [], []
    fold_keys = sorted({path.parent.parent for path in shards})
    for fold in fold_keys:
        stop.check()
        saved = work / "losses" / fold.name
        if (saved / "done.json").is_file():
            by_fold.append(pd.read_parquet(saved / "losses.parquet"))
            calibration.append(pd.read_parquet(saved / "calibration.parquet"))
            continue
        temporary = []
        calibration_fold = []
        for shard in (path for path in shards if path.parent.parent == fold):
            stop.check()
            frame = pd.read_parquet(shard / "predictions.parquet", columns=columns)
            subset = frame[(frame["budget"] == calibration_budget) & (frame["strategy"] == "stratified")]
            if not subset.empty:
                calibration_fold.append(subset[["variant", "split", "y", "p"]])
            p = np.clip(frame.pop("p").to_numpy(), 1e-6, 1 - 1e-6)
            y = frame.pop("y").to_numpy()
            frame["log_loss"] = -xlogy(y, p) - xlogy(1 - y, 1 - p)
            frame["brier"] = (y - p) ** 2
            temporary.append(frame)
        keys = ["variant", "held_out", "budget", "strategy", "split", "qid"]
        losses = pd.concat(temporary, ignore_index=True).groupby(keys, as_index=False)[["log_loss", "brier"]].mean()
        calibration_data = (pd.concat(calibration_fold, ignore_index=True) if calibration_fold else
                            pd.DataFrame(columns=["variant", "split", "y", "p"]))
        write_results(saved / "losses.parquet", losses)
        write_results(saved / "calibration.parquet", calibration_data)
        write_json(saved / "done.json", {"shards": len(temporary)})
        by_fold.append(losses)
        calibration.append(calibration_data)
        stop.progress = True
    nonempty = [table for table in calibration if not table.empty]
    calibration_table = pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()
    return pd.concat(by_fold, ignore_index=True), calibration_table


@lru_cache(maxsize=4)
def query_draws(queries: int, samples: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(queries, np.full(queries, 1 / queries), size=samples).astype(np.float32)


def intervals(frame: pd.DataFrame, samples: int, seed: int) -> dict:
    """Resample aligned query IDs across models, and whole models independently."""
    matrix = frame.pivot(index="qid", columns="held_out", values="loss").to_numpy()
    present = np.isfinite(matrix)
    values = np.nan_to_num(matrix)
    per_model = values.sum(axis=0) / present.sum(axis=0)
    estimate, low_model, high_model = model_level_bootstrap(per_model, samples, seed)
    weights = query_draws(len(values), samples, seed)
    counts = weights @ present.astype(np.float32)
    valid = np.all(counts > 0, axis=1)
    draws = ((weights @ values.astype(np.float32))[valid] / counts[valid]).mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5]) if len(draws) else (np.nan, np.nan)
    return {
        "estimate": estimate, "query_ci_low": low, "query_ci_high": high, "model_ci_low": low_model,
        "model_ci_high": high_model, "models": len(per_model), "queries": len(values),
    }


def make_intervals(losses: pd.DataFrame, samples: int, seed: int, work: Path, stop: Stop) -> pd.DataFrame:
    """Compute paired variant and anchor strategy differences plus curve intervals."""
    grouping = ["variant", "budget", "strategy", "split"]
    pairs = ["held_out", "qid"]
    groups = dict(tuple(losses.groupby(grouping, sort=True)))
    tables = []
    for (variant, budget, strategy, split), frame in groups.items():
        stop.check()
        path = work / "intervals" / f"{variant}-{budget}-{strategy}-{split}.parquet"
        if path.is_file():
            tables.append(pd.read_parquet(path))
            continue
        key = dict(zip(grouping, (variant, budget, strategy, split), strict=True))
        comparisons = [("absolute", frame)]
        if variant != "semantic":
            baseline = groups.get(("semantic", budget, strategy, split))
            if baseline is not None:
                comparisons.append((f"semantic:{strategy}", frame.merge(baseline, on=pairs, suffixes=("", "_ref"))))
        if strategy == "active" and (comparison := groups.get((variant, budget, "random", split))) is not None:
            comparisons.append((f"{variant}:random", frame.merge(comparison, on=pairs, suffixes=("", "_ref"))))
        rows = []
        for reference, table in comparisons:
            if table.empty:
                continue
            for metric in ("log_loss", "brier"):
                loss = table[metric] if reference == "absolute" else table[metric] - table[f"{metric}_ref"]
                rows.append({
                    **key, "reference": reference, "metric": metric,
                    **intervals(table[pairs].assign(loss=loss), samples, seed),
                })
        table = pd.DataFrame(rows)
        write_results(path, table)
        tables.append(table)
        stop.progress = True
    return pd.concat(tables, ignore_index=True)


def figures(run: Path, confidence: pd.DataFrame, calibration: pd.DataFrame, budget: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with TemporaryDirectory(dir=run) as temp:
        stage = Path(temp)
        curves = confidence[(confidence["metric"] == "log_loss") & (confidence["reference"] == "absolute")]
        fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
        for axis, (split, strategy) in zip(axes.flat, [(s, a) for s in ("test", "ood") for a in
                                                      ("random", "stratified", "active")], strict=True):
            table = curves[(curves["split"] == split) & (curves["strategy"] == strategy)]
            for variant, group in table.groupby("variant"):
                group = group.sort_values("budget")
                line, = axis.plot(group["budget"], group["estimate"], marker=".", label=variant)
                axis.fill_between(group["budget"], group["model_ci_low"], group["model_ci_high"], alpha=0.15,
                                  color=line.get_color())
            axis.set(title=f"{split.upper()} · {strategy}", xlabel="Label budget", ylabel="Log loss")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=len(handles))
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(stage / "onboarding_curves.png", dpi=145)
        plt.close(fig)

        if not calibration.empty:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True, sharey=True)
            for axis, split in zip(axes, ("test", "ood"), strict=True):
                axis.plot([0, 1], [0, 1], color="gray", linestyle="--")
                for variant, group in calibration[calibration["split"] == split].groupby("variant"):
                    axis.plot(group["confidence"], group["accuracy"], marker=".", label=variant)
                axis.set(title=split.upper(), xlabel="Predicted success", ylabel="Observed success")
                axis.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(stage / f"calibration_{budget}.png", dpi=145)
            plt.close(fig)
        for file in stage.iterdir():
            file.replace(run / file.name)


def build_report(run: Path, config, stop: Stop) -> dict:
    shards = storage_paths(run)
    metrics = pd.concat([pd.read_parquet(path / "metrics.parquet") for path in shards], ignore_index=True)
    write_results(run / "metrics.parquet", metrics)
    overall = metrics[metrics["slice"] == "all"]
    per_model = overall.groupby(["variant", "held_out", "budget", "strategy", "split", "metric"], as_index=False)[
        "value"
    ].mean()
    write_results(run / "per_model_metrics.csv", per_model)
    work = run / "report_work"
    with threadpool_limits(limits=1):
        losses, calibration = collect_losses(shards, config["calibration_budget"], work, stop)
        confidence = make_intervals(losses, config["bootstrap_samples"], config["seed"], work, stop)
    write_results(run / "confidence_intervals.csv", confidence)
    curves = confidence[(confidence["reference"] == "absolute") & (confidence["metric"] == "log_loss")]
    efficiency = []
    for (strategy, split), group in curves.groupby(["strategy", "split"]):
        ref = group[(group["variant"] == "semantic") & (group["budget"] == config["reference_budget"])]
        if ref.empty:
            continue
        threshold = ref["estimate"].iloc[0]
        for variant, method in group.groupby("variant"):
            passing = method[method["estimate"] <= threshold]["budget"]
            efficiency.append({"variant": variant, "strategy": strategy, "split": split,
                               "reference_budget": config["reference_budget"], "reference_log_loss": threshold,
                               "smallest_budget": None if passing.empty else int(passing.min())})
    write_results(run / "label_efficiency.csv", pd.DataFrame(efficiency))
    calibration_rows = []
    if not calibration.empty:
        for (variant, split), group in calibration.groupby(["variant", "split"]):
            calibration_rows.extend({"variant": variant, "split": split, **point}
                                    for point in reliability_curve(group["y"].to_numpy(), group["p"].to_numpy()))
    calibration_table = pd.DataFrame(calibration_rows)
    if not calibration_table.empty:
        write_results(run / "calibration.csv", calibration_table)
    figures(run, confidence, calibration_table, config["calibration_budget"])
    probe_paths = sorted(run.glob("folds/*/*/probe.csv"))
    if probe_paths:
        write_results(run / "difficulty_probe.csv", pd.concat([pd.read_csv(path) for path in probe_paths], ignore_index=True))
    endpoint = confidence[(confidence["split"] == "test") & (confidence["strategy"] == "stratified")
                          & (confidence["budget"] == config["calibration_budget"]) & (confidence["metric"] == "log_loss")
                          & confidence["variant"].isin(("prefill_last", "prefill_multi"))
                          & (confidence["reference"] == "semantic:stratified")]
    findings = {}
    for row in endpoint.itertuples():
        if row.model_ci_high < 0 and row.query_ci_high < 0:
            findings[row.variant] = "Lower log loss than semantic with both confidence intervals below zero."
        else:
            findings[row.variant] = "No clear improvement over semantic. Prefer semantic unless later evidence favors prefill."
    write_json(run / "findings.json", findings)
    return {"shards": len(shards), "held_out_models": sorted(metrics["held_out"].unique()),
            "variants": sorted(metrics["variant"].unique()), "findings": findings}
