"""
make_results.py

Turns the CSVs from the earlier scripts into the final table and figures.

Reads  (from results/):
    drug_candidates.csv            the selected drugs          (prepare_data.py)
    dummy_metrics.csv              mean-baseline metrics       (dummy_regressor.py)
    linear_metrics.csv             Ridge metrics               (linear_regressor.py)
    deep_metrics.csv               CNN metrics, optional       (deep_regressor.py)
    target_recovery.csv            gene-ranking hits           (analyze_rankings.py)
    method_agreement.csv           ranking overlaps            (analyze_rankings.py)

Writes (to results/):
    prediction_table.csv   one row per selected drug: dummy / linear / deep metrics
                           (deep columns stay blank if deep_metrics.csv is absent)
    target_recovery.png    mean hit rate of exact targets and related genes in the
                           top k genes, for Direct (+), Ridge (-) and SHAP (-) if present,
                           i.e. target higher in sensitive cells, against chance
    recovery_summary.csv   the numbers behind that figure, plus the median best target
                           rank (best fold, and typical fold), the chance method
                           (permutation or exact) and share of results with p < 0.05
    method_agreement.png   heatmaps of mean Jaccard overlap (one per k) and mean
                           Spearman correlation between every pair of ranking setups

Every step checks that ALL selected drugs are covered, so a pilot run
(--max-drugs / --drug-id) can't silently produce a partial figure.

Usage:  python make_results.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, TOP_KS

METRIC_FIELDS = ("n", "rmse", "r2", "spearman")
# The scripts name their methods differently; map them to short names.
METHOD_NAMES = {"dummymean": "dummy", "dummy": "dummy", "ridge": "linear", "linear": "linear",
                "cnn": "deep", "deep": "deep"}


def read_required(path, **kwargs):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the earlier scripts first.")
    return pd.read_csv(path, **kwargs)


def load_selected_drugs(results_dir):
    """The drugs every output must cover (one row each)."""
    return read_required(results_dir / "drug_candidates.csv", dtype={"DRUG_ID": str})


def require_all_drugs(found_ids, selected_ids, what, hint=""):
    """Stop with a clear message if any selected drug is missing from `found_ids`."""
    missing = set(selected_ids) - set(found_ids)
    if missing:
        raise ValueError(f"{what} missing selected drug IDs: " + ", ".join(sorted(missing)) + hint)


RERUN_HINT = ". Rerun analyze_rankings.py without --max-drugs or --drug-id."


# ----------------------------------------------------------------------------
# 1. Prediction table
# ----------------------------------------------------------------------------
def load_prediction_metrics(results_dir):
    """Dummy, linear and (if available) deep metrics in one table, with a clean 'prediction_method'."""
    dummy_path = results_dir / "dummy_metrics.csv"
    linear_path = results_dir / "linear_metrics.csv"
    deep_path = results_dir / "deep_metrics.csv"
    if dummy_path.exists() and linear_path.exists():
        parts = [pd.read_csv(dummy_path), pd.read_csv(linear_path)]
        if deep_path.exists():
            parts.append(pd.read_csv(deep_path))
        metrics = pd.concat(parts, ignore_index=True)
    else:  # older runs wrote a single combined file
        metrics = read_required(results_dir / "metrics.csv")

    metrics["drug_id"] = metrics["drug_id"].astype(str)
    metrics["prediction_method"] = metrics["method"].astype(str).str.casefold().map(METHOD_NAMES)
    return metrics.loc[metrics["prediction_method"].notna()].copy()


def make_prediction_table(results_dir):
    candidates = load_selected_drugs(results_dir)
    metrics = load_prediction_metrics(results_dir)

    if metrics.duplicated(["drug_id", "prediction_method"]).any():
        raise ValueError("Prediction metrics must have one aggregate row per drug and method.")
    selected_ids = set(candidates["DRUG_ID"])
    require_all_drugs(metrics["drug_id"], selected_ids, "Prediction metrics are")
    # Deep results are optional, but if they exist they have to cover every drug
    methods = ["dummy", "linear"]
    if (metrics["prediction_method"] == "deep").any():
        methods.append("deep")
    for method in methods:
        has_method = metrics.loc[metrics["prediction_method"] == method, "drug_id"]
        require_all_drugs(has_method, selected_ids, f"{method} metrics are",
                          ". Rerun run_deep.sbatch without LIMIT." if method == "deep" else "")

    # Start with the drug info, then attach each method's metrics as extra columns
    table = candidates.rename(columns={
        "DRUG_ID": "drug_id", "DRUG_NAME": "drug_name", "PUTATIVE_TARGET": "putative_target",
    })[["drug_id", "drug_name", "putative_target", "matched_cell_lines", "mapped_targets"]].copy()
    for method in methods:
        this_method = metrics.loc[metrics["prediction_method"] == method]
        fields = this_method.set_index("drug_id")[list(METRIC_FIELDS)]
        fields = fields.rename(columns={f: f"{method}_{f}" for f in METRIC_FIELDS})
        table = table.merge(fields, how="left", left_on="drug_id", right_index=True)

    # Leave the deep columns blank if the CNN hasn't been run
    if "deep" not in methods:
        for field in METRIC_FIELDS:
            table[f"deep_{field}"] = np.nan

    output_path = results_dir / "prediction_table.csv"
    table.to_csv(output_path, index=False)
    return output_path, len(table)


# ----------------------------------------------------------------------------
# 2. Target-recovery figure
# ----------------------------------------------------------------------------
# Both methods test the same hypothesis: the target is more highly expressed in
# sensitive cells. Direct scores are sensitive-minus-resistant expression, so that
# is the "positive" end; Ridge coefficients predict LN_IC50 (lower = sensitive),
# so that is the "negative" end. Opposite directions are a different hypothesis
# and are not averaged in. SHAP scores use the same sign as Ridge.
EXPECTED_DIRECTION = {"DirectMeasurement": "positive", "Ridge": "negative", "SHAP": "negative"}
METHOD_STYLES = {"DirectMeasurement": ("Direct measurement (+)", "#3569a8"),
                 "Ridge": ("Linear Ridge (−)", "#d17a22"),
                 "SHAP": ("CNN SHAP (−)", "#3a9a5b")}
TARGET_KINDS = {"exact": "Exact target", "related": "Related gene (HGNC group)"}


def make_target_recovery_figure(results_dir):
    recovery = read_required(results_dir / "target_recovery.csv", dtype={"drug_id": str},
                             low_memory=False)
    expected = recovery["direction"] == recovery["method"].map(EXPECTED_DIRECTION)
    is_all = recovery["fold"].astype(str) == "ALL"
    # Across-fold summary rows, in each method's expected direction, exact + related
    rows = recovery.loc[is_all & expected].copy()
    require_all_drugs(rows.loc[rows["target_kind"] == "exact", "drug_id"],
                      load_selected_drugs(results_dir)["DRUG_ID"],
                      "Target-recovery results do not include every selected drug; "
                      "missing:", RERUN_HINT)
    for column in ("hit", "chance_hit_rate", "best_target_rank", "permutation_p"):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")

    # Average over ranking configurations (Direct tail sizes) WITHIN each drug first,
    # then over drugs, so every drug counts equally.
    groups = ["method", "target_kind", "k"]
    per_drug = rows.groupby(["drug_id", *groups], as_index=False).agg(
        recovery=("hit", "mean"), chance=("chance_hit_rate", "mean"),
        best_rank=("best_target_rank", "median"),
    )
    summary = per_drug.groupby(groups, as_index=False).agg(
        hit_rate=("recovery", "mean"), chance=("chance", "mean"),
        median_best_rank_best_fold=("best_rank", "median"), n_drugs=("recovery", "count"),
    )
    # best_target_rank on the ALL rows is the best of the 5 folds, which is optimistic,
    # so also report the median over folds
    fold_rows = recovery.loc[~is_all & expected, ["drug_id", *groups, "best_target_rank"]].copy()
    fold_rows["best_target_rank"] = pd.to_numeric(fold_rows["best_target_rank"], errors="coerce")
    typical = (
        fold_rows.groupby(["drug_id", *groups])["best_target_rank"].median()
        .groupby(groups).median().rename("median_best_rank_typical_fold").reset_index()
    )
    summary = summary.merge(typical, on=groups, how="left")
    # Share of (drug, ranking setup) results whose permutation p-value is < 0.05
    significant = (
        rows.loc[rows["permutation_p"].notna()]
        .assign(p_below_005=lambda d: d["permutation_p"] < 0.05)
        .groupby(groups, as_index=False)["p_below_005"].mean()
        .rename(columns={"p_below_005": "frac_p_below_0.05"})
    )
    summary = summary.merge(significant, on=groups, how="left")
    summary.insert(1, "direction", summary["method"].map(EXPECTED_DIRECTION))
    # Note whether each method's chance rate came from permutations or the exact formula
    permuted = rows.groupby("method")["permutation_p"].apply(lambda p: p.notna().any())
    summary["chance_method"] = summary["method"].map(
        lambda m: "permutation" if permuted.get(m, False) else "exact")
    summary_path = results_dir / "recovery_summary.csv"
    summary.round(4).to_csv(summary_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (kind, kind_label) in zip(axes, TARGET_KINDS.items()):
        for method, (label, color) in METHOD_STYLES.items():
            data = summary.loc[(summary["method"] == method)
                               & (summary["target_kind"] == kind)].sort_values("k")
            if data.empty:
                continue
            ax.plot(data["k"], data["hit_rate"], marker="o", color=color,
                    label=f"{label} recovery")
            ax.plot(data["k"], data["chance"], marker=".", linestyle="--", color=color,
                    alpha=0.8, label=f"{label} chance")
        n_drugs = int(summary.loc[summary["target_kind"] == kind, "n_drugs"].max())
        ax.set(title=f"{kind_label} ({n_drugs} drugs)", xlabel="Top-k genes",
               xticks=list(TOP_KS), ylim=(0, 1))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean hit rate (across folds and drugs)")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Target recovery: target more highly expressed in sensitive cells")
    fig.tight_layout()
    output_path = results_dir / "target_recovery.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path, summary_path


# ----------------------------------------------------------------------------
# 3. Method-agreement figure
# ----------------------------------------------------------------------------
def setup_key(method, direction, tail_fraction):
    """Identify one ranking setup. Ridge has no tail fraction (NaN -> None);
    rounding avoids float mismatches like 0.15000000000000002 vs 0.15."""
    fraction = None if pd.isna(tail_fraction) else round(float(tail_fraction), 2)
    return method, direction, fraction


def setup_label(setup):
    method, direction, fraction = setup
    sign = "+" if direction == "positive" else "-"
    if method == "DirectMeasurement":
        return f"Direct {sign} {fraction:.0%}"
    return f"{method} {sign}"


def ordered_setups(agreement):
    """All ranking setups in the file: Direct by tail size (+ before -), then Ridge, then SHAP."""
    found = set()
    for row in agreement.itertuples(index=False):
        found.add(setup_key(row.method_a, row.direction_a, row.tail_fraction_a))
        found.add(setup_key(row.method_b, row.direction_b, row.tail_fraction_b))
    direct = sorted((s for s in found if s[0] == "DirectMeasurement"),
                    key=lambda s: (s[2], s[1] != "positive"))
    others = [sorted((s for s in found if s[0] == method), key=lambda s: s[1] != "positive")
              for method in ("Ridge", "SHAP")]
    return direct + others[0] + others[1]


def make_method_agreement_figure(results_dir):
    agreement = read_required(results_dir / "method_agreement.csv", dtype={"drug_id": str})
    require_all_drugs(agreement["drug_id"], load_selected_drugs(results_dir)["DRUG_ID"],
                      "Method-agreement results do not include every selected drug; "
                      "missing:", RERUN_HINT)

    setups = ordered_setups(agreement)
    labels = [setup_label(s) for s in setups]
    position = {setup: i for i, setup in enumerate(setups)}
    pair_columns = ["method_a", "direction_a", "tail_fraction_a",
                    "method_b", "direction_b", "tail_fraction_b"]

    # Three Jaccard panels (0..1) plus one Spearman panel (-1..1) over all genes
    metrics = [(f"jaccard_at_{k}", f"Jaccard overlap at k={k}") for k in TOP_KS]
    metrics.append(("spearman", "Spearman correlation (all genes)"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(27, 7), constrained_layout=True)
    images = []
    for ax, (column, title) in zip(axes, metrics):
        # Mean of the metric for each pair of setups, averaged over drugs and folds
        means = agreement.groupby(pair_columns, dropna=False)[column].mean().reset_index()

        matrix = np.full((len(setups), len(setups)), np.nan)
        for m_a, d_a, f_a, m_b, d_b, f_b, value in means.itertuples(index=False, name=None):
            i = position[setup_key(m_a, d_a, f_a)]
            j = position[setup_key(m_b, d_b, f_b)]
            matrix[i, j] = matrix[j, i] = value      # symmetric
        np.fill_diagonal(matrix, 1.0)                # a ranking fully agrees with itself

        if column == "spearman":
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        else:
            image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis")
        images.append(image)
        ax.set_title(title)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
        ax.tick_params(length=0)
    fig.colorbar(images[0], ax=axes[:-1], label="Mean Jaccard overlap", shrink=0.8)
    fig.colorbar(images[-1], ax=axes[-1], label="Mean Spearman correlation", shrink=0.8)
    output_path = results_dir / "method_agreement.png"
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


# ----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Build the per-drug prediction table and figures.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()

    prediction_path, drug_count = make_prediction_table(args.results_dir)
    print(f"Wrote {prediction_path} ({drug_count} selected drugs)")
    recovery_path, summary_path = make_target_recovery_figure(args.results_dir)
    agreement_path = make_method_agreement_figure(args.results_dir)
    print(f"Wrote {recovery_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {agreement_path}")


if __name__ == "__main__":
    main()