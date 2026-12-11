"""Charts comparing the dummy (mean) baseline with nested-CV Ridge, per drug.

Usage (from the repository root):
    python analysis/make_prediction_charts.py sol_results sol_results/charts
    python analysis/make_prediction_charts.py analysis/results analysis/results/charts

RESULTS_DIR must contain dummy_metrics.csv, linear_metrics.csv and
drug_candidates.csv (written by dummy_regressor.py, linear_regressor.py and
prepare_data.py). PNGs are written to OUTPUT_DIR (default: this folder).
If deep_metrics.csv is there too, it also draws a CNN vs Ridge R² chart.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Palette: one data series (blue); gray is used only for reference lines.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"
REFERENCE = "#898781"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.size": 11,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 14,
    "axes.titleweight": "semibold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
})


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT_2, fontsize=10.5, va="bottom")


def load(results_dir: Path) -> pd.DataFrame:
    dummy = pd.read_csv(results_dir / "dummy_metrics.csv", dtype={"drug_id": str})
    ridge = pd.read_csv(results_dir / "linear_metrics.csv", dtype={"drug_id": str})
    drugs = pd.read_csv(results_dir / "drug_candidates.csv", dtype={"DRUG_ID": str})
    merged = dummy.merge(ridge, on=["drug_id", "drug_name"], suffixes=("_dummy", "_ridge"))
    merged = merged.merge(
        drugs[["DRUG_ID", "matched_cell_lines"]], left_on="drug_id", right_on="DRUG_ID"
    )
    return merged


def chart_sorted_r2(df, out):
    data = df.sort_values("r2_ridge", ascending=False).reset_index(drop=True)
    x = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x, data["r2_ridge"], width=0.7, color=SERIES, linewidth=0)
    baseline = data["r2_dummy"].mean()
    ax.axhline(baseline, color=REFERENCE, linestyle="--", linewidth=1.5)
    ax.text(len(data) - 1, baseline - 0.012, f"Dummy baseline (mean R² {baseline:.2f})",
            ha="right", va="top", color=TEXT_2, fontsize=10)
    median = data["r2_ridge"].median()
    ax.axhline(median, color=TEXT_2, linewidth=0.8, alpha=0.6)
    ax.text(len(data) - 1, median + 0.012, f"Ridge median {median:.2f}",
            ha="right", va="bottom", color=TEXT_2, fontsize=10)
    top = data.head(5)
    lines = ["Best predicted (R²)"] + [f"{r.drug_name}  {r.r2_ridge:.2f}" for r in top.itertuples()]
    ax.text(0.22, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
            fontsize=10, color=TEXT, linespacing=1.5)
    worst = data.tail(3)
    lines = ["Worst predicted (R²)"] + [f"{r.drug_name}  {r.r2_ridge:.2f}" for r in worst.itertuples()]
    ax.text(0.6, 0.97, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
            fontsize=10, color=TEXT, linespacing=1.5)
    ax.set_xlim(-1.5, len(data) + 0.5)
    ax.set_ylim(min(-0.06, data["r2_dummy"].min() - 0.04), data["r2_ridge"].max() + 0.1)
    ax.set_xticks([])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(f"{len(data)} drugs, sorted by Ridge R²")
    ax.set_ylabel("Held-out R² (5-fold mean)")
    ax.set_title("Ridge explains variance for every drug; the dummy baseline explains none", pad=26)
    subtitle(ax, "Nested-CV Ridge on 1,058-gene expression panel vs predicting the training-fold mean LN_IC50")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chart_rmse_scatter(df, out):
    fig, ax = plt.subplots(figsize=(7, 6.6))
    lo = min(df["rmse_ridge"].min(), df["rmse_dummy"].min()) * 0.95
    hi = max(df["rmse_ridge"].max(), df["rmse_dummy"].max()) * 1.03
    ax.plot([lo, hi], [lo, hi], color=REFERENCE, linestyle="--", linewidth=1.5)
    ax.text(hi * 0.985, hi * 0.985, "Equal error", rotation=45, ha="right", va="bottom",
            color=TEXT_2, fontsize=10, rotation_mode="anchor")
    ax.scatter(df["rmse_dummy"], df["rmse_ridge"], s=34, color=SERIES, alpha=0.85,
               edgecolors=SURFACE, linewidths=1)
    wins = int((df["rmse_ridge"] < df["rmse_dummy"]).sum())
    reduction = 100 * (1 - df["rmse_ridge"] / df["rmse_dummy"]).mean()
    ax.text(0.97, 0.05, f"Ridge lower error on {wins}/{len(df)} drugs\n"
            f"Mean RMSE reduction {reduction:.0f}%",
            transform=ax.transAxes, ha="right", va="bottom", color=TEXT, fontsize=10.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Dummy RMSE (LN_IC50)")
    ax.set_ylabel("Ridge RMSE (LN_IC50)")
    ax.set_title("Every drug sits below the diagonal", pad=26)
    subtitle(ax, "One dot per drug; below the line = Ridge has lower held-out error")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chart_r2_vs_spearman(df, out):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(df["r2_ridge"], df["spearman_ridge"], s=34, color=SERIES, alpha=0.85,
               edgecolors=SURFACE, linewidths=1)
    rho = df[["r2_ridge", "spearman_ridge"]].corr(method="spearman").iloc[0, 1]
    # Top drugs: stagger labels to the left of their dots so they don't collide
    offsets = [(-16, -22), (-16, 10), (-12, -12)]
    for offset, row in zip(offsets, df.nlargest(3, "r2_ridge").itertuples()):
        ax.annotate(row.drug_name, (row.r2_ridge, row.spearman_ridge),
                    xytext=offset, textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=TEXT,
                    arrowprops=dict(arrowstyle="-", color=TEXT_2, linewidth=0.6))
    # Bottom drugs overlap almost exactly, so name them in one label
    bottom = df.nsmallest(3, "r2_ridge")
    ax.annotate(", ".join(bottom["drug_name"]),
                (bottom["r2_ridge"].mean(), bottom["spearman_ridge"].mean()),
                xytext=(14, 4), textcoords="offset points", fontsize=9, color=TEXT)
    ax.set_xlabel("Ridge R²")
    ax.set_ylabel("Ridge Spearman (rank correlation)")
    ax.set_xlim(0, df["r2_ridge"].max() + 0.05)
    ax.set_title("Accuracy and ranking quality move together", pad=26)
    subtitle(ax, f"One dot per drug; R² vs Spearman agreement ρ = {rho:.2f}")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chart_r2_vs_cells(df, out):
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(df["matched_cell_lines"], df["r2_ridge"], s=34, color=SERIES, alpha=0.85,
               edgecolors=SURFACE, linewidths=1)
    rho = df[["matched_cell_lines", "r2_ridge"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel("Matched cell lines for the drug")
    ax.set_ylabel("Ridge R²")
    ax.set_ylim(bottom=0)
    ax.set_title("Sample size does not explain which drugs are predictable", pad=26)
    subtitle(ax, f"One dot per drug; Spearman ρ = {rho:.2f}")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def chart_cnn_vs_ridge(df, out):
    fig, ax = plt.subplots(figsize=(7, 6.6))
    lo = min(df["r2_ridge"].min(), df["r2_cnn"].min()) - 0.03
    hi = max(df["r2_ridge"].max(), df["r2_cnn"].max()) + 0.03
    ax.plot([lo, hi], [lo, hi], color=REFERENCE, linestyle="--", linewidth=1.5)
    ax.text(hi - 0.01, hi - 0.01, "Equal R²", rotation=45, ha="right", va="bottom",
            color=TEXT_2, fontsize=10, rotation_mode="anchor")
    ax.scatter(df["r2_ridge"], df["r2_cnn"], s=34, color=SERIES, alpha=0.85,
               edgecolors=SURFACE, linewidths=1)
    wins = int((df["r2_cnn"] > df["r2_ridge"]).sum())
    ax.text(0.97, 0.05, f"CNN higher R² on {wins}/{len(df)} drugs\n"
            f"Mean R²: CNN {df['r2_cnn'].mean():.2f}, Ridge {df['r2_ridge'].mean():.2f}",
            transform=ax.transAxes, ha="right", va="bottom", color=TEXT, fontsize=10.5)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Ridge held-out R²")
    ax.set_ylabel("CNN held-out R²")
    ax.set_title("1D CNN vs Ridge, per drug", pad=26)
    subtitle(ax, "One dot per drug; above the line = CNN explains more variance")
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    results_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load(results_dir)
    charts = {
        "1_ridge_r2_by_drug.png": chart_sorted_r2,
        "2_rmse_ridge_vs_dummy.png": chart_rmse_scatter,
        "3_r2_vs_spearman.png": chart_r2_vs_spearman,
        "4_r2_vs_cell_lines.png": chart_r2_vs_cells,
    }
    deep_path = results_dir / "deep_metrics.csv"
    if deep_path.exists():
        deep = pd.read_csv(deep_path, dtype={"drug_id": str})[["drug_id", "r2", "rmse", "spearman"]]
        df = df.merge(deep.rename(columns={"r2": "r2_cnn", "rmse": "rmse_cnn", "spearman": "spearman_cnn"}),
                      on="drug_id", how="left")
        if df["r2_cnn"].notna().all():
            charts["5_cnn_vs_ridge_r2.png"] = chart_cnn_vs_ridge
        else:
            print("deep_metrics.csv does not cover every drug; skipping the CNN chart")
    for name, make in charts.items():
        make(df, out_dir / name)
        print(f"Wrote {out_dir / name}")


if __name__ == "__main__":
    main()
