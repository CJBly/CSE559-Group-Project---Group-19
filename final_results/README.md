# Final results

This folder holds the results used in the final report. They were produced on
ASU Sol on 2026-12-10/11 by the pipeline in [`analysis/`](../analysis/), with
`run_deep.sbatch` (CNN + SHAP) followed by `run_rankings.sbatch` (rankings
with SHAP added):

* seed 2026 for all cross-validation folds (the same folds as the midterm)
* 1,000 response permutations for the Direct and Ridge chance levels
* the same prepared data as the midterm: 179 drugs, 690 cell lines, 1,058 genes

Only files that are new or changed since the midterm are here. The data
preparation, dummy and Ridge outputs did not change; they are in
[`sol_results/`](../sol_results/). The Direct and Ridge rows of
`target_recovery.csv` are identical to the midterm ones.

To regenerate, follow "Running on ASU Sol" in the [root README](../README.md).

## Headline results

**Prediction (5-fold CV per drug, mean over the 179 drugs):**

| Model | R² | Spearman | RMSE (LN_IC50) |
|---|---|---|---|
| Dummy (training-fold mean) | −0.01 | undefined | 1.44 |
| Ridge (nested CV) | **0.29** | **0.52** | **1.20** |
| 1D CNN | 0.21 | 0.44 | 1.27 |

Ridge has a higher R² than the CNN on all 179 drugs (mean gap 0.08). The two
track each other closely across drugs (Spearman ρ = 0.92 between their per-drug
R²), so drugs that are easy for one model are easy for the other. The CNN
beats the dummy RMSE on 178 of 179 drugs.

**Target recovery, exact target** (mean hit rate; each method in the
direction where the target is more highly expressed in sensitive cells):

| | k = 10 | k = 25 | k = 50 | Median best rank: best fold / typical fold |
|---|---|---|---|---|
| Ridge (chance) | **15.1%** (2.0%) | **18.9%** (4.6%) | **24.7%** (8.8%) | 123 / 274 |
| CNN SHAP (chance) | 9.2% (1.9%) | 14.6% (4.6%) | 20.2% (9.0%) | 76 / 249 |
| Direct (chance) | 5.6% (1.5%) | 11.4% (4.0%) | 19.4% (7.8%) | 176 / 219 |

**Target recovery, related gene** (same HGNC group, 159 drugs):

| | k = 10 | k = 25 | k = 50 |
|---|---|---|---|
| Ridge (chance) | 21.0% (16.0%) | 36.9% (30.5%) | 53.0% (44.7%) |
| CNN SHAP (chance) | 25.0% (16.5%) | 38.6% (32.0%) | 52.8% (46.9%) |
| Direct (chance) | 33.1% (17.3%) | 38.8% (28.6%) | 54.7% (38.8%) |

The best rank is out of 1,058 genes. "Best fold" takes each drug's best rank
over its 5 folds (this is the number in the midterm report); "typical fold"
takes the median over folds.

**Agreement between rankings** (mean over drugs and folds, expected
directions; Direct uses the 50% tails):

| Pair | Jaccard @10 | Jaccard @50 | Spearman (all genes) |
|---|---|---|---|
| Ridge vs Direct | 0.03 | 0.11 | 0.44 |
| Ridge vs SHAP | 0.04 | 0.09 | 0.32 |
| SHAP vs Direct | 0.03 | 0.06 | 0.30 |

## Figures

| File | What it shows |
|---|---|
| [`target_recovery.png`](target_recovery.png) | Hit rate at k = 10/25/50 for direct measurement, Ridge and CNN SHAP, with each method's chance level as a dashed line. Left: exact target (179 drugs). Right: related gene (159 drugs). |
| [`method_agreement.png`](method_agreement.png) | Heatmaps comparing every pair of the 24 gene rankings (direct measurement at 10 tail sizes × 2 directions, Ridge × 2, SHAP × 2): Jaccard overlap of the top 10/25/50 genes, and Spearman correlation over all genes. |
| [`charts/5_cnn_vs_ridge_r2.png`](charts/5_cnn_vs_ridge_r2.png) | CNN R² against Ridge R², one dot per drug; every drug is below the equal-R² line. |
| [`charts/1_ridge_r2_by_drug.png`](charts/1_ridge_r2_by_drug.png) to [`charts/4_r2_vs_cell_lines.png`](charts/4_r2_vs_cell_lines.png) | The four Ridge charts from the midterm, redrawn from the same numbers. |

The charts are made by
`python analysis/make_prediction_charts.py analysis/results analysis/results/charts`;
the two PNGs above them by `analysis/make_results.py`.

## Files

**CNN** (`tune_deep.py`, `deep_regressor.py`)

| File | Contents |
|---|---|
| `deep_tuning.csv` | Validation loss and best epoch for each of the 5 candidate CNN settings, on the training part of fold 1 for every 30th drug (6 drugs). No test folds were used. |
| `deep_config.json` | The chosen settings: max pooling, 16 channels, dropout 0.5, learning rate 1e-3, weight decay 1e-2. |
| `deep_metrics.csv`, `deep_fold_metrics.csv` | Held-out `rmse`, `r2`, `spearman` per drug (mean of 5 folds) and per fold, method `CNN`. Same columns as the dummy/linear files. |
| `deep_fold_assignments.csv` | Which fold each cell line was held out in. Identical to `sol_results/fold_assignments.csv`, so the CNN was tested on the same splits as Ridge and the dummy. |
| `deep_training_log.csv` | Per drug and fold: training/test sizes, the epoch kept by early stopping and its validation loss. The median best epoch is 14 (max 116), so no fold hit the 200-epoch limit. |
| `shap_scores.npz` | One array per drug ID, shape 5 folds × 1,058 genes, of signed SHAP gene scores computed on each training fold. Genes are in the `prepared_data.npz` order. |

**Results** (`analyze_rankings.py`, `make_results.py`)

| File | Contents |
|---|---|
| `prediction_table.csv` | One row per drug: name, targets, number of cell lines, and `n`/`rmse`/`r2`/`spearman` for dummy, linear (Ridge) and deep (CNN). |
| `recovery_summary.csv` | The numbers behind `target_recovery.png`, per method, target type and k: `hit_rate`, `chance`, `chance_method` (`permutation` or `exact`), `median_best_rank_best_fold`, `median_best_rank_typical_fold`, `n_drugs`, `frac_p_below_0.05`. |
| `target_recovery.csv` | Same format as the midterm file, plus SHAP rows. |
| `method_agreement.csv` | Same format as the midterm file, now over 24 rankings (276 pairs per drug and fold). |

## Notes for reading the files

* **SHAP sign.** Each gene's score is the mean over training cells of
  SHAP value × standardized expression. For a linear model this equals
  coefficient × variance, so SHAP uses the Ridge convention: `negative` means
  higher expression predicts lower LN_IC50 (more sensitive).
* **SHAP chance level.** SHAP has no permutation test, because that would mean
  retraining the CNN for every shuffle. Its chance is the exact hypergeometric
  probability of a target landing in the top k by luck, and its
  `permutation_p` is blank. The exact chance is close to the permutation
  chance for Ridge (2.0% vs 1.9% at k = 10).
* **Early stopping.** 15% of each training fold was held out to decide when to
  stop. The CNN therefore trained on fewer cells than Ridge, which refits on
  the whole training fold.
* **IKK-1 label.** `common.py` maps the GDSC label "IKK-1" to IKBKB, but IKK-1
  is CHUK. This only affects BMS-345541 and was left as is so all results stay
  comparable with the midterm.
* **Not included:** `rankings_top50.csv` (85 MB). Regenerate it with
  `run_rankings.sbatch`.
