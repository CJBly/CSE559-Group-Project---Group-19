# Midterm results

This folder is the committed snapshot of the results used in the midterm
report. Everything here was produced on ASU Sol on 2026-11-20 by the pipeline
in [`analysis/`](../analysis/), using the Slurm scripts in the repository root
(`run_regressors.sbatch`, then `run_rankings.sbatch`):

* seed 2026 for all cross-validation folds
* 1,000 response permutations for the target-recovery chance levels
* default data preparation: L1000 landmark panel plus drug targets

To regenerate it, follow "Running on ASU Sol" in the [root README](../README.md);
the same outputs are written to `analysis/results/`.

## Dataset

From [`data_summary.json`](data_summary.json):

| | |
|---|---|
| Cell lines (DepMap models matched to GDSC2) | 690 |
| Drugs with ≥ 300 matched cell lines | 279 |
| Drugs selected (targets map to genes) | **179** |
| Expression genes (L1000 landmarks + drug targets) | 1,058 |
| Drug / cell-line pairs (LN_IC50) | 114,173 |

## Headline results

**Prediction (5-fold CV per drug, mean over the 179 drugs):**

| Model | R² | Spearman | RMSE (LN_IC50) |
|---|---|---|---|
| Dummy (training-fold mean) | −0.01 | undefined | 1.44 |
| Ridge (nested CV) | **0.29** | **0.52** | **1.20** |

Ridge has lower held-out error than the dummy baseline on all 179 drugs.

**Target recovery** (mean hit rate; each method in the direction where the
target is more highly expressed in sensitive cells; chance from 1,000
permutations):

| | k = 10 | k = 25 | k = 50 |
|---|---|---|---|
| Ridge, exact target (chance) | **15.1%** (2.0%) | 18.9% (4.6%) | 24.7% (8.8%) |
| Direct, exact target (chance) | 5.6% (1.5%) | 11.4% (4.0%) | 19.4% (7.8%) |
| Ridge, related gene (chance) | 21.0% (16.0%) | 36.9% (30.5%) | 53.0% (44.7%) |
| Direct, related gene (chance) | 33.1% (17.3%) | 38.8% (28.6%) | 54.7% (38.8%) |

Median best rank of the exact target, out of 1,058 genes: Ridge 123,
Direct 176.

## Figures

| File | What it shows |
|---|---|
| [`target_recovery.png`](target_recovery.png) | Hit rate at k = 10/25/50 for direct measurement and Ridge, with the permutation chance level as a dashed line. Left panel: exact target (179 drugs). Right panel: related gene in the same HGNC group (159 drugs). |
| [`method_agreement.png`](method_agreement.png) | Heatmaps comparing every pair of the 22 gene rankings (direct measurement at 10 tail sizes × 2 directions, Ridge × 2 directions): Jaccard overlap of the top 10/25/50 genes, and Spearman correlation over all genes. |
| [`charts/1_ridge_r2_by_drug.png`](charts/1_ridge_r2_by_drug.png) | Ridge R² for each drug, sorted, against the dummy baseline, with the best and worst drugs named. |
| [`charts/2_rmse_ridge_vs_dummy.png`](charts/2_rmse_ridge_vs_dummy.png) | Ridge RMSE against dummy RMSE, one dot per drug; every drug is below the equal-error line. |
| [`charts/3_r2_vs_spearman.png`](charts/3_r2_vs_spearman.png) | Ridge R² against Ridge Spearman per drug (ρ = 0.92). |
| [`charts/4_r2_vs_cell_lines.png`](charts/4_r2_vs_cell_lines.png) | Ridge R² against the number of cell lines per drug (ρ = 0.10): sample size does not explain predictability. |

`target_recovery.png` and `method_agreement.png` are made by
`analysis/make_results.py`; the four charts by
`python analysis/make_prediction_charts.py sol_results sol_results/charts`.

## Tables for the report

| File | Contents |
|---|---|
| [`prediction_table.csv`](prediction_table.csv) | One row per drug: name, putative and mapped targets, number of cell lines, and `n`/`rmse`/`r2`/`spearman` for dummy and linear (Ridge). The `deep_*` columns are empty placeholders for the deep model in the final report. |
| [`recovery_summary.csv`](recovery_summary.csv) | The numbers behind `target_recovery.png`, per method, target type (`exact`/`related`) and k: `hit_rate`, `chance`, `median_best_rank`, `n_drugs`, and `frac_p_below_0.05` (share of drug × ranking results with permutation p < 0.05). |

## All files

**Data preparation** (`prepare_data.py`)

| File | Contents |
|---|---|
| `data_summary.json` | Dataset counts (table above) and the list of mapped target genes. |
| `drug_candidates.csv` | The 179 selected drugs: `DRUG_ID`, `DRUG_NAME`, `PUTATIVE_TARGET` (GDSC label), `matched_cell_lines`, `mapped_targets` (gene symbols). |
| `prepared_data.npz` | The matched expression matrix and responses used by every later step (NumPy archive; load with `analysis/common.py:load_prepared`). |

**Prediction** (`dummy_regressor.py`, `linear_regressor.py`)

| File | Contents |
|---|---|
| `dummy_metrics.csv`, `linear_metrics.csv` | One row per drug: held-out `rmse`, `r2`, `spearman` averaged over the 5 folds; `n` = cell lines tested. |
| `dummy_fold_metrics.csv`, `linear_fold_metrics.csv` | The same metrics for each fold separately. |
| `dummy_fold_assignments.csv`, `fold_assignments.csv` | Which fold each cell line (`model_id`) was held out in, per drug, for the dummy and Ridge runs. They are identical, so both models were tested on the same splits. |
| `fold_hyperparameters.csv` | The Ridge penalty (`ridge_alpha`) chosen by inner 5-fold CV for each drug and fold. |

**Gene rankings** (`analyze_rankings.py`)

| File | Contents |
|---|---|
| `target_recovery.csv` | For each drug, fold and ranking: whether an exact target / related gene is in the top k (`hit`), `best_target_rank`, the targets and HGNC groups used, and on the cross-fold rows (`fold = ALL`) the permutation `chance_hit_rate` and `permutation_p`. |
| `method_agreement.csv` | For each drug, fold and pair of rankings: `jaccard_at_10/25/50` and `spearman` over all genes. |

## Notes for reading the files

* **Directions.** Direct-measurement scores are sensitive-minus-resistant
  expression, so `positive` means higher in sensitive cells. Ridge
  coefficients predict LN_IC50 (lower = more sensitive), so for Ridge
  `negative` means higher expression in sensitive cells. The figures and
  `recovery_summary.csv` use `positive` for direct measurement and `negative`
  for Ridge; the full CSVs contain both directions.
* **Related genes for 20 drugs.** These drugs have no related genes in the
  1,058-gene panel (for example Lenalidomide → CRBN), so they have no
  `fold = ALL` related rows. That is why related results cover 159 drugs.
* **The `hit` column** in `target_recovery.csv` is `True`/`False` on per-fold
  rows and a fraction of folds (0–1) on `fold = ALL` rows; read it with
  `pd.to_numeric(..., errors="coerce")`.
* **Not included:** `rankings_top50.csv` (the top-50 gene list for every drug,
  fold and ranking, 80 MB). Regenerate it with `run_rankings.sbatch`, which
  takes about 5 minutes on Sol.
