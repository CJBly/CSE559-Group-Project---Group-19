# Drug-response evaluation
The scripts use the repository's DepMap expression matrix, `Model.csv`, and
GDSC2 dose-response data. Install dependencies from the repository root, then
run the scripts in order:

```bash
python -m pip install -r requirements.txt
python analysis/prepare_data.py
python analysis/dummy_regressor.py
python analysis/linear_regressor.py
python analysis/tune_deep.py
python analysis/deep_regressor.py --config analysis/results/deep_config.json
python analysis/analyze_rankings.py --permutations 1000 --shap-scores analysis/results/shap_scores.npz
python analysis/make_results.py
python analysis/make_prediction_charts.py analysis/results analysis/results/charts
```

On ASU Sol, run the regressors, the CNN and the ranking analysis with the Slurm
scripts instead (`run_regressors.sbatch`, `run_deep.sbatch`, `run_rankings.sbatch`);
see "Running on ASU Sol" in the [root README](../README.md). Without
`--shap-scores`, the rankings cover Direct measurement and Ridge only.

prepare_data.py creates the shared prepared dataset. After preprocessing, the dummy and linear regressor scripts can be run independently; each writes its own metrics and does not overwrite the other regressor's results. Pass the same --seed to both scripts to use matching cross-validation folds.

By default, preparation uses the fixed LINCS L1000 landmark list and adds any mapped drug-target genes that are present in the expression matrix. The same resulting panel is used for both prediction methods and all ranking methods. Use --panel full to use all measured protein-coding genes. Only expression columns are used to form the panel; no feature selection uses responses or held-out cells.

Preparation matches numeric COSMIC IDs through Model.csv, filters drugs to at least 300 matched cell lines, and averages repeated LN_IC50 measurements for each drug-ID / DepMap-model pair. Of the 279 drugs meeting the cell-line threshold in these files, 179 have gene-mappable targets and are selected by default; drug_candidates.csv lists the selected drugs, counts, and mapped targets. Add --include-unmapped-targets to retain all 279. The threshold is configurable with --min-cell-lines.

## Outputs
Files are written to the ignored analysis/results/ directory:

- prepared_data.npz, data_summary.json, and drug_candidates.csv
- dummy_metrics.csv and dummy_fold_metrics.csv: mean and fold-level held-out metrics from dummy_regressor.py. Its constant prediction within each fold gives undefined Spearman; its fold-averaged R² should be near zero.
- linear_metrics.csv and linear_fold_metrics.csv: mean and fold-level held-out metrics from linear_regressor.py.
- dummy_fold_assignments.csv and fold_assignments.csv: deterministic outer folds used by the dummy and linear scripts, respectively.
- fold_hyperparameters.csv: Ridge alpha selected using only each outer training fold (five-fold inner CV).
- deep_tuning.csv and deep_config.json: the CNN configurations tried by tune_deep.py and the one chosen (lowest early-stopping validation loss on the training part of outer fold 1, every 30th drug; no test fold is used).
- deep_metrics.csv and deep_fold_metrics.csv: mean and fold-level held-out metrics from deep_regressor.py (method CNN), on the same outer folds as the dummy and Ridge (deep_fold_assignments.csv). deep_training_log.csv records the epoch kept by early stopping and its validation loss per fold.
- shap_scores.npz: one array per drug (5 folds × genes) of signed SHAP gene scores, computed on each outer training fold.
- rankings_top50.csv: top 50 genes by training-only direct contrast, Ridge coefficient and (if run) CNN SHAP score, per outer fold. Direct contrast uses sensitive-minus-resistant mean expression for 5%, 10%, ..., 50% tails; positive and negative ends are reported separately.
- target_recovery.csv: fold-level and across-fold top-10/25/50 exact and related-family recovery, best target rank, target-set sizes, permutation chance hit rate, a one-sided empirical permutation p-value, and the HGNC gene-group labels and source-file SHA-256 used for related hits.
- method_agreement.csv: pairwise comparisons of every direct-measurement tail/direction ranking, the Ridge positive/negative ranking and (if run) the SHAP positive/negative ranking, per drug and outer fold. It reports Jaccard overlap at k=10/25/50 and Spearman correlation across the full gene panel.
- prediction_table.csv: one row for every selected drug with dummy, linear (Ridge), and deep (CNN) RMSE/R²/Spearman columns. The deep columns are blank if deep_metrics.csv is absent.
- target_recovery.png: two panels, exact target and related gene, showing the mean hit rate at k=10/25/50 for direct measurement, Ridge and CNN SHAP against the chance level for each. Each method is shown in its expected direction, where the target is more highly expressed in sensitive cells: the positive end for direct measurement (sensitive-minus-resistant expression) and the negative end for Ridge and SHAP (both predict LN_IC50, where lower means more sensitive).
- recovery_summary.csv: the numbers behind target_recovery.png: hit rate, chance hit rate and how it was computed (chance_method: permutation or exact), the median best target rank in two forms, number of drugs, and share of results with permutation p < 0.05, per method, target type and k. median_best_rank_best_fold uses each drug's best rank in any of the five folds (optimistic); median_best_rank_typical_fold uses the median over folds.
- method_agreement.png: mean pairwise Jaccard overlap at k=10/25/50 and mean Spearman correlation over all genes, between every ranking setup.

make_prediction_charts.py writes four PNGs to the output folder you give it: Ridge R² per drug against the dummy baseline, Ridge vs dummy RMSE, R² vs Spearman, and R² vs number of cell lines. If deep_metrics.csv is present, a fifth chart compares CNN and Ridge R² per drug.

Run make_results.py after both regressors and analyze_rankings.py. It checks that prediction, recovery, and agreement results cover every drug in drug_candidates.csv; rerun the analysis scripts without --max-drugs or --drug-id if a coverage check fails. Target misses remain in the recovery results as hit=False. If a selected drug has no rankable target genes, its hit and chance values are left blank rather than treating missing ground truth as a target miss.

To clear generated files from analysis/results/ and compiled Python files from analysis/__pycache__/, run python analysis/clear_results.py. This removes known analysis outputs, including the prepared dataset; rerun prepare_data.py before analysis. Use python analysis/clear_results.py --dry-run to preview the files first.

Ranking permutations shuffle response labels within each outer training fold. The same shuffled-label replicate index is combined across folds to compare the observed average hit rate against the null average hit rate. The default of 1,000 permutations is computationally intensive; use --drug-id ID or --max-drugs N for a pilot. Use --permutations 0 to skip permutation tests and report the exact hypergeometric chance hit rate; permutation p-values are blank in this mode.

Target aliases are mapped to current gene symbols in analysis/common.py (including HER2 → ERBB2 and BCL-XL → BCL2L1). Comma-, semicolon-, slash-, and plus-separated targets are retained as multi-target sets. Related hits are other approved protein-coding genes sharing an HGNC gene_group_id with at least one target; exact targets are excluded. This rule is fixed independently of response data. When a target belongs to multiple HGNC groups, related genes are the union of those groups; group IDs/names and the source-file SHA-256 are included in the recovery output. HGNC groups are broader than only gene families, so inspect the reported group labels and related-set sizes when interpreting recovery. hgnc_complete_set.json is included in the repository through Git LFS; pass a different copy with --hgnc-file PATH.

The prediction score "direct measurement" is not a prediction model: it is the training-only response-tail expression ranking. The predictive comparison therefore reports the mean dummy baseline, nested-CV Ridge and the 1D CNN.

## Deep model (1D CNN) and SHAP ranking
deep_regressor.py trains one small 1D CNN per drug and outer fold, on the same five outer folds as the dummy and Ridge. Genes are ordered by HGNC chromosome location so the convolutions see neighbouring genes together; the order never uses responses. Within each outer training fold, expression and LN_IC50 are standardized with training statistics and 15% of the training cells are held out for early stopping. The architecture is two convolution and max-pooling blocks followed by a dense layer. Its hyperparameters are fixed for all drugs and chosen by tune_deep.py from validation loss on training data only; deep_config.json records the choice.

The SHAP ranking uses shap.GradientExplainer on each outer training fold (100 training cells as background, 50 samples). Each gene's score is the mean over training cells of its SHAP value times its standardized expression. For a linear model this equals coefficient × variance, so it follows the Ridge sign convention: negative means higher expression predicts a lower LN_IC50 (more sensitive). This signed score is ranked in both directions, like Ridge, rather than ranking unsigned |SHAP| values, which would give SHAP two chances to hit a target.

SHAP has no permutation null, since that would mean retraining the CNN for every shuffled response. Its chance hit rate is the exact hypergeometric probability of drawing a target among k random genes, and its permutation p-values are blank. recovery_summary.csv records this in chance_method.

Known limitation: common.py maps the GDSC label "IKK-1" to IKBKB, but IKK-1 is IKKα (CHUK). This affects only BMS-345541 (targets IKK-1 and IKK-2, mapped to IKBKB only). It was left unchanged so the 1,058-gene panel and all earlier results stay comparable.
