# Drug-response evaluation

The scripts use the repository's DepMap expression matrix, `Model.csv`, and
GDSC2 dose-response data. Install dependencies from the repository root, then
run the scripts in order:

```bash
python -m pip install -r requirements.txt
python analysis/prepare_data.py
python analysis/dummy_regressor.py
python analysis/linear_regressor.py
curl -L "https://storage.googleapis.com/public-download-files/hgnc/json/json/hgnc_complete_set.json" -o hgnc_complete_set.json
python analysis/analyze_rankings.py --permutations 1000
python analysis/make_results.py
```

`prepare_data.py` creates the shared prepared dataset. After preprocessing,
the dummy and linear regressor scripts can be run independently; each writes
its own metrics and does not overwrite the other regressor's results. Pass the
same `--seed` to both scripts to use matching cross-validation folds.

By default, preparation uses the fixed LINCS L1000 landmark list and adds any
mapped drug-target genes that are present in the expression matrix. The same
resulting panel is used for both prediction methods and all ranking methods.
Use `--panel full` to use all measured protein-coding genes. Only expression
columns are used to form the panel; no feature selection uses responses or
held-out cells.

Preparation matches numeric COSMIC IDs through `Model.csv`, filters drugs to
at least 300 matched cell lines, and averages repeated LN_IC50 measurements
for each drug-ID / DepMap-model pair. Of the 279 drugs meeting the cell-line
threshold in these files, 179 have gene-mappable targets and are selected by
default; `drug_candidates.csv` lists the selected drugs, counts, and mapped
targets. Add `--include-unmapped-targets` to retain all 279. The threshold is
configurable with `--min-cell-lines`.

## Outputs

Files are written to the ignored `analysis/results/` directory:

* `prepared_data.npz`, `data_summary.json`, and `drug_candidates.csv`
* `dummy_metrics.csv` and `dummy_fold_metrics.csv`: mean and fold-level
  held-out metrics from `dummy_regressor.py`. Its constant prediction within
  each fold gives undefined Spearman; its fold-averaged R² should be near zero.
* `linear_metrics.csv` and `linear_fold_metrics.csv`: mean and fold-level
  held-out metrics from `linear_regressor.py`.
* `dummy_fold_assignments.csv` and `fold_assignments.csv`: deterministic outer
  folds used by the dummy and linear scripts, respectively.
* `fold_hyperparameters.csv`: Ridge alpha selected using only each outer
  training fold (five-fold inner CV).
* `fold_metrics.csv`: the same metrics separately for each held-out fold.
* `rankings_top50.csv`: top 50 genes by training-only direct contrast and
  Ridge coefficient, per outer fold. Direct contrast uses sensitive-minus-
  resistant mean expression for 5%, 10%, ..., 50% tails; positive and negative
  ends are reported separately.
* `target_recovery.csv`: fold-level and across-fold top-10/25/50 exact and
  related-family recovery, best target rank, target-set sizes, permutation
  chance hit rate, a one-sided empirical permutation p-value, and the HGNC
  gene-group labels and source-file SHA-256 used for related hits.
* `method_agreement.csv`: pairwise comparisons of every direct-measurement
  tail/direction ranking and the Ridge positive/negative ranking, per drug
  and outer fold. It reports Jaccard overlap at k=10/25/50 and Spearman
  correlation across the full measured-gene panel.
* `prediction_table.csv`: one row for every selected drug with dummy, linear
  (Ridge), and deep-model RMSE/R²/Spearman columns. Deep-model values remain
  blank until that model is implemented.
* `target_recovery.png`: exact-target recovery at k=10/25/50 for direct
  measurement and Ridge, with the permutation chance level shown for each.
* `method_agreement.png`: mean pairwise ranking Jaccard overlap at k=10/25/50.

Run `make_results.py` after both regressors and `analyze_rankings.py`. It checks
that prediction, recovery, and agreement results cover every drug in
`drug_candidates.csv`; rerun the analysis scripts without `--max-drugs` or
`--drug-id` if a coverage check fails. Target misses remain in the recovery
results as `hit=False`. If a selected drug has no rankable target genes, its
hit and chance values are left blank rather than treating missing ground truth
as a target miss.

To clear generated files from `analysis/results/` and compiled Python files
from `analysis/__pycache__/`, run `python analysis/clear_results.py`. This
removes known analysis outputs, including the prepared dataset; rerun
`prepare_data.py` before analysis. Use
`python analysis/clear_results.py --dry-run` to preview the files first.

Ranking permutations shuffle response labels within each outer training fold.
The same shuffled-label replicate index is combined across folds to compare
the observed average hit rate against the null average hit rate. The default
of 1,000 permutations is computationally intensive; use `--drug-id ID` or
`--max-drugs N` for a pilot. Use `--permutations 0` to skip permutation tests
and report the exact hypergeometric chance hit rate; permutation p-values are
blank in this mode.

Target aliases are mapped to current gene symbols in `analysis/common.py`
(including HER2 → ERBB2 and BCL-XL → BCL2L1). Comma-, semicolon-, slash-, and
plus-separated targets are retained as multi-target sets. Related hits are
other approved protein-coding genes sharing an HGNC `gene_group_id` with at
least one target; exact targets are excluded. This rule is fixed independently
of response data. When a target belongs to multiple HGNC groups, related genes
are the union of those groups; group IDs/names and the source-file SHA-256 are
included in the recovery output. HGNC groups are broader than only gene
families, so inspect the reported group labels and related-set sizes when
interpreting recovery. Download the file before running the ranking script,
or pass its location with `--hgnc-file PATH`.

The prediction score “direct measurement” is not a prediction model: it is
the training-only response-tail expression ranking. The predictive comparison
therefore reports the requested mean dummy baseline and nested-CV Ridge; deep
model results are placeholders until that model is implemented.

The available ranking methods here are direct measurement and Ridge; there
are no SHAP or deep-model rankings in this analysis. The pairwise agreement
output can therefore compare Ridge to direct measurement, but cannot support
claims about SHAP similarity or deep-model performance.
