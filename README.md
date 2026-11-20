# CSE559-Group-Project---Group-19

## Download the dataset

The expression dataset is stored with Git Large File Storage (Git LFS). Install Git LFS before cloning, then run:

```bash
git lfs install
git clone https://github.com/CJBly/CSE559-Group-Project---Group-19.git
cd CSE559-Group-Project---Group-19
git lfs pull
```

After the pull completes, `OmicsExpressionProteinCodingGenesTPMLogp1.csv` will be available in the repository root.

## Drug-response analysis

The analysis requires `Model.csv`, `GDSC2_fitted_dose_response_24Jul22.csv`,
`OmicsExpressionProteinCodingGenesTPMLogp1.csv`, and
`lincs_l1000_landmark_genes.txt` in the repository root. The expression matrix
is provided through Git LFS as described above. From the repository root, run
these commands in order:

```bash
python -m pip install -r requirements.txt
python analysis/prepare_data.py
python analysis/dummy_regressor.py --seed 2026
python analysis/linear_regressor.py --seed 2026
curl -L "https://storage.googleapis.com/public-download-files/hgnc/json/json/hgnc_complete_set.json" -o hgnc_complete_set.json
python analysis/analyze_rankings.py --seed 2026 --permutations 1000
python analysis/make_results.py
```

These steps generate the per-drug prediction table, target-recovery and
method-agreement figures, and detailed CSV outputs in `analysis/results/`.
The 1,000-permutation ranking analysis can take a while; use
`--permutations 0` for an exact hypergeometric chance rate without permutation
p-values.

To clear generated results and Python cache files before a fresh run, use `python analysis/clear_results.py`; preview first
with `python analysis/clear_results.py --dry-run`.

See [analysis/README.md](analysis/README.md) for analysis methodology and
output details.