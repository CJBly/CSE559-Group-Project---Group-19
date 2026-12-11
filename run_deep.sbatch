#!/bin/bash
# Runs the CNN + SHAP step on Sol. It picks the CNN settings with tune_deep.py,
# runs deep_regressor.py on each drug in parallel, then merges the results.
# Run prepare_data.py first.
#
# Usage (from the repository root):
#   mkdir -p logs
#   sbatch run_deep.sbatch
#   sbatch --export=ALL,LIMIT=4 run_deep.sbatch   # test on 4 drugs (goes to analysis/results_pilot)
#
# Afterwards, run_rankings.sbatch adds SHAP to the rankings and figures:
#   sbatch --dependency=afterok:<job id> run_rankings.sbatch

#SBATCH --job-name=deep
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail

SEED="${SEED:-2026}"
LIMIT="${LIMIT:-0}"
cd "$SLURM_SUBMIT_DIR"

# Python environment (same setup as run_regressors.sbatch)
CONDA_ENV="${CONDA_ENV:-/scratch/$USER/envs/559_project}"
if [[ -z "${VENV:-}" ]]; then
    for candidate in .venv venv env; do
        if [[ -f "$candidate/bin/activate" ]]; then VENV="$candidate"; break; fi
    done
fi

if [[ -n "${VENV:-}" ]]; then
    if [[ ! -f "$VENV/bin/activate" ]]; then
        echo "ERROR: no venv at $VENV" >&2
        exit 1
    fi
    source "$VENV/bin/activate"
else
    set +u
    module load mamba/latest
    set -u
    ENV_PREFIX="$CONDA_ENV"
    if [[ ! -d "$ENV_PREFIX" ]]; then
        ENV_PREFIX="$(conda env list | awk -v n="$CONDA_ENV" '$1 == n {print $NF}')"
    fi
    if [[ -z "$ENV_PREFIX" || ! -x "$ENV_PREFIX/bin/python" ]]; then
        echo "ERROR: no Python found in conda env '$CONDA_ENV'" >&2
        exit 1
    fi
    export CONDA_PREFIX="$ENV_PREFIX"
    export PATH="$ENV_PREFIX/bin:$PATH"
    if [[ "$(command -v python)" != "$ENV_PREFIX/bin/python" ]]; then
        echo "ERROR: python resolves to $(command -v python), not $ENV_PREFIX/bin/python" >&2
        exit 1
    fi
fi

# One thread per process; we get speed by running many drugs at once instead
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
WORKERS="$SLURM_CPUS_PER_TASK"

# Pilot runs go to a separate folder so they don't overwrite real results
RESULTS="analysis/results"
if [[ "$LIMIT" -gt 0 ]]; then
    OUT="analysis/results_pilot"
else
    OUT="$RESULTS"
fi
SHARDS="$OUT/deep_shards_${SLURM_JOB_ID}"
mkdir -p "$SHARDS"

# Make sure everything we need is there before starting
for f in analysis/common.py analysis/deep_regressor.py analysis/tune_deep.py \
         hgnc_complete_set.json "$RESULTS/prepared_data.npz"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing $f (run prepare_data.py / git pull first)" >&2
        exit 1
    fi
done
python -c "import torch, shap" 2>/dev/null || {
    echo "ERROR: torch/shap not installed; run: python -m pip install -r requirements.txt" >&2
    exit 1
}

DRUG_LIST="$SHARDS/drug_ids.txt"
python - "$RESULTS/prepared_data.npz" > "$DRUG_LIST" <<'EOF'
import sys, numpy as np
print("\n".join(np.load(sys.argv[1])["drug_ids"].astype(str)))
EOF
if [[ "$LIMIT" -gt 0 ]]; then
    head -n "$LIMIT" "$DRUG_LIST" > "$DRUG_LIST.tmp" && mv "$DRUG_LIST.tmp" "$DRUG_LIST"
fi
N_DRUGS=$(wc -l < "$DRUG_LIST" | tr -d ' ')

echo "Job $SLURM_JOB_ID on $(hostname) | $WORKERS parallel workers x 1 thread"
echo "Seed $SEED | $N_DRUGS drugs -> $OUT"
echo "Python: $(command -v python) ($(python --version 2>&1))"
python -c "import torch, shap; print('torch', torch.__version__, '| shap', shap.__version__)"
echo

START=$(date +%s)

# Step 1: pick the CNN settings
echo "== tune_deep.py ($(date '+%F %T'))"
python analysis/tune_deep.py --seed "$SEED" --workers "$WORKERS" \
    --data "$RESULTS/prepared_data.npz" --hgnc-file hgnc_complete_set.json \
    --output-dir "$OUT" 2>&1 | grep -v -i "warning"
CONFIG="$OUT/deep_config.json"
echo "Chosen config: $(tr -d '\n ' < "$CONFIG")"
echo

# Step 2: train the CNN on each drug, $WORKERS drugs at a time
run_one() {
    local drug="$1"
    local dir="$SHARDS/$drug"
    mkdir -p "$dir"
    if python analysis/deep_regressor.py \
        --seed "$SEED" --drug-id "$drug" --config "$CONFIG" \
        --data "$RESULTS/prepared_data.npz" --hgnc-file hgnc_complete_set.json \
        --output-dir "$dir" > "$dir/log.txt" 2>&1; then
        echo "$(date '+%T') done   drug $drug ($(grep -o 'Finished.*' "$dir/log.txt" | sed 's/Finished //'))"
    else
        echo "$(date '+%T') FAILED drug $drug -- see $dir/log.txt" >&2
        return 1
    fi
}
export -f run_one
export SHARDS SEED RESULTS CONFIG

echo "== deep_regressor.py ($(date '+%F %T'))"
if ! xargs -P "$WORKERS" -I{} bash -c 'run_one "$@"' _ {} < "$DRUG_LIST"; then
    echo "ERROR: at least one drug failed; per-drug logs are in $SHARDS/<drug_id>/log.txt" >&2
    exit 1
fi
echo "All $N_DRUGS drugs finished in $(( ($(date +%s) - START) / 60 )) min"
echo

# Step 3: combine the per-drug files
echo "== Merging per-drug outputs"
for name in deep_metrics.csv deep_fold_metrics.csv deep_fold_assignments.csv deep_training_log.csv; do
    first=$(head -n 1 "$DRUG_LIST")
    head -n 1 "$SHARDS/$first/$name" > "$OUT/$name"
    while read -r drug; do
        if [[ ! -s "$SHARDS/$drug/$name" ]]; then
            echo "ERROR: $SHARDS/$drug/$name is missing or empty" >&2
            exit 1
        fi
        tail -n +2 "$SHARDS/$drug/$name" >> "$OUT/$name"
    done < "$DRUG_LIST"
    echo "  $OUT/$name: $(( $(wc -l < "$OUT/$name") - 1 )) rows"
done

python - "$SHARDS" "$DRUG_LIST" "$OUT/shap_scores.npz" <<'EOF'
import sys, numpy as np
shards, drug_list, output = sys.argv[1:]
drugs = open(drug_list).read().split()
scores = {}
for drug in drugs:
    with np.load(f"{shards}/{drug}/shap_scores.npz") as data:
        scores[drug] = data[drug]
np.savez_compressed(output, **scores)
print(f"  {output}: {len(scores)} drugs, shape {scores[drugs[0]].shape} each")
EOF

# Clean up the per-drug folders
rm -rf "$SHARDS"

echo
echo "Done ($(date '+%F %T')), total $(( ($(date +%s) - START) / 60 )) min. Outputs in $OUT/:"
ls -lh "$OUT/"
