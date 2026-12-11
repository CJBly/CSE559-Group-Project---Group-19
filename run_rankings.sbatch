#!/bin/bash
# Run analyze_rankings.py (with permutations) and make_results.py on Sol.
#
# analyze_rankings.py does not speed up with more threads (measured: one drug
# takes the same time on 1 or 8 threads), so this job runs one single-threaded
# process PER DRUG, many at once, then merges the per-drug outputs and builds
# the table and figures.
#
# Prerequisites (run first): prepare_data.py, dummy_regressor.py and
# linear_regressor.py with the same --seed, so the Ridge alphas are reused.
#
# Usage (from the repository root):
#   mkdir -p logs
#   sbatch run_rankings.sbatch
#
# Options (no editing needed):
#   sbatch --export=ALL,SEED=2026,PERMUTATIONS=1000 run_rankings.sbatch
#   sbatch --export=ALL,LIMIT=8 run_rankings.sbatch    # pilot: first 8 drugs only,
#                                                     # writes to analysis/results_pilot
#   sbatch --cpus-per-task=64 --mem=128G run_rankings.sbatch   # more parallel workers

#SBATCH --job-name=rankings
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
PERMUTATIONS="${PERMUTATIONS:-1000}"
LIMIT="${LIMIT:-0}"
cd "$SLURM_SUBMIT_DIR"

# Default: /scratch/$USER/envs/559_project (override with CONDA_ENV=name-or-path)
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

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
WORKERS="$SLURM_CPUS_PER_TASK"

RESULTS="analysis/results"
if [[ "$LIMIT" -gt 0 ]]; then
    OUT="analysis/results_pilot"      # never mix a pilot into the real results
else
    OUT="$RESULTS"
fi
SHARDS="$OUT/rankings_shards_${SLURM_JOB_ID}"
mkdir -p "$SHARDS"

for f in analysis/common.py analysis/analyze_rankings.py analysis/make_results.py \
         analysis/linear_regressor.py hgnc_complete_set.json \
         "$RESULTS/prepared_data.npz" "$RESULTS/drug_candidates.csv" \
         "$RESULTS/dummy_metrics.csv" "$RESULTS/linear_metrics.csv"; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing $f (run the earlier pipeline steps first)" >&2
        exit 1
    fi
done
if [[ -f "$RESULTS/fold_hyperparameters.csv" ]] && \
   python - "$RESULTS/fold_hyperparameters.csv" "$SEED" <<'EOF'
import sys, pandas as pd
seeds = pd.read_csv(sys.argv[1])["seed"].dropna().unique()
sys.exit(0 if len(seeds) == 1 and int(seeds[0]) == int(sys.argv[2]) else 1)
EOF
then
    echo "Reusing Ridge alphas from fold_hyperparameters.csv (seed $SEED)"
else
    echo "WARNING: no fold_hyperparameters.csv for seed $SEED; alphas will be re-tuned (slower)"
fi

# Drug IDs in the prepared-data order (the order analyze_rankings.py uses)
DRUG_LIST="$SHARDS/drug_ids.txt"
python - "$RESULTS/prepared_data.npz" > "$DRUG_LIST" <<'EOF'
import sys, numpy as np
print("\n".join(np.load(sys.argv[1])["drug_ids"].astype(str)))
EOF
if [[ "$LIMIT" -gt 0 ]]; then
    head -n "$LIMIT" "$DRUG_LIST" > "$DRUG_LIST.tmp" && mv "$DRUG_LIST.tmp" "$DRUG_LIST"
fi
N_DRUGS=$(wc -l < "$DRUG_LIST" | tr -d ' ')

# Include the SHAP rankings if run_deep.sbatch has been run
SHAP_FILE="$RESULTS/shap_scores.npz"
if [[ -f "$SHAP_FILE" ]]; then
    echo "Including SHAP rankings from $SHAP_FILE"
else
    echo "No $SHAP_FILE: ranking Direct + Ridge only (run run_deep.sbatch first to add SHAP)"
    SHAP_FILE=""
fi

echo "Job $SLURM_JOB_ID on $(hostname) | $WORKERS parallel workers x 1 thread"
echo "Seed $SEED | $PERMUTATIONS permutations | $N_DRUGS drugs -> $OUT"
echo "Python: $(command -v python) ($(python --version 2>&1))"
echo

# --- Run: one analyze_rankings.py process per drug, $WORKERS at a time --------
# Each drug's random seed depends on its global index, not on which process
# runs it, so these outputs are identical to a single serial run.
run_one() {
    local drug="$1"
    local dir="$SHARDS/$drug"
    local shap_args=()
    [[ -n "$SHAP_FILE" ]] && shap_args=(--shap-scores "$SHAP_FILE")
    mkdir -p "$dir"
    if python analysis/analyze_rankings.py ${shap_args[@]+"${shap_args[@]}"} \
        --seed "$SEED" --permutations "$PERMUTATIONS" --drug-id "$drug" \
        --data "$RESULTS/prepared_data.npz" \
        --fold-hyperparameters "$RESULTS/fold_hyperparameters.csv" \
        --hgnc-file hgnc_complete_set.json \
        --output-dir "$dir" > "$dir/log.txt" 2>&1; then
        echo "$(date '+%T') done   drug $drug ($(grep -o 'Finished.*' "$dir/log.txt" | sed 's/Finished [0-9]*\/[0-9]*: //'))"
    else
        echo "$(date '+%T') FAILED drug $drug -- see $dir/log.txt" >&2
        return 1
    fi
}
export -f run_one
export SHARDS SEED PERMUTATIONS RESULTS SHAP_FILE

START=$(date +%s)
echo "== analyze_rankings.py ($(date '+%F %T'))"
if ! xargs -P "$WORKERS" -I{} bash -c 'run_one "$@"' _ {} < "$DRUG_LIST"; then
    echo "ERROR: at least one drug failed; per-drug logs are in $SHARDS/<drug_id>/log.txt" >&2
    exit 1
fi
echo "All $N_DRUGS drugs finished in $(( ($(date +%s) - START) / 60 )) min"
echo

# --- Merge per-drug CSVs, in drug order --------------------------------------
echo "== Merging per-drug outputs"
for name in rankings_top50.csv target_recovery.csv method_agreement.csv; do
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

# Every drug must appear in the merged recovery file
python - "$OUT/target_recovery.csv" "$DRUG_LIST" <<'EOF'
import sys, pandas as pd
found = set(pd.read_csv(sys.argv[1], dtype={"drug_id": str}, usecols=["drug_id"])["drug_id"])
wanted = set(open(sys.argv[2]).read().split())
missing = wanted - found
if missing:
    sys.exit(f"ERROR: merged target_recovery.csv is missing drugs: {sorted(missing)}")
print(f"  All {len(wanted)} drugs present in target_recovery.csv")
EOF
echo

# --- make_results.py (full run only; a pilot doesn't cover every drug) --------
if [[ "$LIMIT" -gt 0 ]]; then
    echo "Pilot run (LIMIT=$LIMIT): skipping make_results.py, which needs all drugs."
else
    echo "== make_results.py ($(date '+%F %T'))"
    python analysis/make_results.py --results-dir "$RESULTS"
fi

# Per-drug shards are no longer needed once merged
rm -rf "$SHARDS"

echo
echo "Done ($(date '+%F %T')), total $(( ($(date +%s) - START) / 60 )) min. Outputs in $OUT/:"
ls -lh "$OUT/"
