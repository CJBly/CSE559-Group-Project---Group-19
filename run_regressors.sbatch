#!/bin/bash
# Run the dummy and Ridge regressors on Sol.
#
# Usage (from the repository root, after prepare_data.py has been run):
#   mkdir -p logs
#   sbatch run_regressors.sbatch
#
# Override the seed or venv without editing this file:
#   sbatch --export=ALL,SEED=7 run_regressors.sbatch
#   sbatch --export=ALL,VENV=/path/to/venv run_regressors.sbatch

#SBATCH --job-name=regressors
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.out

set -euo pipefail

SEED="${SEED:-2026}"
cd "$SLURM_SUBMIT_DIR"

# --- Python environment ------------------------------------------------------
# Default: the mamba/conda environment at /scratch/bjhaj/envs/559_project
# (override with CONDA_ENV=name-or-path). If VENV=/path/to/venv is given, or a
# venv folder exists in the repo, use that instead.
CONDA_ENV="${CONDA_ENV:-/scratch/bjhaj/envs/559_project}"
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
    module load mamba/latest
    # conda's activate scripts reference unset variables, so relax `set -u` briefly
    set +u
    source activate "$CONDA_ENV" || {
        echo "ERROR: could not activate conda env '$CONDA_ENV'; check 'conda env list'" >&2
        exit 1
    }
    set -u
fi

# --- Threads -----------------------------------------------------------------
# Match numpy/BLAS threads to the cores Slurm allocated, to avoid oversubscription.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

# --- Pre-flight checks -------------------------------------------------------
for f in analysis/common.py analysis/dummy_regressor.py analysis/linear_regressor.py \
         analysis/results/prepared_data.npz; do
    if [[ ! -f "$f" ]]; then
        echo "ERROR: missing $f (run prepare_data.py / copy the scripts first)" >&2
        exit 1
    fi
done

echo "Job $SLURM_JOB_ID on $(hostname) | ${SLURM_CPUS_PER_TASK} CPUs | seed ${SEED}"
echo "Python: $(command -v python) ($(python --version 2>&1))"
python -c "import numpy, pandas, sklearn, scipy; print('numpy', numpy.__version__, '| sklearn', sklearn.__version__)"
echo

# --- Run ---------------------------------------------------------------------
echo "== dummy_regressor.py  ($(date '+%F %T'))"
time python analysis/dummy_regressor.py --seed "$SEED"
echo

echo "== linear_regressor.py ($(date '+%F %T'))"
time python analysis/linear_regressor.py --seed "$SEED"
echo

echo "Done ($(date '+%F %T')). Outputs in analysis/results/:"
ls -lh analysis/results/
