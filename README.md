# CSE559-Group-Project---Group-19

## Documentation

- [Analysis guide](analysis/README.md): pipeline instructions, methods, permutation testing, and output definitions.
- [Midterm results](sol_results/README.md): the committed ASU Sol snapshot, headline findings, figures, tables, and notes for interpreting the results.

## Download the dataset
The expression dataset is stored with Git Large File Storage (Git LFS). Install Git LFS before cloning, then run:

```bash
git lfs install

git clone https://github.com/CJBly/CSE559-Group-Project---Group-19.git

cd CSE559-Group-Project---Group-19

git lfs pull
```

After the pull completes, OmicsExpressionProteinCodingGenesTPMLogp1.csv will be available in the repository root.

## Drug-response analysis
The analysis requires Model.csv, GDSC2_fitted_dose_response_24Jul22.csv, OmicsExpressionProteinCodingGenesTPMLogp1.csv, and lincs_l1000_landmark_genes.txt in the repository root. The expression matrix is provided through Git LFS as described above. From the repository root, run these commands in order:

```bash
python -m pip install -r requirements.txt

python analysis/prepare_data.py

python analysis/dummy_regressor.py --seed 2026

python analysis/linear_regressor.py --seed 2026

python analysis/tune_deep.py --seed 2026

python analysis/deep_regressor.py --seed 2026 --config analysis/results/deep_config.json

python analysis/analyze_rankings.py --seed 2026 --permutations 1000 --shap-scores analysis/results/shap_scores.npz

python analysis/make_results.py
```

These steps generate the per-drug prediction table (dummy, Ridge, 1D CNN), target-recovery and method-agreement figures (Direct measurement, Ridge, CNN SHAP), and detailed CSV outputs in analysis/results/. The CNN step trains 895 small networks and computes SHAP values for each, which takes many hours on one core; run it on Sol with run_deep.sbatch instead (see below). The 1,000-permutation ranking analysis runs one drug at a time and takes roughly 40 minutes to 3 hours on a single core, depending on the machine; on ASU Sol, use the Slurm scripts below instead, which run drugs in parallel and finish in about 5 minutes. Use --permutations 0 for an exact hypergeometric chance rate without permutation p-values.

hgnc_complete_set.json (used for related-gene hits) is already in the repository via Git LFS. Only re-download it if you deliberately want a newer HGNC release, because that changes the related-gene groups:

```bash
curl -L "https://storage.googleapis.com/public-download-files/hgnc/json/json/hgnc_complete_set.json" -o hgnc_complete_set.json
```

To clear generated results and Python cache files before a fresh run, use python analysis/clear_results.py; preview first with python analysis/clear_results.py --dry-run.

To draw the prediction charts (Ridge vs dummy per drug), run python analysis/make_prediction_charts.py analysis/results analysis/results/charts.

See [analysis/README.md](analysis/README.md) for analysis methodology and output details. The results used in the midterm report are committed in [sol_results/](sol_results/), with the prediction charts in [sol_results/charts/](sol_results/charts/); see [sol_results/README.md](sol_results/README.md) for what each file contains.

## Running on ASU Sol
The repository includes three Slurm scripts that run the whole pipeline on Sol. Run them in this order:

| Script | Runs | Requests | Typical run time |
|---|---|---|---|
| run_regressors.sbatch | dummy_regressor.py, linear_regressor.py | 8 CPUs, 16 GB, 30 min | ~2 min |
| run_deep.sbatch | tune_deep.py, then deep_regressor.py (1D CNN + SHAP), one drug per CPU | 32 CPUs, 64 GB, 4 h | ~30–60 min (estimate) |
| run_rankings.sbatch | analyze_rankings.py (1,000 permutations; adds SHAP if shap_scores.npz exists), make_results.py | 32 CPUs, 64 GB, 4 h | ~5 min |

No GPU is needed; everything runs on CPU, including the CNN (the networks are small, and running many drugs in parallel is faster than queueing for a GPU).

### 1. One-time setup
Log in to Sol, then clone the repository into your scratch space and fetch the Git LFS files. If git lfs is not found, run module avail git to find a Git LFS module and load it first.

```bash
cd /scratch/$USER

git lfs install

git clone https://github.com/CJBly/CSE559-Group-Project---Group-19.git

cd CSE559-Group-Project---Group-19

git lfs pull
```

Create the Python environment with mamba. The Slurm scripts look for it at /scratch/$USER/envs/559_project, so use exactly this path:

```bash
module load mamba/latest

mamba create -p /scratch/$USER/envs/559_project python=3.11 -y

source activate /scratch/$USER/envs/559_project

python -m pip install torch --index-url https://download.pytorch.org/whl/cpu

python -m pip install -r requirements.txt

python -c "import numpy, pandas, sklearn, scipy, matplotlib, torch, shap; print('ok')"
```

The last line should print ok. Installing the CPU build of PyTorch first avoids downloading the much larger GPU build. If you created the environment before the CNN was added, run just the two pip install lines to add torch and shap. In later sessions, activate the environment again with module load mamba/latest and source activate /scratch/$USER/envs/559_project.

Prepare the dataset once. It takes a few seconds, so it can run on the login node:

```bash
python analysis/prepare_data.py
```

### 2. Submit the jobs
From the repository root, create the log folder (Slurm cannot start a job if it is missing), then submit the regressors:

```bash
mkdir -p logs

sbatch run_regressors.sbatch
```

sbatch prints the job ID, for example Submitted batch job 2099596. Then submit the CNN job, and when it has finished, the rankings job:

```bash
sbatch run_deep.sbatch

sbatch run_rankings.sbatch
```

To submit all three at once, make each job wait for the previous one to succeed. The rankings job reuses the Ridge alphas from the regressors and adds SHAP as a third ranking method from the CNN job's shap_scores.npz:

```bash
jid1=$(sbatch --parsable run_regressors.sbatch)

jid2=$(sbatch --parsable --dependency=afterok:$jid1 run_deep.sbatch)

sbatch --dependency=afterok:$jid2 run_rankings.sbatch
```

run_deep.sbatch first chooses the CNN hyperparameters with tune_deep.py, using validation loss on training folds only (never the test folds), and logs the chosen settings. Try it on a few drugs first with sbatch --export=ALL,LIMIT=4 run_deep.sbatch (written to analysis/results_pilot/); the log shows how long each drug takes.

Optional settings can be passed without editing the scripts:

```bash
sbatch --export=ALL,SEED=7 run_regressors.sbatch           # different seed (use the same seed for both jobs)

sbatch --export=ALL,LIMIT=8 run_rankings.sbatch            # quick pilot on 8 drugs, written to analysis/results_pilot/

sbatch --export=ALL,PERMUTATIONS=100 run_rankings.sbatch   # fewer permutations

sbatch --export=ALL,CONDA_ENV=/path/to/env run_rankings.sbatch   # environment in a different location
```

### 3. Monitor progress
```bash
squeue -u $USER                          # your jobs: PD = waiting, R = running; gone = finished

tail -f logs/regressors-<jobid>.out      # follow a log live (Ctrl+C stops watching, not the job)

tail -f logs/deep-<jobid>.out

tail -f logs/rankings-<jobid>.out

grep -c "done   drug" logs/deep-<jobid>.out       # CNN progress, out of 179 drugs

grep -c "done   drug" logs/rankings-<jobid>.out   # rankings progress, out of 179 drugs

sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed   # final status

scancel <jobid>                          # cancel a job
```

A job has succeeded when sacct shows COMPLETED with exit code 0:0 and the log ends with Done (...) followed by a list of output files. The linear regressor prints nothing until it finishes, so its log pauses at == linear_regressor.py for a minute or two.

### 4. Get the results
Outputs are written to analysis/results/ on Sol. That folder is ignored by git. To copy the main outputs to your own computer, run this on your computer (replace <asurite> with your ASU username):

```bash
scp <asurite>@login.sol.rc.asu.edu:/scratch/<asurite>/CSE559-Group-Project---Group-19/analysis/results/{prediction_table.csv,recovery_summary.csv,target_recovery.png,method_agreement.png,deep_metrics.csv,deep_config.json} .
```

To draw the prediction charts on Sol, including the CNN vs Ridge chart, run python analysis/make_prediction_charts.py analysis/results analysis/results/charts (seconds; fine on the login node) and copy analysis/results/charts/ the same way.

Sol's /scratch is not backed up and old files may be purged, so copy off anything you need to keep.

### Troubleshooting

- The job disappears from squeue within seconds. Read its log: cat logs/<name>-<jobid>.out. If there is no log at all, the logs/ folder was missing; run mkdir -p logs and resubmit.
- ERROR: no Python found in conda env. The environment is not at /scratch/$USER/envs/559_project. Find it with find /scratch/$USER -maxdepth 5 -type d -name conda-meta, then pass its folder with --export=ALL,CONDA_ENV=/path/to/env.
- ModuleNotFoundError: No module named 'numpy'. The packages are not installed in the environment. Run /scratch/$USER/envs/559_project/bin/python -m pip install -r requirements.txt.
- ERROR: torch/shap not installed. Run the two pip install lines from step 1 with the environment active.
- ERROR: missing analysis/results/prepared_data.npz. Run python analysis/prepare_data.py first.
- The rankings log says No analysis/results/shap_scores.npz. The CNN job had not finished (or failed) when the rankings job started, so SHAP was left out. Check the deep-<jobid> log, then resubmit run_rankings.sbatch.
- Do not run analyze_rankings.py, tune_deep.py or deep_regressor.py directly on the login node. They are CPU-heavy; use the Slurm scripts. prepare_data.py and make_results.py take seconds and are fine on the login node.
