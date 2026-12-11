"""
Trains a small 1D CNN for each drug using the same 5-fold CV as the dummy and
linear regressors, and computes SHAP gene scores on each training fold.

Writes deep_metrics.csv, deep_fold_metrics.csv, deep_fold_assignments.csv,
deep_training_log.csv and shap_scores.npz to the output directory.

Usage:
    python analysis/deep_regressor.py --config analysis/results/deep_config.json
    python analysis/deep_regressor.py --max-drugs 2
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from scipy.stats import spearmanr
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch import nn

from common import DEFAULT_DATA, DEFAULT_HGNC_FILE, RESULTS, load_prepared

N_FOLDS = 5
VALID_FRACTION = 0.15
BATCH_SIZE = 64
# Defaults only
CONFIG = {"channels": 16, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4, "pool": "max"}
SHAP_BACKGROUND = 100
SHAP_SAMPLES = 50

CHROMOSOME_RANK = {**{str(i): i for i in range(1, 23)}, "X": 23, "Y": 24}


def location_key(location):
    # Turn an HGNC band like into a sortable key
    match = re.match(r"^(\d{1,2}|X|Y)([pq])(\d+(?:\.\d+)?)?", str(location or ""))
    if not match:
        return None
    chrom, arm, band = match.groups()
    band = float(band) if band else 0.0
    return (CHROMOSOME_RANK[chrom], 0 if arm == "p" else 1, -band if arm == "p" else band)


def chromosome_order(genes, hgnc_path):
    # Order genes by chromosome position so the convolution sees nearby genes together
    with Path(hgnc_path).open(encoding="utf-8") as file:
        docs = json.load(file)["response"]["docs"]
    locations = {doc.get("symbol"): doc.get("location") for doc in docs}
    keys = [location_key(locations.get(gene)) for gene in genes]
    located = sorted((k, g, i) for i, (k, g) in enumerate(zip(keys, genes)) if k is not None)
    unlocated = sorted((g, i) for i, (k, g) in enumerate(zip(keys, genes)) if k is None)
    return np.array([i for _, _, i in located] + [i for _, i in unlocated])


class GeneCNN(nn.Module):
    def __init__(self, n_genes, channels=16, dropout=0.3, pool="max"):
        super().__init__()
        c1, c2 = channels, 2 * channels
        second_pool = nn.MaxPool1d(4) if pool == "max" else nn.AdaptiveAvgPool1d(16)
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, kernel_size=9, padding=4), nn.ReLU(), nn.MaxPool1d(4),
            nn.Conv1d(c1, c2, kernel_size=9, padding=4), nn.ReLU(), second_pool,
        )
        length = (n_genes // 4) // 4 if pool == "max" else 16
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(c2 * length, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.head(self.features(x.unsqueeze(1)))


def train_cnn(X, y, seed, max_epochs, patience, config=None):
    config = {**CONFIG, **(config or {})}
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_valid = max(1, int(round(VALID_FRACTION * len(X))))
    valid, train = order[:n_valid], order[n_valid:]
    X_tr, y_tr = torch.tensor(X[train]), torch.tensor(y[train]).unsqueeze(1)
    X_va, y_va = torch.tensor(X[valid]), torch.tensor(y[valid]).unsqueeze(1)

    torch.manual_seed(seed)
    model = GeneCNN(X.shape[1], config["channels"], config["dropout"], config["pool"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    loss_fn = nn.MSELoss()
    generator = torch.Generator().manual_seed(seed)

    best_loss, best_state, best_epoch, waited = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in torch.randperm(len(X_tr), generator=generator).split(BATCH_SIZE):
            optimizer.zero_grad()
            loss_fn(model(X_tr[batch]), y_tr[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(X_va), y_va).item()
        # Keep the best weights and stop once validation loss stops improving
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch, waited = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, best_loss


def shap_gene_scores(model, Z_train, seed):
    rng = np.random.default_rng(seed)
    background = Z_train[rng.choice(len(Z_train), min(SHAP_BACKGROUND, len(Z_train)), replace=False)]
    explainer = shap.GradientExplainer(model, torch.tensor(background))
    values = explainer.shap_values(torch.tensor(Z_train), nsamples=SHAP_SAMPLES, rseed=seed)
    values = np.asarray(values).reshape(len(Z_train), Z_train.shape[1])
    # Weight SHAP by expression so the score has a sign. For a linear model this is
    # coefficient * variance, so negative means higher expression -> lower LN_IC50, like Ridge
    return (values * Z_train).mean(axis=0)


def main():
    parser = argparse.ArgumentParser(description="Evaluate a per-drug 1D CNN and compute SHAP gene scores.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--hgnc-file", default=str(DEFAULT_HGNC_FILE))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--drug-id", action="append", help="Limit evaluation to one or more drug IDs.")
    parser.add_argument("--max-drugs", type=int, help="Optional limit for a pilot run.")
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--threads", type=int, default=1, help="torch threads (default 1).")
    parser.add_argument("--config", help="JSON of hyperparameters from tune_deep.py (default: CONFIG).")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    config = {**CONFIG, **(json.loads(Path(args.config).read_text()) if args.config else {})}
    print(f"CNN config: {config}", flush=True)

    data = load_prepared(args.data)
    genes = list(data["genes"])
    gene_order = chromosome_order(genes, args.hgnc_file)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = list(range(len(data["drug_ids"])))
    if args.drug_id:
        wanted = set(args.drug_id)
        selected = [idx for idx in selected if data["drug_ids"][idx] in wanted]
        missing = wanted - set(data["drug_ids"][selected])
        if missing:
            parser.error(f"Drug IDs not present in prepared data: {sorted(missing)}")
    if args.max_drugs:
        selected = selected[:args.max_drugs]

    metric_rows, assignment_rows, log_rows, shap_scores = [], [], [], {}
    for drug_idx in selected:
        start = time.time()
        drug_id = data["drug_ids"][drug_idx]
        drug_name = data["drug_names"][drug_idx]
        mask = data["drug_index"] == drug_idx
        sample_idx = data["sample_index"][mask]
        y = data["y"][mask].astype(np.float64)
        X = data["X"][sample_idx][:, gene_order]
        drug_shap = np.zeros((N_FOLDS, len(genes)))

        # Same splitter and seed as the other regressors, so the folds match
        splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=args.seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
            for idx in test_idx:
                assignment_rows.append({
                    "drug_id": drug_id, "drug_name": drug_name,
                    "model_id": data["model_ids"][sample_idx[idx]], "fold": fold,
                })
            fold_seed = args.seed + 1000 * drug_idx + fold
            # Scale X and y with training-fold statistics only
            scaler = StandardScaler().fit(X[train_idx])
            Z_train = scaler.transform(X[train_idx]).astype(np.float32)
            Z_test = scaler.transform(X[test_idx]).astype(np.float32)
            y_mean, y_sd = y[train_idx].mean(), y[train_idx].std()
            y_train = ((y[train_idx] - y_mean) / y_sd).astype(np.float32)

            model, epochs, val_loss = train_cnn(
                Z_train, y_train, fold_seed, args.max_epochs, args.patience, config
            )
            with torch.no_grad():
                predicted = model(torch.tensor(Z_test)).numpy().ravel() * y_sd + y_mean
            y_test = y[test_idx]
            correlation = (
                spearmanr(y_test, predicted).statistic
                if np.ptp(y_test) > 0 and np.ptp(predicted) > 0
                else np.nan
            )
            metric_rows.append({
                "drug_id": drug_id, "drug_name": drug_name, "method": "CNN", "fold": fold,
                "n_test": len(test_idx),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                "r2": float(r2_score(y_test, predicted)),
                "spearman": float(correlation) if np.isfinite(correlation) else np.nan,
            })
            log_rows.append({
                "drug_id": drug_id, "drug_name": drug_name, "seed": args.seed, "fold": fold,
                "n_train": len(train_idx), "n_test": len(test_idx),
                "best_epoch": epochs, "best_valid_mse": val_loss, "config": json.dumps(config),
            })

            # Put the scores back in the original gene order so they line up with prepared_data
            drug_shap[fold - 1, gene_order] = shap_gene_scores(model, Z_train, fold_seed)

        shap_scores[str(drug_id)] = drug_shap
        print(f"Finished {drug_name} ({drug_id}) in {time.time() - start:.0f}s", flush=True)

    fold_metrics = pd.DataFrame(metric_rows)
    metrics = (
        fold_metrics.groupby(["drug_id", "drug_name", "method"], as_index=False)
        .agg(n=("n_test", "sum"), rmse=("rmse", "mean"), r2=("r2", "mean"), spearman=("spearman", "mean"))
    )
    outputs = {
        "deep_metrics.csv": metrics,
        "deep_fold_metrics.csv": fold_metrics,
        "deep_fold_assignments.csv": pd.DataFrame(assignment_rows),
        "deep_training_log.csv": pd.DataFrame(log_rows),
    }
    for name, table in outputs.items():
        table.to_csv(output_dir / name, index=False)
        print(f"Wrote {output_dir / name}")
    np.savez_compressed(output_dir / "shap_scores.npz", **shap_scores)
    print(f"Wrote {output_dir / 'shap_scores.npz'}")


if __name__ == "__main__":
    main()
