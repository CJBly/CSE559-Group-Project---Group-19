from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ALPHAS, DEFAULT_DATA, RESULTS, load_prepared


def tune_alpha(X, y, seed):
    inner = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_rmse = {alpha: [] for alpha in ALPHAS}
    for train_idx, valid_idx in inner.split(X):
        scaler = StandardScaler().fit(X[train_idx])
        X_train = scaler.transform(X[train_idx])
        X_valid = scaler.transform(X[valid_idx])
        y_train = y[train_idx]
        y_mean = y_train.mean()

        # One eigendecomposition evaluates all Ridge penalties for this split.
        gram = X_train @ X_train.T
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues, 0)
        validation_projection = (X_valid @ X_train.T) @ eigenvectors
        response_projection = eigenvectors.T @ (y_train - y_mean)
        for alpha in ALPHAS:
            prediction = y_mean + validation_projection @ (
                response_projection / (eigenvalues + alpha)
            )
            fold_rmse[alpha].append(
                np.sqrt(mean_squared_error(y[valid_idx], prediction))
            )
    return float(min(ALPHAS, key=lambda alpha: np.mean(fold_rmse[alpha])))


def main():
    parser = argparse.ArgumentParser(description="Evaluate a nested-CV Ridge regressor per drug.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--drug-id", action="append", help="Limit evaluation to one or more drug IDs.")
    parser.add_argument("--max-drugs", type=int, help="Optional limit for a pilot run.")
    args = parser.parse_args()

    data = load_prepared(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    hyperparameter_rows = []
    metric_rows = []
    assignment_rows = []

    selected = list(range(len(data["drug_ids"])))
    if args.drug_id:
        wanted = set(args.drug_id)
        selected = [idx for idx in selected if data["drug_ids"][idx] in wanted]
        missing = wanted - set(data["drug_ids"][selected])
        if missing:
            parser.error(f"Drug IDs not present in prepared data: {sorted(missing)}")
    if args.max_drugs:
        selected = selected[:args.max_drugs]

    for drug_idx in selected:
        drug_id = data["drug_ids"][drug_idx]
        drug_name = data["drug_names"][drug_idx]
        mask = data["drug_index"] == drug_idx
        sample_idx = data["sample_index"][mask]
        y = data["y"][mask]
        X = data["X"][sample_idx]
        splitter = KFold(n_splits=5, shuffle=True, random_state=args.seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
            for idx in test_idx:
                assignment_rows.append({
                    "drug_id": drug_id,
                    "drug_name": drug_name,
                    "model_id": data["model_ids"][sample_idx[idx]],
                    "fold": fold,
                })
            y_train, y_test = y[train_idx], y[test_idx]
            alpha = tune_alpha(X[train_idx], y_train, args.seed + fold)
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", tol=1e-6))
            model.fit(X[train_idx], y_train)
            predicted = model.predict(X[test_idx])
            correlation = (
                spearmanr(y_test, predicted).statistic
                if np.ptp(y_test) > 0 and np.ptp(predicted) > 0
                else np.nan
            )
            metric_rows.append({
                "drug_id": drug_id,
                "drug_name": drug_name,
                "method": "Ridge",
                "fold": fold,
                "n_test": len(test_idx),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                "r2": float(r2_score(y_test, predicted)),
                "spearman": float(correlation) if np.isfinite(correlation) else np.nan,
            })
            hyperparameter_rows.append({
                "drug_id": drug_id,
                "drug_name": drug_name,
                "seed": args.seed,
                "fold": fold,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "ridge_alpha": alpha,
            })

    fold_metrics = pd.DataFrame(metric_rows)
    metrics = (
        fold_metrics.groupby(["drug_id", "drug_name", "method"], as_index=False)
        .agg(
            n=("n_test", "sum"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
            spearman=("spearman", "mean"),
        )
    )
    metrics.to_csv(output_dir / "linear_metrics.csv", index=False)
    pd.DataFrame(hyperparameter_rows).to_csv(output_dir / "fold_hyperparameters.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(output_dir / "linear_fold_metrics.csv", index=False)
    pd.DataFrame(assignment_rows).to_csv(output_dir / "fold_assignments.csv", index=False)
    print(f"Wrote {output_dir / 'linear_metrics.csv'}")
    print(f"Wrote {output_dir / 'fold_hyperparameters.csv'}")
    print(f"Wrote {output_dir / 'linear_fold_metrics.csv'}")
    print(f"Wrote {output_dir / 'fold_assignments.csv'}")


if __name__ == "__main__":
    main()
