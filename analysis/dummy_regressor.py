from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

from common import DEFAULT_DATA, RESULTS, load_prepared


def main():
    parser = argparse.ArgumentParser(description="Evaluate a mean dummy regressor per drug.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--drug-id", action="append", help="Limit evaluation to one or more drug IDs.")
    parser.add_argument("--max-drugs", type=int, help="Optional limit for a pilot run.")
    args = parser.parse_args()

    data = load_prepared(args.data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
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
        splitter = KFold(n_splits=5, shuffle=True, random_state=args.seed)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(y), start=1):
            for idx in test_idx:
                assignment_rows.append({
                    "drug_id": drug_id,
                    "drug_name": drug_name,
                    "model_id": data["model_ids"][sample_idx[idx]],
                    "fold": fold,
                })
            y_train, y_test = y[train_idx], y[test_idx]
            predicted = np.full(len(test_idx), y_train.mean())
            metric_rows.append({
                "drug_id": drug_id,
                "drug_name": drug_name,
                "method": "DummyMean",
                "fold": fold,
                "n_test": len(test_idx),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
                "r2": float(r2_score(y_test, predicted)),
                "spearman": np.nan,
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
    metrics.to_csv(output_dir / "dummy_metrics.csv", index=False)
    fold_metrics.to_csv(output_dir / "dummy_fold_metrics.csv", index=False)
    pd.DataFrame(assignment_rows).to_csv(output_dir / "dummy_fold_assignments.csv", index=False)
    print(f"Wrote {output_dir / 'dummy_metrics.csv'}")
    print(f"Wrote {output_dir / 'dummy_fold_metrics.csv'}")
    print(f"Wrote {output_dir / 'dummy_fold_assignments.csv'}")


if __name__ == "__main__":
    main()
