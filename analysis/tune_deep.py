"""
Picks the CNN hyperparameters for deep_regressor.py. Each candidate is trained on
the training part of fold 1 for every 30th drug and scored by its early-stopping
validation loss, so the test folds are never used.

Writes deep_tuning.csv (all results) and deep_config.json (the best config).

Usage:
    python analysis/tune_deep.py --workers 8
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from common import DEFAULT_DATA, DEFAULT_HGNC_FILE, RESULTS, load_prepared

CANDIDATES = {
    "avg_base":       {"pool": "avg", "channels": 16, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
    "max_base":       {"pool": "max", "channels": 16, "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-4},
    "max_wd1e-2":     {"pool": "max", "channels": 16, "dropout": 0.5, "lr": 1e-3, "weight_decay": 1e-2},
    "max_slow":       {"pool": "max", "channels": 16, "dropout": 0.5, "lr": 3e-4, "weight_decay": 1e-3},
    "max_small_slow": {"pool": "max", "channels": 8,  "dropout": 0.5, "lr": 3e-4, "weight_decay": 1e-2},
}


def run_one(task):
    name, config, Z, y, seed, drug_id = task
    import torch
    torch.set_num_threads(1)
    from deep_regressor import train_cnn
    _, epochs, val_loss = train_cnn(Z, y, seed, max_epochs=200, patience=20, config=config)
    return {"config": name, "drug_id": drug_id, "best_epoch": epochs, "best_valid_mse": val_loss, **config}


def main():
    parser = argparse.ArgumentParser(description="Pick CNN hyperparameters on training folds only.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--hgnc-file", default=str(DEFAULT_HGNC_FILE))
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--every", type=int, default=30, help="Use every Nth drug.")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    from deep_regressor import chromosome_order
    data = load_prepared(args.data)
    order = chromosome_order(list(data["genes"]), args.hgnc_file)

    tasks = []
    for drug_idx in range(0, len(data["drug_ids"]), args.every):
        mask = data["drug_index"] == drug_idx
        X = data["X"][data["sample_index"][mask]][:, order]
        y = data["y"][mask].astype(np.float64)
        # Training part of fold 1 only
        train_idx, _ = next(KFold(5, shuffle=True, random_state=args.seed).split(X))
        Z = StandardScaler().fit_transform(X[train_idx]).astype(np.float32)
        yt = y[train_idx]
        yz = ((yt - yt.mean()) / yt.std()).astype(np.float32)
        for name, config in CANDIDATES.items():
            tasks.append((name, config, Z, yz, args.seed + 1000 * drug_idx + 1, str(data["drug_ids"][drug_idx])))

    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run_one, tasks))
    table = pd.DataFrame(rows)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "deep_tuning.csv", index=False)
    # Lowest average validation loss across the drugs wins
    summary = table.groupby("config").agg(
        mean_valid_mse=("best_valid_mse", "mean"), median_epoch=("best_epoch", "median"),
    ).sort_values("mean_valid_mse")
    print(summary.round(4).to_string())
    best = summary.index[0]
    (out / "deep_config.json").write_text(json.dumps(CANDIDATES[best], indent=2) + "\n")
    print(f"\nDrugs used: {table['drug_id'].nunique()} | best config: {best}")
    print(f"Wrote {out / 'deep_tuning.csv'} and {out / 'deep_config.json'}")


if __name__ == "__main__":
    main()
