"""
analyze_rankings.py

Question: if genes are ranked by how strongly they relate to a drug's response,
do the drug's known target genes appear near the top of the ranking?

For each drug, using 5-fold cross-validation (training portions only):
  1. Score every gene two ways:
       - DirectMeasurement: mean expression in the lowest-response (sensitive)
         samples minus mean expression in the highest-response (resistant)
         samples, for tails of 5%, 10%, ... 50% of the training set.
       - Ridge: coefficients from a standardized ridge regression.
  2. Rank genes in both directions (positive = highest score first,
     negative = lowest score first).
  3. Target recovery: is any exact target, or any "related" target (other genes
     in the same HGNC gene group), in the top k genes for k in TOP_KS?
  4. Method agreement: Spearman + Jaccard overlap between every pair of rankings.
  5. Chance baseline: shuffle the response values, re-rank, and record how often
     a target lands in the top k by luck (chance_hit_rate, permutation_p).
  6. Combine folds into one "ALL" row per drug / method / direction / k.

Pass --shap-scores to also rank genes by the CNN's SHAP scores. SHAP has no
permutation test, so its chance rate is the exact hypergeometric one.

Inputs  (made by prepare_data.py, linear_regressor.py and the HGNC download):
    results/prepared_data.npz, hgnc_complete_set.json,
    results/fold_hyperparameters.csv (optional: reuses ridge alphas)
Outputs (read later by make_results.py):
    rankings_top50.csv, target_recovery.csv, method_agreement.csv

Usage:
    python analyze_rankings.py --permutations 1000
    python analyze_rankings.py --max-drugs 3 --permutations 100     # pilot run
    python analyze_rankings.py --demo                               # synthetic data
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Shared settings and data plumbing live in common.py / linear_regressor.py.
# (TOP_KS = 10, 25, 50; TAIL_FRACTIONS = 0.05 ... 0.50.)
from common import (
    DEFAULT_DATA,
    DEFAULT_HGNC_FILE,
    RESULTS,
    TAIL_FRACTIONS,
    TOP_KS,
    load_hgnc_gene_groups,
    load_prepared,
    related_group_labels,
    related_targets,
    targets_for,
)

from linear_regressor import tune_alpha

N_FOLDS = 5
TOP_N = 50  # how many top genes to save and to check in the permutation test


# ----------------------------------------------------------------------------
# 1. Scoring: one score per gene
# ----------------------------------------------------------------------------
def direct_scores(X, y, tail_size):
    """Mean expression of the lowest-response samples minus the highest-response."""
    order = np.argsort(y)
    sensitive = X[order[:tail_size]].mean(axis=0)
    resistant = X[order[-tail_size:]].mean(axis=0)
    return sensitive - resistant


def fit_ridge(X, y, alpha):
    """Standardize X, fit ridge. Returns (scaler, coefficients)."""
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", tol=1e-6))
    pipe.fit(X, y)
    return pipe.named_steps["standardscaler"], pipe.named_steps["ridge"].coef_


# ----------------------------------------------------------------------------
# 2. Ranking and hit checks
# ----------------------------------------------------------------------------
def rank_genes(scores, direction):
    """Gene indices, best first. positive = highest score first."""
    return np.argsort(-scores if direction == "positive" else scores)


def top_order(scores, direction, n):
    """Just the best n genes (faster than sorting everything). Used in the null."""
    ranked = -scores if direction == "positive" else scores
    candidates = np.argpartition(ranked, n - 1)[:n]
    return candidates[np.argsort(ranked[candidates])]


def hit(order, target_idx, k):
    """True if any target gene is in the top k. NaN if the drug has no rankable targets."""
    if not target_idx:
        return np.nan
    return bool(target_idx & set(order[:k].tolist()))


def best_target_rank(order, target_idx):
    """Best (smallest) 1-based rank among the target genes, NaN if none."""
    if not target_idx:
        return np.nan
    rank_of = {gene: rank for rank, gene in enumerate(order, start=1)}
    return min(rank_of[g] for g in target_idx)


def ranking_setups(n_train, include_shap=False):
    """Every (method, direction, tail_fraction, tail_size) combination to try."""
    setups = []
    for frac in TAIL_FRACTIONS:
        tail_size = max(1, int(np.ceil(frac * n_train)))
        for direction in ("positive", "negative"):
            setups.append(("DirectMeasurement", direction, float(frac), tail_size))
    for direction in ("positive", "negative"):
        setups.append(("Ridge", direction, None, None))
    if include_shap:
        for direction in ("positive", "negative"):
            setups.append(("SHAP", direction, None, None))
    return setups


def build_rankings(X, y, setups, ridge_coef, shap_scores=None):
    """Score + rank genes for every setup. Ridge coefficients are computed once;
    SHAP scores are precomputed by deep_regressor.py."""
    rankings = []
    for method, direction, frac, tail_size in setups:
        if method == "Ridge":
            scores = ridge_coef
        elif method == "SHAP":
            scores = shap_scores
        else:
            scores = direct_scores(X, y, tail_size)
        rankings.append({
            "setup": (method, direction, frac, tail_size),
            "scores": scores,
            "order": rank_genes(scores, direction),
            # sign-flipped so "bigger = ranked earlier" is consistent across directions
            "rank_scores": -scores if direction == "positive" else scores,
        })
    return rankings


# ----------------------------------------------------------------------------
# 3. Agreement between rankings
# ----------------------------------------------------------------------------
def jaccard_at_k(order_a, order_b, k):
    a, b = set(order_a[:k].tolist()), set(order_b[:k].tolist())
    return len(a & b) / len(a | b)


def pairwise_agreement(rankings):
    rows = []
    for a, b in combinations(rankings, 2):
        (m_a, d_a, f_a, _), (m_b, d_b, f_b, _) = a["setup"], b["setup"]
        row = {
            "method_a": m_a, "direction_a": d_a, "tail_fraction_a": f_a,
            "method_b": m_b, "direction_b": d_b, "tail_fraction_b": f_b,
            "spearman": float(spearmanr(a["rank_scores"], b["rank_scores"]).statistic),
        }
        for k in TOP_KS:
            row[f"jaccard_at_{k}"] = jaccard_at_k(a["order"], b["order"], k)
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------
# 4. Permutation null: how often does a target hit by chance?
#
# Refitting ridge for every shuffle would take hours, so we use a fact about ridge:
# for standardized X (called Z) and alpha, the coefficients are LINEAR in y:
#       coef = Z.T @ inverse(Z @ Z.T + alpha*I) @ (y - mean(y))
# We build the matrix once per fold, and every shuffled y is then one matrix product.
# ----------------------------------------------------------------------------
def ridge_coefficient_map(X_train, alpha):
    """Matrix M (n_genes x n_train) such that ridge coef = M @ (y - mean(y))."""
    Z = StandardScaler().fit_transform(X_train)
    gram = Z @ Z.T + alpha * np.eye(len(Z))
    return np.linalg.solve(gram, Z).T


def permutation_null(X, y, setups, target_sets, alpha, n_perm, rng):
    """Returns {(method, direction, fraction, k, kind): bool array of length n_perm}."""
    ridge_map = ridge_coefficient_map(X, alpha)
    y_mean = y.mean()
    tail_sizes = sorted({t for m, _, _, t in setups if m == "DirectMeasurement"})

    masks = {}  # True at the position of each target gene
    for kind, targets in target_sets.items():
        mask = np.zeros(X.shape[1], dtype=bool)
        if targets:
            mask[list(targets)] = True
        masks[kind] = mask

    null = {
        (m, d, f, k, kind): np.zeros(n_perm, dtype=bool)
        for m, d, f, _ in setups for k in TOP_KS for kind in target_sets
    }
    for p in range(n_perm):
        y_shuffled = rng.permutation(y)
        by_response = np.argsort(y_shuffled)
        direct = {
            t: X[by_response[:t]].mean(axis=0) - X[by_response[-t:]].mean(axis=0)
            for t in tail_sizes
        }
        ridge = ridge_map @ (y_shuffled - y_mean)
        for method, direction, frac, tail_size in setups:
            scores = ridge if method == "Ridge" else direct[tail_size]
            top = top_order(scores, direction, TOP_N)
            for kind, mask in masks.items():
                is_target = mask[top]                      # True where a top gene is a target
                for k in TOP_KS:
                    null[(method, direction, frac, k, kind)][p] = is_target[:k].any()
    return null


# ----------------------------------------------------------------------------
# 5. Analyze one drug (folds -> fold rows -> "ALL" rows)
# ----------------------------------------------------------------------------
def analyze_drug(drug, genes, hgnc_sha, seed, n_perm, alpha_cache=None):
    gene_index = {g: i for i, g in enumerate(genes)}
    target_sets = {
        "exact": {gene_index[g] for g in drug["targets"] if g in gene_index},
        "related": {gene_index[g] for g in drug["related"] if g in gene_index},
    }
    X, y = drug["X"], drug["y"]
    base = {"drug_id": drug["drug_id"], "drug_name": drug["drug_name"]}
    target_info = {
        "targets": ";".join(drug["targets_list"]),
        "related_groups": ";".join(drug["related_groups"]),
        "hgnc_sha256": hgnc_sha,
        "n_exact_targets": len(drug["targets"]),
        "rankable_exact_targets": len(target_sets["exact"]),
        "n_related_genes": len(drug["related"]),
        "rankable_related_genes": len(target_sets["related"]),
    }

    top_rows, recovery_rows, agreement_rows = [], [], []
    hits_by_key = defaultdict(list)     # observed hit (0/1) per fold
    ranks_by_key = defaultdict(list)    # best target rank per fold
    null_by_key = defaultdict(list)     # null hit arrays per fold
    rng = np.random.default_rng(seed + 100_000 * (drug["index"] + 1))

    splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    for fold, (train_idx, _) in enumerate(splitter.split(X), start=1):
        X_tr, y_tr = X[train_idx], y[train_idx]

        alpha = (alpha_cache or {}).get((drug["drug_id"], fold))
        if alpha is None:
            alpha = tune_alpha(X_tr, y_tr, seed + fold)
        _, ridge_coef = fit_ridge(X_tr, y_tr, alpha)

        setups = ranking_setups(len(train_idx), include_shap="shap" in drug)
        shap_fold = drug["shap"][fold - 1] if "shap" in drug else None
        rankings = build_rankings(X_tr, y_tr, setups, ridge_coef, shap_fold)

        for r in rankings:
            method, direction, frac, tail_size = r["setup"]

            for rank, g in enumerate(r["order"][:TOP_N], start=1):
                top_rows.append({
                    **base, "fold": fold, "method": method, "direction": direction,
                    "tail_fraction": frac, "tail_size": tail_size, "rank": rank,
                    "gene": genes[g], "score": float(r["scores"][g]),
                    "ridge_alpha": alpha if method == "Ridge" else np.nan,
                })

            for kind, targets in target_sets.items():
                best = best_target_rank(r["order"], targets)
                for k in TOP_KS:
                    h = hit(r["order"], targets, k)
                    recovery_rows.append({
                        **base, "fold": fold, "method": method, "direction": direction,
                        "tail_fraction": frac, "k": k, "target_kind": kind, "hit": h,
                        "best_target_rank": best, **target_info,
                    })
                    key = (method, direction, frac, k, kind)
                    if pd.notna(h):
                        hits_by_key[key].append(float(h))
                    if pd.notna(best):
                        ranks_by_key[key].append(best)

        for row in pairwise_agreement(rankings):
            agreement_rows.append({**base, "fold": fold, **row})

        if n_perm > 0:
            # Leave SHAP out of the shuffles (each one would mean retraining the CNN).
            # It gets the exact chance rate below instead
            null_setups = [s for s in setups if s[0] != "SHAP"]
            null = permutation_null(X_tr, y_tr, null_setups, target_sets, alpha, n_perm, rng)
            for key, values in null.items():
                null_by_key[key].append(values)

    # Combine the folds into "ALL" rows
    for key, hits in hits_by_key.items():
        method, direction, frac, k, kind = key
        observed = float(np.mean(hits))
        if null_by_key[key]:
            # fraction of folds hit, for each permutation replicate
            null_rate = np.mean(np.vstack(null_by_key[key]), axis=0)
            chance = float(null_rate.mean())
            p_value = float((1 + np.count_nonzero(null_rate >= observed)) / (len(null_rate) + 1))
        else:   # no permutations: exact probability of >=1 target among k random genes
            chance = float(hypergeom.sf(0, len(genes), len(target_sets[kind]), k))
            p_value = np.nan
        recovery_rows.append({
            **base, "fold": "ALL", "method": method, "direction": direction,
            "tail_fraction": frac, "k": k, "target_kind": kind, "hit": observed,
            "best_target_rank": min(ranks_by_key[key]) if ranks_by_key[key] else np.nan,
            **target_info,
            "chance_hit_rate": chance, "permutation_p": p_value, "n_permutations": n_perm,
        })
    return top_rows, recovery_rows, agreement_rows


# ----------------------------------------------------------------------------
# 6. Data loading
# ----------------------------------------------------------------------------
def load_alpha_cache(path, seed):
    """Reuse ridge alphas from linear_regressor.py, but only if it used the same seed."""
    path = Path(path)
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    if not {"drug_id", "fold", "ridge_alpha", "seed"} <= set(table.columns):
        return {}
    seeds = table["seed"].dropna().unique()
    if len(seeds) != 1 or int(seeds[0]) != seed:
        return {}
    return {(str(r.drug_id), int(r.fold)): float(r.ridge_alpha) for r in table.itertuples()}


def load_real_data(data_path, hgnc_path, drug_ids=None, max_drugs=None, shap_path=None):
    """Returns (genes, drug_iterator, n_drugs, hgnc_sha256)."""
    data = load_prepared(data_path)
    shap_scores = None
    if shap_path:
        with np.load(shap_path, allow_pickle=False) as archive:
            shap_scores = {key: archive[key] for key in archive.files}
    group_genes, group_names, symbol_groups = load_hgnc_gene_groups(hgnc_path)
    hgnc_sha = sha256(Path(hgnc_path).read_bytes()).hexdigest()

    selected = list(range(len(data["drug_ids"])))
    if drug_ids:
        wanted = set(drug_ids)
        selected = [i for i in selected if data["drug_ids"][i] in wanted]
        missing = wanted - set(data["drug_ids"][selected])
        if missing:
            raise SystemExit(f"Drug IDs not present in prepared data: {sorted(missing)}")
    if max_drugs:
        selected = selected[:max_drugs]
    if shap_scores is not None:
        missing = {str(data["drug_ids"][i]) for i in selected} - set(shap_scores)
        if missing:
            raise SystemExit(f"SHAP scores missing for drug IDs: {sorted(missing)}")

    def drugs():
        for i in selected:
            mask = data["drug_index"] == i
            raw_targets = targets_for(data, i)
            extra = {}
            if shap_scores is not None:
                extra["shap"] = shap_scores[str(data["drug_ids"][i])]
                if extra["shap"].shape != (N_FOLDS, len(data["genes"])):
                    raise SystemExit(f"SHAP scores for drug {data['drug_ids'][i]} have shape "
                                     f"{extra['shap'].shape}, expected {(N_FOLDS, len(data['genes']))}")
            yield {
                **extra,
                "index": i,
                "drug_id": str(data["drug_ids"][i]),
                "drug_name": data["drug_names"][i],
                "X": data["X"][data["sample_index"][mask]].astype(np.float64),
                "y": data["y"][mask],
                "targets": set(raw_targets),
                "targets_list": raw_targets,
                "related": set(related_targets(raw_targets, symbol_groups, group_genes)),
                "related_groups": related_group_labels(raw_targets, symbol_groups, group_names),
            }

    return list(data["genes"]), drugs(), len(selected), hgnc_sha


def make_demo_data(n_samples=150, n_genes=200, n_drugs=3, seed=0):
    """Synthetic data where each drug's response is driven by one known target gene."""
    rng = np.random.default_rng(seed)
    genes = [f"GENE{i}" for i in range(n_genes)]
    X = rng.normal(size=(n_samples, n_genes))

    def drugs():
        for d in range(n_drugs):
            t = d * 5 + 1
            yield {
                "index": d, "drug_id": f"D{d}", "drug_name": f"Demo drug {d}",
                "X": X, "y": -X[:, t] + rng.normal(scale=0.5, size=n_samples),
                "targets": {genes[t]}, "targets_list": [genes[t]],
                "related": {genes[t + 1], genes[t + 2]}, "related_groups": ["demo:Demo group"],
            }

    return genes, drugs(), n_drugs, "demo"


# ----------------------------------------------------------------------------
# 7. Run everything and append results to the CSVs drug by drug
# ----------------------------------------------------------------------------
TOP_COLUMNS = [
    "drug_id", "drug_name", "fold", "method", "direction", "tail_fraction",
    "tail_size", "rank", "gene", "score", "ridge_alpha",
]
RECOVERY_COLUMNS = [
    "drug_id", "drug_name", "fold", "method", "direction", "tail_fraction",
    "k", "target_kind", "hit", "best_target_rank", "targets", "related_groups",
    "hgnc_sha256", "n_exact_targets", "rankable_exact_targets",
    "n_related_genes", "rankable_related_genes", "chance_hit_rate",
    "permutation_p", "n_permutations",
]
AGREEMENT_COLUMNS = [
    "drug_id", "drug_name", "fold",
    "method_a", "direction_a", "tail_fraction_a",
    "method_b", "direction_b", "tail_fraction_b",
    *(f"jaccard_at_{k}" for k in TOP_KS),
    "spearman",
]


def main():
    parser = argparse.ArgumentParser(description="Rank genes and estimate target-recovery chance.")
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--hgnc-file", default=str(DEFAULT_HGNC_FILE))
    parser.add_argument("--fold-hyperparameters", default=str(RESULTS / "fold_hyperparameters.csv"))
    parser.add_argument("--output-dir", default=str(RESULTS))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--drug-id", action="append", help="Limit to one or more drug IDs.")
    parser.add_argument("--max-drugs", type=int, help="Limit to the first N drugs (pilot run).")
    parser.add_argument("--demo", action="store_true", help="Use synthetic data.")
    parser.add_argument("--shap-scores", help="shap_scores.npz from deep_regressor.py; adds SHAP rankings.")
    args = parser.parse_args()
    if args.permutations < 0:
        parser.error("--permutations cannot be negative")

    if args.demo:
        genes, drugs, n_drugs, hgnc_sha = make_demo_data()
        alpha_cache = {}
    else:
        genes, drugs, n_drugs, hgnc_sha = load_real_data(
            args.data, args.hgnc_file, args.drug_id, args.max_drugs, args.shap_scores
        )
        alpha_cache = load_alpha_cache(args.fold_hyperparameters, args.seed)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "top": (out / "rankings_top50.csv", TOP_COLUMNS),
        "recovery": (out / "target_recovery.csv", RECOVERY_COLUMNS),
        "agreement": (out / "method_agreement.csv", AGREEMENT_COLUMNS),
    }
    for path, columns in paths.values():       # write headers, then append per drug
        pd.DataFrame(columns=columns).to_csv(path, index=False)

    for n, drug in enumerate(drugs, start=1):
        top, recovery, agreement = analyze_drug(
            drug, genes, hgnc_sha, args.seed, args.permutations, alpha_cache
        )
        for name, rows in (("top", top), ("recovery", recovery), ("agreement", agreement)):
            path, columns = paths[name]
            pd.DataFrame(rows, columns=columns).to_csv(path, mode="a", header=False, index=False)
        print(f"Finished {n}/{n_drugs}: {drug['drug_name']}", flush=True)

    for path, _ in paths.values():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()