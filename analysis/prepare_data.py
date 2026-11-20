from __future__ import annotations
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from common import RESULTS, ROOT, expression_symbols, map_targets, normalize_cosmic


def main():
    parser = argparse.ArgumentParser(description="Match and prepare DepMap expression with GDSC2 response.")
    # Set the minimum number of matched cell lines required for each drug
    parser.add_argument("--min-cell-lines", type=int, default=300)
    # Choose the landmark-plus-target panel or all available expression genes
    parser.add_argument("--panel", choices=("landmark", "full"), default="landmark")
    # Optionally keep drugs whose target labels cannot be mapped to gene symbols
    parser.add_argument(
        "--include-unmapped-targets",
        action="store_true",
        help="Also retain drugs whose PUTATIVE_TARGET does not map to a gene symbol.",
    )
    # Set the output file for the prepared dataset
    parser.add_argument("--output", default=str(RESULTS / "prepared_data.npz"))
    # Read the options supplied on the command line
    args = parser.parse_args()
    # Require enough samples for the nested five-fold cross-validation procedure
    if args.min_cell_lines < 7:
        parser.error("--min-cell-lines must be at least 7 for nested 5-fold CV")

    # All source datasets live at the repository root, associating dataset paths with variables
    model_path = ROOT / "Model.csv"
    response_path = ROOT / "GDSC2_fitted_dose_response_24Jul22.csv"
    expression_path = ROOT / "OmicsExpressionProteinCodingGenesTPMLogp1.csv"
    landmark_path = ROOT / "lincs_l1000_landmark_genes.txt"
    for path in (model_path, response_path, expression_path):
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path}")

    # DepMap model rows provide the COSMIC-to-ModelID link used for joins
    models = pd.read_csv(model_path, usecols=["ModelID", "COSMICID"], dtype=str)
    models["cosmic"] = normalize_cosmic(models["COSMICID"])
    models = models.loc[models["cosmic"] != ""].copy()
    duplicate_cosmic = models["cosmic"].duplicated(keep=False)
    if duplicate_cosmic.any():
        conflicts = models.loc[duplicate_cosmic].groupby("cosmic")["ModelID"].nunique()
        if (conflicts > 1).any():
            raise ValueError(f"Ambiguous COSMIC-to-ModelID mapping: {conflicts[conflicts > 1].index[:5].tolist()}")
        models = models.drop_duplicates("cosmic")

    # Keep only GDSC2 measurements and normalize identifiers before merging
    response = pd.read_csv(response_path, dtype={"COSMIC_ID": str, "DRUG_ID": str})
    response = response.loc[response["DATASET"].eq("GDSC2")].copy()
    response["cosmic"] = normalize_cosmic(response["COSMIC_ID"])
    response["LN_IC50"] = pd.to_numeric(response["LN_IC50"], errors="coerce")
    response = response.loc[(response["cosmic"] != "") & response["LN_IC50"].notna()]
    response = response.merge(models[["cosmic", "ModelID"]], on="cosmic", how="inner", validate="many_to_one")

    # Intersect drug-response models with rows present in the expression matrix
    expression_model_ids = set(
        pd.read_csv(expression_path, usecols=[0], dtype=str).iloc[:, 0].astype(str)
    )
    response = response.loc[response["ModelID"].isin(expression_model_ids)]

    # Build raw-column-to-gene-symbol mappings without loading expression values yet
    expression_header = pd.read_csv(expression_path, nrows=0).columns.tolist()
    raw_to_symbol = dict(zip(expression_header[1:], expression_symbols(expression_header[1:])))
    available_symbols = set(raw_to_symbol.values())

    # Summarize each drug once, then require a minimum number of measured cell lines
    drug_meta = (
        response.groupby("DRUG_ID", sort=False)
        .agg(DRUG_NAME=("DRUG_NAME", "first"), PUTATIVE_TARGET=("PUTATIVE_TARGET", "first"))
        .reset_index()
    )
    line_counts = response.groupby("DRUG_ID")["ModelID"].nunique()
    eligible = line_counts[line_counts >= args.min_cell_lines].index.astype(str)
    drug_meta = drug_meta.loc[drug_meta["DRUG_ID"].isin(eligible)].copy()
    drug_meta["targets"] = drug_meta["PUTATIVE_TARGET"].map(
        lambda value: map_targets(value, available_symbols)
    )
    eligible_drug_count = len(drug_meta)
    unmapped_target_drugs = int((drug_meta["targets"].map(len) == 0).sum())
    if not args.include_unmapped_targets:
        # Drop drugs whose targets cannot be represented as available gene symbols
        drug_meta = drug_meta.loc[drug_meta["targets"].map(len) > 0].copy()
        eligible = drug_meta["DRUG_ID"].astype(str)

    if args.panel == "full":
        selected_symbols = list(raw_to_symbol.values())
    else:
        if not landmark_path.exists():
            raise FileNotFoundError(f"Landmark panel not found: {landmark_path}")
        landmarks = [line.strip() for line in landmark_path.read_text().splitlines() if line.strip()]
        target_symbols = {gene for genes in drug_meta["targets"] for gene in genes}
        # Union landmark genes with drug target genes; retain only available symbols.
        selected_symbols = sorted((set(landmarks) | target_symbols) & available_symbols)

    # Reverse the duplicate-symbol mapping to select one raw DepMap column per gene
    symbol_to_raw = {}
    for raw, symbol in raw_to_symbol.items():
        symbol_to_raw.setdefault(symbol, raw)
    expression_columns = [symbol_to_raw[symbol] for symbol in selected_symbols]

    # Load only the selected expression columns to reduce memory use
    model_id_column = expression_header[0]
    expression = pd.read_csv(
        expression_path,
        usecols=[model_id_column, *expression_columns],
        dtype={model_id_column: str},
    )
    expression = expression.rename(columns={expression.columns[0]: "ModelID"})
    if expression["ModelID"].duplicated().any():
        raise ValueError("Expression matrix contains duplicate ModelID rows")
    expression = expression.set_index("ModelID")
    expression = expression.loc[:, expression_columns].apply(pd.to_numeric, errors="coerce")
    expression.columns = [raw_to_symbol[column] for column in expression.columns]
    if expression.isna().any().any():
        raise ValueError("Expression matrix contains missing or non-numeric values in the selected panel")

    # Multiple GDSC2 rows may exist per drug-model pair; average them to one outcome
    response = response.loc[response["DRUG_ID"].isin(eligible)].copy()
    paired = (
        response.groupby(["DRUG_ID", "ModelID"], as_index=False, sort=False)
        .agg(LN_IC50=("LN_IC50", "mean"))
    )
    paired = paired.loc[paired["ModelID"].isin(expression.index)]
    final_counts = paired.groupby("DRUG_ID")["ModelID"].nunique()
    drug_meta = drug_meta.loc[drug_meta["DRUG_ID"].isin(final_counts[final_counts >= args.min_cell_lines].index)].copy()
    paired = paired.loc[paired["DRUG_ID"].isin(drug_meta["DRUG_ID"])]
    drug_meta = drug_meta.set_index("DRUG_ID").loc[paired["DRUG_ID"].drop_duplicates()].reset_index()

    # Stable sorted indices define the rows and columns used by the NumPy arrays
    model_ids = sorted(paired["ModelID"].unique())
    X = expression.loc[model_ids].to_numpy(dtype=np.float32)
    model_index = {model_id: i for i, model_id in enumerate(model_ids)}
    drug_ids = np.asarray(drug_meta["DRUG_ID"].astype(str), dtype=str)
    drug_index = {drug_id: i for i, drug_id in enumerate(drug_ids)}

    # Map each paired observation to a model row and drug column index
    paired["sample_index"] = paired["ModelID"].map(model_index)
    paired["drug_index"] = paired["DRUG_ID"].map(drug_index)
    paired = paired.sort_values(["drug_index", "sample_index"])
    target_lists = [json.dumps(targets) for targets in drug_meta["targets"]]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # The NPZ stores the expression matrix plus aligned observation indices and labels
    np.savez_compressed(
        output,
        X=X,
        model_ids=np.asarray(model_ids, dtype=str),
        genes=np.asarray(expression.columns, dtype=str),
        drug_ids=drug_ids,
        drug_names=np.asarray(drug_meta["DRUG_NAME"].astype(str), dtype=str),
        targets_json=np.asarray(target_lists, dtype=str),
        sample_index=paired["sample_index"].to_numpy(dtype=np.int32),
        drug_index=paired["drug_index"].to_numpy(dtype=np.int32),
        y=paired["LN_IC50"].to_numpy(dtype=np.float32),
    )

    target_counts = Counter(gene for targets in drug_meta["targets"] for gene in targets)
    summary = {
        "matched_gdsc2_rows_before_pair_averaging": int(len(response)),
        "expression_models": int(len(expression)),
        "matched_models_used": int(len(model_ids)),
        "eligible_drugs_before_target_filter": eligible_drug_count,
        "drugs_selected_for_analysis": int(len(drug_meta)),
        "drugs_excluded_for_unmapped_targets": 0 if args.include_unmapped_targets else unmapped_target_drugs,
        "minimum_matched_cell_lines": args.min_cell_lines,
        "matched_drug_cell_line_pairs": int(len(paired)),
        "expression_panel": args.panel,
        "expression_gene_count": int(len(expression.columns)),
        "mapped_target_gene_count": len(target_counts),
        "mapped_target_genes": sorted(target_counts),
        "drugs_without_mapped_gene_targets_before_filter": unmapped_target_drugs,
        "output": str(output),
    }
    summary_path = output.with_name("data_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    candidates = drug_meta.copy()
    candidates["matched_cell_lines"] = candidates["DRUG_ID"].map(final_counts)
    candidates["mapped_targets"] = candidates["targets"].map(lambda genes: ";".join(genes))
    candidates.drop(columns=["targets"]).to_csv(output.with_name("drug_candidates.csv"), index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
