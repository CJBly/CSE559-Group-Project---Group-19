from __future__ import annotations
import argparse
from pathlib import Path
from common import RESULTS


# Python bytecode is not analysis output, but is safe to remove when cleaning the results directory
CACHE_DIR = Path(__file__).resolve().parent / "__pycache__"

# Only these known generated files are removed; unrelated files are left intact
RESULT_FILES = (
    "prepared_data.npz",
    "data_summary.json",
    "drug_candidates.csv",
    "dummy_metrics.csv",
    "dummy_fold_metrics.csv",
    "dummy_fold_assignments.csv",
    "linear_metrics.csv",
    "linear_fold_metrics.csv",
    "fold_hyperparameters.csv",
    "deep_metrics.csv",
    "deep_fold_metrics.csv",
    "deep_fold_assignments.csv",
    "deep_training_log.csv",
    "deep_tuning.csv",
    "deep_config.json",
    "shap_scores.npz",
    "recovery_summary.csv",
    "fold_assignments.csv",
    "metrics.csv",
    "fold_metrics.csv",
    "rankings_top50.csv",
    "target_recovery.csv",
    "method_agreement.csv",
    "prediction_table.csv",
    "target_recovery.png",
    "method_agreement.png",
)


def main():
    parser = argparse.ArgumentParser(
        description="Remove generated analysis outputs from analysis/results."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List generated files that would be removed without deleting them.",
    )
    args = parser.parse_args()

    # Track both removed files and unexpected non-file paths for a complete report
    removed = []
    unexpected_types = []
    for filename in RESULT_FILES:
        path = RESULTS / filename
        if not path.exists() and not path.is_symlink():
            continue
        if not path.is_file() and not path.is_symlink():
            unexpected_types.append(path)
            continue
        if not args.dry_run:
            path.unlink()
        removed.append(path)

    if CACHE_DIR.exists():
        # Remove only compiled .pyc files, leaving any unexpected cache entries intact
        for path in CACHE_DIR.iterdir():
            if path.suffix != ".pyc" or (not path.is_file() and not path.is_symlink()):
                unexpected_types.append(path)
                continue
            if not args.dry_run:
                path.unlink()
            removed.append(path)
        if not args.dry_run and not any(CACHE_DIR.iterdir()):
            CACHE_DIR.rmdir()

    action = "Would remove" if args.dry_run else "Removed"
    if removed:
        print(f"{action} {len(removed)} generated result file(s):")
        for path in removed:
            print(f"  {path}")
    else:
        print("No generated result files to remove.")

    if unexpected_types:
        print("Skipped paths that are not files:")
        for path in unexpected_types:
            print(f"  {path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
