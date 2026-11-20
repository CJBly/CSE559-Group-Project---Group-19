from __future__ import annotations
import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np

# Build project paths from this file's location, regardless of the current directory
ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
DEFAULT_HGNC_FILE = ROOT / "hgnc_complete_set.json"
DEFAULT_DATA = RESULTS / "prepared_data.npz"

# Shared parameter grids keep the downstream analysis scripts consistent
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
TAIL_FRACTIONS = tuple(np.arange(0.05, 0.501, 0.05))
TOP_KS = (10, 25, 50)

# Map GDSC2_fitted_dose_response_24Jul22.csv PUTATIVE_TARGET labels to HGNC symbols
TARGET_ALIASES = {
    "her2": ("ERBB2",),
    "erbb": ("EGFR", "ERBB2", "ERBB3", "ERBB4"),
    "bcl-xl": ("BCL2L1",),
    "bcl-w": ("BCL2L2",),
    "bfl1": ("BCL2A1",),
    "bcl-b": ("BCL2L10",),
    "parp": ("PARP1", "PARP2"),
    "mek1": ("MAP2K1",),
    "mek2": ("MAP2K2",),
    "erk1": ("MAPK3",),
    "erk2": ("MAPK1",),
    "jnk1": ("MAPK8",),
    "jnk2": ("MAPK9",),
    "jnk3": ("MAPK10",),
    "mtorc1": ("MTOR",),
    "mtorc2": ("MTOR",),
    "mtor": ("MTOR",),
    "pi3kalpha": ("PIK3CA",),
    "pi3k (class 1)": ("PIK3CA", "PIK3CB", "PIK3CD", "PIK3CG"),
    "pi3k (beta sparing)": ("PIK3CA", "PIK3CD", "PIK3CG"),
    "pi3kbeta": ("PIK3CB",),
    "pi3kdelta": ("PIK3CD",),
    "pi3kgamma": ("PIK3CG",),
    "akt": ("AKT1", "AKT2", "AKT3"),
    "jak": ("JAK1", "JAK2", "JAK3", "TYK2"),
    "esr": ("ESR1", "ESR2"),
    "igfr1": ("IGF1R",),
    "igfr": ("IGF1R",),
    "ir": ("INSR",),
    "raf": ("ARAF", "BRAF", "RAF1"),
    "vegfr": ("FLT1", "KDR", "FLT4"),
    "flt2": ("FLT3",),
    "pdgfr": ("PDGFRA", "PDGFRB"),
    "hdac inhibitor class i": ("HDAC1", "HDAC2", "HDAC3", "HDAC8"),
    "hdac inhibitor class ii": ("HDAC4", "HDAC5", "HDAC6", "HDAC7", "HDAC9", "HDAC10"),
    "hdac inhibitor class i, iia, iib, iv": (
        "HDAC1", "HDAC2", "HDAC3", "HDAC4", "HDAC5", "HDAC6",
        "HDAC7", "HDAC8", "HDAC9", "HDAC10", "HDAC11",
    ),
    "abl": ("ABL1",),
    "ikk-1": ("IKBKB",),
    "ikk-2": ("IKBKB",),
    "top2": ("TOP2A", "TOP2B"),
    "tie2": ("TEK",),
    "ron": ("MST1R",),
    "brpf1b": ("BRPF1",),
    "dna-pk": ("PRKDC",),
}


def normalize_cosmic(values):
    # Object type preserves mixed or missing COSMIC identifiers during cleanup
    numeric = np.asarray(values, dtype=object)
    normalized = []
    for value in numeric:
        if value is None or str(value).strip() in ("", "nan", "<NA>"):
            normalized.append("")
            continue
        try:
            # Converting through float handles values that are read as decimals
            normalized.append(str(int(float(value))))
        except (TypeError, ValueError, OverflowError):
            normalized.append("")
    return np.asarray(normalized, dtype=str)


def expression_symbols(columns):
    symbols = []
    for name in columns:
        if name == "ModelID":
            continue
        # Remove DepMap's duplicate-suffix convention, for example "TP53 (1)"
        symbols.append(re.sub(r"\s+\(\d+\)$", "", str(name)).strip())
    return symbols


def _target_parts(raw_target):
    if not raw_target or str(raw_target).strip().upper() in {"NA", "N/A", "NONE", "NAN"}:
        return []
    return [part.strip() for part in re.split(r"[,;/+]", str(raw_target)) if part.strip()]


def map_targets(raw_target, available_symbols):
    mapped = set()
    available = set(available_symbols)
    # Normalize aliases once so target matching is case-insensitive
    aliases = {key.casefold(): genes for key, genes in TARGET_ALIASES.items()}
    raw_key = str(raw_target).strip().casefold()
    if raw_key in aliases:
        return sorted(aliases[raw_key])
    for part in _target_parts(raw_target):
        key = part.casefold()
        if key in aliases:
            mapped.update(aliases[key])
            continue
        # Accept only bare gene-like labels that occur in the expression panel
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", part):
            symbol = part.upper()
            if symbol in available:
                mapped.add(symbol)
    return sorted(mapped)


def load_hgnc_gene_groups(path=DEFAULT_HGNC_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"HGNC gene-group data not found: {path}. Download it from "
            "https://storage.googleapis.com/public-download-files/hgnc/json/json/"
            "hgnc_complete_set.json"
        )
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    docs = payload.get("response", {}).get("docs")
    if not isinstance(docs, list):
        raise ValueError(f"Unexpected HGNC JSON structure in {path}: response.docs is missing")

    # HGNC can assign multiple gene groups to one symbol, so sets avoid duplicates
    group_genes = defaultdict(set)
    group_names = {}
    symbol_groups = defaultdict(set)
    for doc in docs:
        # Restrict related-gene expansion to approved protein-coding genes
        if doc.get("status") != "Approved" or doc.get("locus_group") != "protein-coding gene":
            continue
        symbol = doc.get("symbol")
        if not symbol:
            continue
        ids = doc.get("gene_group_id") or []
        names = doc.get("gene_group") or []
        if isinstance(ids, (str, int)):
            ids = [ids]
        if isinstance(names, str):
            names = [names]
        for index, raw_group_id in enumerate(ids):
            group_id = str(raw_group_id)
            group_name = names[index] if index < len(names) else f"HGNC gene group {group_id}"
            group_genes[group_id].add(symbol)
            group_names.setdefault(group_id, group_name)
            symbol_groups[symbol].add(group_id)
    return (
        {group_id: frozenset(genes) for group_id, genes in group_genes.items()},
        group_names,
        {symbol: frozenset(group_ids) for symbol, group_ids in symbol_groups.items()},
    )


def related_targets(targets, symbol_groups, group_genes):
    related = set()
    target_set = set(targets)
    for target in target_set:
        for group_id in symbol_groups.get(target, ()):
            related.update(group_genes[group_id] - target_set)
    return sorted(related)


def related_group_labels(targets, symbol_groups, group_names):
    group_ids = {
        group_id
        for target in targets
        for group_id in symbol_groups.get(target, ())
    }
    return [f"{group_id}:{group_names[group_id]}" for group_id in sorted(group_ids)]


def load_prepared(path=DEFAULT_DATA):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found; run analysis/prepare_data.py first")
    # allow_pickle=False prevents serialized Python objects from being loaded
    data = np.load(path, allow_pickle=False)
    return {
        "X": data["X"],
        "model_ids": data["model_ids"].astype(str),
        "genes": data["genes"].astype(str),
        "drug_ids": data["drug_ids"].astype(str),
        "drug_names": data["drug_names"].astype(str),
        "targets_json": data["targets_json"].astype(str),
        "sample_index": data["sample_index"].astype(np.int64),
        "drug_index": data["drug_index"].astype(np.int64),
        "y": data["y"].astype(np.float64),
    }


def targets_for(data, drug_index):
    return json.loads(data["targets_json"][drug_index])