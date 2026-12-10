"""Filter COCONUT 2.0 natural products for the six jamu species and look up controls by InChIKey."""

import glob
import json
import os
import re
import zipfile

import pandas as pd

BULK_SEARCH_DIRS = [
    os.path.join("..", "data", "coconut"),
    os.path.join("..", "data", "raw"),
    os.path.join("data", "coconut"),
    os.path.join("data", "raw"),
]
BULK_PATTERNS = ["coconut_csv*.zip", "coconut_csv*.csv"]

# Six Indonesian medicinal plants and their botanical synonyms in COCONUT.
# Distinct species (e.g. Phyllanthus amarus vs P. niruri) are never merged.
JAMU_SPECIES = {
    "Curcuma longa": ["curcuma longa", "curcuma domestica", "curcuma domestica valeton"],
    "Curcuma xanthorrhiza": ["curcuma xanthorrhiza", "curcuma zanthorrhiza", "curcuma xanthorriza"],
    "Zingiber officinale": ["zingiber officinale"],
    "Andrographis paniculata": ["andrographis paniculata", "justicia paniculata"],
    "Phyllanthus niruri": ["phyllanthus niruri"],
    "Orthosiphon aristatus": ["orthosiphon aristatus", "orthosiphon stamineus", "orthosiphon spicatus"],
}

KEEP_COLUMNS = [
    "identifier", "canonical_smiles", "name", "molecular_weight", "alogp",
    "np_classifier_pathway", "np_classifier_superclass", "np_classifier_class", "organisms",
]

_SPACES = re.compile(r"\s+")


def find_bulk():
    """Return the newest COCONUT bulk CSV or zip (preferring unzipped if both exist)."""
    found = [
        path
        for directory in BULK_SEARCH_DIRS
        for pattern in BULK_PATTERNS
        for path in glob.glob(os.path.join(directory, pattern))
    ]
    if not found:
        raise FileNotFoundError(
            "No COCONUT bulk file found. Download from "
            "https://coconut.naturalproducts.net/download into data/raw/ or data/coconut/."
        )
    found.sort()
    unzipped = [p for p in found if p.lower().endswith(".csv")]
    return (unzipped or found)[-1]


def open_bulk(path, chunksize, usecols):
    """Open a COCONUT CSV or single-CSV zip for chunked reading. Returns (iterator, close)."""
    kwargs = dict(chunksize=chunksize, usecols=usecols, dtype=str,
                  on_bad_lines="warn", low_memory=False)
    if not str(path).lower().endswith(".zip"):
        return pd.read_csv(path, **kwargs), lambda: None

    archive = zipfile.ZipFile(path)
    csvs = [n for n in archive.namelist() if n.lower().endswith(".csv")]
    if len(csvs) != 1:
        archive.close()
        raise ValueError(f"expected one CSV inside the zip, found {csvs}")
    handle = archive.open(csvs[0])

    def close():
        handle.close()
        archive.close()

    return pd.read_csv(handle, **kwargs), close


def read_source_sample(path, n_rows=3, columns=None):
    """Read the first n_rows of the COCONUT export for provenance display."""
    usecols = (lambda c: c in columns) if columns else None
    return pd.read_csv(path, nrows=n_rows, usecols=usecols, dtype=str, low_memory=False)


def species_patterns():
    """Compile whole-word regexes for every variant in JAMU_SPECIES."""
    return [
        (accepted, variant, re.compile(r"\b" + re.escape(variant) + r"\b"))
        for accepted, variants in JAMU_SPECIES.items()
        for variant in variants
    ]


def match_species(organisms_field, patterns):
    """Return sorted accepted species names matched in one organisms string."""
    if organisms_field is None or pd.isna(organisms_field):
        return []
    text = _SPACES.sub(" ", str(organisms_field).lower()).strip()
    if not text:
        return []
    return sorted({accepted for accepted, _v, pat in patterns if pat.search(text)})


def collapse_duplicates(df):
    """Merge duplicate COCONUT identifiers, unioning their matched_species."""
    def merge_species(series):
        species = {s for val in series for s in str(val).split("|") if s}
        return "|".join(sorted(species))

    aggs = {col: "first" for col in df.columns if col != "identifier"}
    aggs["matched_species"] = merge_species
    return df.groupby("identifier", as_index=False).agg(aggs).reset_index(drop=True)


def fill_missing_names(df):
    """Replace blank compound names with their COCONUT identifier."""
    df = df.copy()
    missing = df["name"].isna() | (df["name"].astype(str).str.strip() == "")
    df.loc[missing, "name"] = df.loc[missing, "identifier"].astype(str)
    return df


def filter_bulk(bulk_path, chunksize=50000):
    """Stream COCONUT in chunks and keep rows matching JAMU_SPECIES. Returns (df, stages)."""
    patterns = species_patterns()
    genera = sorted({variant.split(" ")[0] for _a, variant, _p in patterns})
    genus_regex = "|".join(re.escape(g) for g in genera)

    reader, close = open_bulk(bulk_path, chunksize, lambda c: c in KEEP_COLUMNS)
    kept_chunks, rows_scanned, rows_genus = [], 0, 0
    try:
        for chunk in reader:
            rows_scanned += len(chunk)
            candidates = chunk[
                chunk["organisms"].fillna("").str.contains(genus_regex, case=False, regex=True)
            ]
            rows_genus += len(candidates)
            if not len(candidates):
                continue

            matched = candidates["organisms"].apply(lambda f: match_species(f, patterns))
            hits = candidates[matched.str.len() > 0].copy()
            if len(hits):
                hits["matched_species"] = matched[matched.str.len() > 0].apply("|".join)
                kept_chunks.append(hits)
    finally:
        close()

    compounds = (pd.concat(kept_chunks, ignore_index=True)
                 if kept_chunks else pd.DataFrame(columns=KEEP_COLUMNS + ["matched_species"]))
    stages = {
        "source_file": os.path.basename(str(bulk_path)),
        "rows_scanned": rows_scanned,
        "rows_matching_genus": rows_genus,
        "rows_matching_species": len(compounds),
    }
    if len(compounds):
        compounds = fill_missing_names(collapse_duplicates(compounds))
    stages["unique_compounds"] = len(compounds)
    stages["compounds_with_smiles"] = (
        int(compounds["canonical_smiles"].notna().sum()) if len(compounds) else 0
    )
    return compounds, stages


def load_jamu_compounds(processed_dir, chunksize=50000):
    """Load cached herb_compounds.csv or scan COCONUT once and cache it."""
    compounds_path = os.path.join(processed_dir, "herb_compounds.csv")
    stages_path = os.path.join(processed_dir, "herb_compounds_stages.json")

    if os.path.exists(compounds_path):
        compounds = pd.read_csv(compounds_path)
        if os.path.exists(stages_path):
            with open(stages_path, encoding="utf-8") as handle:
                stages = json.load(handle)
        else:
            stages = {"source_file": "unrecorded (cached table)", "unique_compounds": len(compounds)}
        stages["loaded_from_cache"] = True
        return compounds, stages

    bulk_path = find_bulk()
    print(f"scanning {os.path.basename(bulk_path)}...")
    compounds, stages = filter_bulk(bulk_path, chunksize)
    compounds.to_csv(compounds_path, index=False)
    with open(stages_path, "w", encoding="utf-8") as handle:
        json.dump(stages, handle, indent=2)
    stages["loaded_from_cache"] = False
    return compounds, stages


def species_counts(df):
    """Count compounds per plant (shared compounds count under each plant)."""
    counts = {}
    for value in df["matched_species"]:
        for species in str(value).split("|"):
            if species:
                counts[species] = counts.get(species, 0) + 1
    return pd.Series(counts).sort_values(ascending=False)


def lookup_by_inchikey(bulk_path, wanted_keys, connectivity_only=True, chunksize=50000):
    """Fetch COCONUT entries by standard InChIKey (or 14-char connectivity block).

    Prefers an exact full-key match, then a named row, then first identifier.
    """
    items = (
        [(str(lbl), str(k).strip().upper()) for lbl, k in wanted_keys.items() if k]
        if isinstance(wanted_keys, dict)
        else [(str(k).strip().upper(), str(k).strip().upper()) for k in wanted_keys if k]
    )
    out_cols = ["query_label", "standard_inchi_key"] + KEEP_COLUMNS
    if not items:
        return pd.DataFrame(columns=out_cols)

    token_of = lambda ik: ik.split("-")[0][:14] if connectivity_only else ik
    wanted_tokens = {token_of(full_key) for _lbl, full_key in items}

    cols_needed = set(KEEP_COLUMNS) | {"standard_inchi_key"}
    reader, close = open_bulk(bulk_path, chunksize, lambda c: c in cols_needed)
    hits = []
    try:
        for chunk in reader:
            if "standard_inchi_key" not in chunk.columns:
                break
            ik_col = chunk["standard_inchi_key"].fillna("").str.strip().str.upper()
            tokens = ik_col.str.slice(0, 14) if connectivity_only else ik_col
            mask = tokens.isin(wanted_tokens)
            if mask.any():
                found = chunk.loc[mask].copy()
                found["_token"] = tokens.loc[mask]
                found["_ik_upper"] = ik_col.loc[mask]
                hits.append(found)
    finally:
        close()

    if not hits:
        return pd.DataFrame(columns=out_cols)

    all_hits = pd.concat(hits, ignore_index=True)
    selected = []
    for label, full_key in items:
        sub = all_hits[all_hits["_token"] == token_of(full_key)].copy()
        if not len(sub):
            continue
        sub["_exact"] = (sub["_ik_upper"] == full_key).astype(int)
        sub["_named"] = (sub["name"].notna() & (sub["name"].astype(str).str.strip() != "")).astype(int)
        best = (sub.sort_values(["_exact", "_named", "identifier"], ascending=[False, False, True])
                .iloc[0].drop(labels=["_token", "_ik_upper", "_exact", "_named"]).to_dict())
        best["query_label"] = label
        selected.append(best)

    if not selected:
        return pd.DataFrame(columns=out_cols)
    out = fill_missing_names(pd.DataFrame(selected))
    return out[[c for c in out_cols if c in out.columns]].reset_index(drop=True)
