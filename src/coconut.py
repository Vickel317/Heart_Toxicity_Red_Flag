"""Source of the jamu compounds: the COCONUT 2.0 natural-product bulk export.

COCONUT publishes one CSV row per natural product, including a
``canonical_smiles`` column and a free-text ``organisms`` column listing the
species the compound has been reported from. Every jamu structure used in this
project is read from that column of that file; no structure is drawn, edited or
typed in anywhere in the pipeline.

Pipeline implemented here:

    coconut_csv-<release>.csv  (~700 MB, 44 columns)
      -> read in chunks of `chunksize` rows, keeping KEEP_COLUMNS only
      -> cheap genus prescreen on `organisms` ("curcuma", "zingiber", ...)
      -> whole-word match against the JAMU_SPECIES synonym lists
      -> collapse rows sharing a COCONUT identifier, merging species
      -> fill blank names with the identifier
    = one row per compound, with its canonical_smiles and source species

The file is read in chunks because it does not fit comfortably in memory on a
laptop. The synonym lists exist because `organisms` is contributed by many
upstream databases: searching the accepted binomial alone loses most rows for
*Curcuma xanthorrhiza* and *Orthosiphon aristatus*, and a lost row is
indistinguishable from "this plant has no recorded compounds".

``filter_bulk`` returns per-stage row counts so a notebook can show the full
audit trail from raw file to final compound table.
"""

import glob
import json
import os
import re
import zipfile

import pandas as pd

# Searched relative to both the repository root and notebooks/. The release
# date is part of the filename (coconut_csv-11-2026.csv) and COCONUT reissues
# the export monthly, so the file is located by pattern, not by fixed name.
BULK_SEARCH_DIRS = [
    os.path.join("..", "data", "coconut"),
    os.path.join("..", "data", "raw"),
    os.path.join("data", "coconut"),
    os.path.join("data", "raw"),
]

BULK_PATTERNS = ["coconut_csv*.zip", "coconut_csv*.csv"]

DOWNLOAD_HINT = (
    "Download the COCONUT CSV bulk export from "
    "https://coconut.naturalproducts.net/download and save it under "
    "data/raw/ (the zip or the unzipped csv, either works)."
)

# The six Indonesian medicinal plants screened, each with the name variants
# that occur in COCONUT's organisms field. Every variant is the same species
# written differently, not a relative: Phyllanthus amarus is deliberately not
# merged into P. niruri, because they are distinct species even though the
# literature frequently conflates them.
JAMU_SPECIES = {
    "Curcuma longa": [
        "curcuma longa",
        "curcuma domestica",            # accepted synonym
        "curcuma domestica valeton",
    ],
    "Curcuma xanthorrhiza": [
        "curcuma xanthorrhiza",
        "curcuma zanthorrhiza",         # common alternative spelling
        "curcuma xanthorriza",
    ],
    "Zingiber officinale": [
        "zingiber officinale",
    ],
    "Andrographis paniculata": [
        "andrographis paniculata",
        "justicia paniculata",          # basionym
    ],
    "Phyllanthus niruri": [
        "phyllanthus niruri",
    ],
    "Orthosiphon aristatus": [
        "orthosiphon aristatus",
        "orthosiphon stamineus",        # accepted synonym, dominant in papers
        "orthosiphon spicatus",
    ],
}

# 9 of COCONUT's 44 columns are retained. canonical_smiles is the structure
# the models consume; organisms is the field the species filter reads.
KEEP_COLUMNS = [
    "identifier",
    "canonical_smiles",
    "name",
    "molecular_weight",
    "alogp",
    "np_classifier_pathway",
    "np_classifier_superclass",
    "np_classifier_class",
    "organisms",
]

_SPACES = re.compile(r"\s+")


def find_bulk(search_dirs=None):
    """Return the path of the COCONUT bulk export, zipped or unzipped.

    Raises FileNotFoundError with the download link if none is present, rather
    than returning None: a None here would let a notebook continue to an empty
    compound table, which reads like a result instead of a missing file. When
    several releases are present the newest filename wins, and an unzipped copy
    is preferred so chunks are not decompressed repeatedly.
    """
    search_dirs = search_dirs or BULK_SEARCH_DIRS

    found = []
    for directory in search_dirs:
        for pattern in BULK_PATTERNS:
            found.extend(glob.glob(os.path.join(directory, pattern)))

    if not found:
        raise FileNotFoundError("No COCONUT bulk file found. " + DOWNLOAD_HINT)

    found.sort()
    unzipped = [path for path in found if path.lower().endswith(".csv")]
    return (unzipped or found)[-1]


def open_bulk(path, chunksize, usecols, member=None):
    """Open the bulk export for chunked reading.

    Returns ``(iterator of DataFrames, close callable)`` and handles both a
    plain CSV and a zip holding exactly one CSV.
    """
    read_kwargs = dict(
        chunksize=chunksize,
        usecols=usecols,
        dtype=str,
        on_bad_lines="warn",
        low_memory=False,
    )

    if not str(path).lower().endswith(".zip"):
        return pd.read_csv(path, **read_kwargs), lambda: None

    archive = zipfile.ZipFile(path)
    if member is None:
        names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
        if len(names) != 1:
            archive.close()
            raise ValueError(f"expected one CSV inside the zip, found {names}")
        member = names[0]
    handle = archive.open(member)

    def close():
        handle.close()
        archive.close()

    return pd.read_csv(handle, **read_kwargs), close


def read_source_sample(path, n_rows=3, columns=None):
    """Read the first ``n_rows`` of the bulk export, for provenance display.

    Cheap: nothing beyond the requested rows is parsed. Pass ``columns=None``
    to see every column COCONUT publishes.
    """
    usecols = (lambda c: c in columns) if columns else None
    return pd.read_csv(path, nrows=n_rows, usecols=usecols, dtype=str, low_memory=False)


def species_patterns(species_map=None):
    """Compile one whole-word regex per species name variant.

    Returns ``[(accepted name, variant, compiled pattern), ...]``. The ``\\b``
    anchors stop "curcuma longa" from matching *Curcuma longaeflora* while
    still matching "Curcuma longa L." and "Curcuma longa Roscoe", since
    COCONUT appends author citations to binomials.
    """
    patterns = []
    for accepted, variants in (species_map or JAMU_SPECIES).items():
        for variant in variants:
            patterns.append(
                (accepted, variant, re.compile(r"\b" + re.escape(variant) + r"\b"))
            )
    return patterns


def match_species(organisms_field, patterns):
    """Accepted species names mentioned in one ``organisms`` value.

    Returns a sorted list, empty when the field mentions none of them.
    """
    if organisms_field is None or pd.isna(organisms_field):
        return []
    text = _SPACES.sub(" ", str(organisms_field).lower()).strip()
    if not text:
        return []
    return sorted({
        accepted for accepted, _variant, pattern in patterns if pattern.search(text)
    })


def collapse_duplicates(df):
    """One row per COCONUT identifier, with ``matched_species`` merged.

    A compound reported from several of the six plants is a single structure
    that must be scored once, so the duplicate rows are merged and their
    species lists unioned rather than one being discarded.
    """
    def merge_species(series):
        species = set()
        for value in series:
            species.update(str(value).split("|"))
        return "|".join(sorted(s for s in species if s))

    aggregations = {column: "first" for column in df.columns if column != "identifier"}
    aggregations["matched_species"] = merge_species
    return df.groupby("identifier", as_index=False).agg(aggregations).reset_index(drop=True)


def fill_missing_names(df):
    """Replace blank ``name`` values with the COCONUT identifier.

    About a third of these compounds have no trivial name. Left blank they
    print as "nan", which reads as a defect; the identifier makes clear the
    structure is real and simply unnamed.
    """
    df = df.copy()
    missing = df["name"].isna() | (df["name"].astype(str).str.strip() == "")
    df.loc[missing, "name"] = df.loc[missing, "identifier"].astype(str)
    return df


def filter_bulk(bulk_path, species_map=None, chunksize=50000, progress_every=20):
    """Filter the bulk export down to compounds of the six jamu species.

    Returns ``(compounds DataFrame, stages dict)``. ``stages`` records the row
    count surviving each step — scanned, genus prescreen, species match, unique
    identifiers — so the notebooks can print the full provenance trail.

    The prescreen is a substring test on genus alone, which rejects almost the
    whole file cheaply; only its survivors get the slower whole-word matching.
    """
    patterns = species_patterns(species_map)
    genera = sorted({variant.split(" ")[0] for _a, variant, _p in patterns})
    genus_regex = "|".join(re.escape(genus) for genus in genera)

    reader, close = open_bulk(bulk_path, chunksize, lambda c: c in KEEP_COLUMNS)

    kept_chunks = []
    rows_scanned = 0
    rows_genus = 0
    chunk_index = 0

    try:
        for chunk in reader:
            chunk_index += 1
            rows_scanned += len(chunk)

            prescreen = chunk["organisms"].fillna("").str.contains(
                genus_regex, case=False, regex=True
            )
            candidates = chunk[prescreen]
            rows_genus += len(candidates)
            if not len(candidates):
                continue

            matched = candidates["organisms"].apply(
                lambda field: match_species(field, patterns)
            )
            hits = candidates[matched.str.len() > 0].copy()
            if len(hits):
                hits["matched_species"] = (
                    matched[matched.str.len() > 0].apply("|".join)
                )
                kept_chunks.append(hits)

            if progress_every and chunk_index % progress_every == 0:
                kept = sum(len(c) for c in kept_chunks)
                print(f"  {rows_scanned:,} rows scanned, {kept:,} matched")
    finally:
        close()

    if kept_chunks:
        compounds = pd.concat(kept_chunks, ignore_index=True)
    else:
        compounds = pd.DataFrame(columns=KEEP_COLUMNS + ["matched_species"])

    stages = {
        "source_file": os.path.basename(str(bulk_path)),
        "rows_scanned": rows_scanned,
        "rows_matching_genus": rows_genus,
        "rows_matching_species": len(compounds),
    }

    if len(compounds):
        compounds = fill_missing_names(collapse_duplicates(compounds))
    stages["unique_compounds"] = len(compounds)
    stages["compounds_with_smiles"] = int(
        compounds["canonical_smiles"].notna().sum()
    ) if len(compounds) else 0
    return compounds, stages


def load_jamu_compounds(processed_dir, species_map=None, chunksize=50000):
    """Load the jamu compound table, scanning the bulk export only if needed.

    Writes ``herb_compounds.csv`` and ``herb_compounds_stages.json`` on the
    first run and reads both afterwards, so notebooks 04 and 06 work from the
    identical compound set and both can show the provenance counts. Delete the
    CSV after editing ``JAMU_SPECIES`` or the stale list will be reused.

    Returns ``(compounds DataFrame, stages dict)``.
    """
    compounds_path = os.path.join(processed_dir, "herb_compounds.csv")
    stages_path = os.path.join(processed_dir, "herb_compounds_stages.json")

    if os.path.exists(compounds_path):
        compounds = pd.read_csv(compounds_path)
        if os.path.exists(stages_path):
            with open(stages_path, encoding="utf-8") as handle:
                stages = json.load(handle)
        else:
            stages = {"source_file": "unrecorded (cached table)",
                      "unique_compounds": len(compounds)}
        stages["loaded_from_cache"] = True
        return compounds, stages

    bulk_path = find_bulk()
    print(f"scanning {os.path.basename(bulk_path)}, this takes a few minutes")
    compounds, stages = filter_bulk(bulk_path, species_map, chunksize)
    compounds.to_csv(compounds_path, index=False)
    with open(stages_path, "w", encoding="utf-8") as handle:
        json.dump(stages, handle, indent=2)
    stages["loaded_from_cache"] = False
    return compounds, stages


def species_counts(df):
    """Compounds per plant.

    A compound reported from two of the six plants counts under both, so the
    total exceeds the number of rows.
    """
    counts = {}
    for value in df["matched_species"]:
        for species in str(value).split("|"):
            if species:
                counts[species] = counts.get(species, 0) + 1
    return pd.Series(counts).sort_values(ascending=False)


def lookup_by_name(bulk_path, wanted_names, chunksize=50000):
    """Fetch specific COCONUT entries by exact (case-insensitive) name.

    Used for the literature reference compounds in notebook 04, so a control
    arrives with a COCONUT identifier and structure like every other row rather
    than being hand-entered. The match is exact, not substring: "piperine" as a
    substring would also return unrelated piperidine alkaloids. Where one name
    has several entries (stereochemistry, duplicate source records) the first
    is kept.
    """
    wanted = {str(name).strip().lower() for name in wanted_names}

    reader, close = open_bulk(bulk_path, chunksize, lambda c: c in KEEP_COLUMNS)

    hits = []
    try:
        for chunk in reader:
            if "name" not in chunk.columns:
                break
            lowered = chunk["name"].fillna("").str.strip().str.lower()
            found = chunk[lowered.isin(wanted)]
            if len(found):
                hits.append(found.copy())
    finally:
        close()

    if not hits:
        return pd.DataFrame(columns=KEEP_COLUMNS)

    matches = pd.concat(hits, ignore_index=True)
    lowered = matches["name"].str.strip().str.lower()
    return matches[~lowered.duplicated()].reset_index(drop=True)


def smiles_to_inchikey(smiles):
    """Convert a SMILES string to a standard InChIKey via RDKit.

    RDKit is imported lazily so the rest of coconut.py still runs on machines
    where RDKit is unavailable.
    """
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    return MolToInchiKey(mol)


def lookup_by_inchikey(bulk_path, wanted_keys, connectivity_only=True, chunksize=50000):
    """Fetch specific COCONUT entries by structure (standard InChIKey).

    COCONUT leaves the ``name`` column blank on many well-known natural
    products (including piperine, bergamottin and curcumin), so exact-name
    lookup drops compounds that are present in the database. Matching on the
    14-character InChIKey connectivity block finds the molecular skeleton
    regardless of naming or stereochemical notation while still returning
    COCONUT's own identifier, canonical_smiles and standard_inchi_key.

    ``wanted_keys`` may be a dict ``{label: inchikey_or_14char_block}`` or any
    iterable of InChIKey strings. When multiple COCONUT rows share a
    connectivity block, an exact full-key match is preferred, then a named
    entry, then the first identifier in sorted order.
    """
    if isinstance(wanted_keys, dict):
        items = [(str(label), str(k).strip().upper())
                 for label, k in wanted_keys.items() if k]
    else:
        items = [(str(k).strip().upper(), str(k).strip().upper())
                 for k in wanted_keys if k]

    out_cols = ["query_label", "standard_inchi_key"] + KEEP_COLUMNS
    if not items:
        return pd.DataFrame(columns=out_cols)

    def _key_part(ik):
        return ik.split("-")[0][:14] if connectivity_only else ik

    target_map = {}
    for label, full_key in items:
        token = _key_part(full_key)
        target_map.setdefault(token, []).append((label, full_key))
    wanted_tokens = set(target_map.keys())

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
        token = _key_part(full_key)
        sub = all_hits[all_hits["_token"] == token].copy()
        if not len(sub):
            continue
        sub["_exact"] = (sub["_ik_upper"] == full_key).astype(int)
        sub["_named"] = (
            sub["name"].notna() & (sub["name"].astype(str).str.strip() != "")
        ).astype(int)
        sub = sub.sort_values(
            ["_exact", "_named", "identifier"], ascending=[False, False, True]
        )
        best = sub.iloc[0].drop(
            labels=["_token", "_ik_upper", "_exact", "_named"]
        ).to_dict()
        best["query_label"] = label
        selected.append(best)

    if not selected:
        return pd.DataFrame(columns=out_cols)

    out = fill_missing_names(pd.DataFrame(selected))
    ordered = [c for c in out_cols if c in out.columns]
    return out[ordered].reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Filter the COCONUT bulk export to the six jamu species"
    )
    parser.add_argument("bulk_path", help="path to the COCONUT bulk csv or zip")
    parser.add_argument("out_csv", help="where to write the filtered compounds")
    parser.add_argument("--chunksize", type=int, default=50000)
    args = parser.parse_args()

    print(f"scanning {args.bulk_path}")
    jamu_compounds, stage_counts = filter_bulk(args.bulk_path, chunksize=args.chunksize)
    for stage, value in stage_counts.items():
        print(f"  {stage:24s} {value}")

    if len(jamu_compounds):
        print("\nper species:")
        print(species_counts(jamu_compounds).to_string())

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
    jamu_compounds.to_csv(args.out_csv, index=False)
    print(f"\nwrote {args.out_csv}")
