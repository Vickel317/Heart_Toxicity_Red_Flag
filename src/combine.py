"""The three-condition screen: which (jamu compound, drug) pairs are flagged.

A pair is on the hypothesised interaction path only if all three links hold:

    1. the jamu compound inhibits CYP3A4        predicted by Model A
    2. the drug is cleared by CYP3A4            measured, looked up
    3. the drug blocks hERG / prolongs QT       measured where available,
                                                otherwise predicted by Model B

Break any link and there is no route from the herb to the arrhythmia, which is
why this is a chain and not a score. Only condition 1 is ever predicted on the
herb side; conditions 2 and 3 prefer laboratory measurements.

Evaluation is structured around one fact: condition 1 and the domain gate
depend only on the compound, and conditions 2 and 3 only on the drug. So the
two sides are evaluated once each, and the tier of every pair follows from the
compound's state and the drug's state. ``run_screen`` therefore reports a tier
for all n_compounds x n_drugs pairs, not only for the flagged ones.

The two model probabilities are never multiplied. Random forest probabilities
are not calibrated, so a product reads like a joint risk and means nothing.
"""

import numpy as np
import pandas as pd

import applicability
from names import normalize_drug_name

# Probability bands. A model leg is a firm yes at or above HIGH_CONF, a firm no
# at or below LOW_CONF, and borderline in between.
HIGH_CONF = 0.70
LOW_CONF = 0.30

# Condition 1 and 3 answers (model legs).
YES = "yes"
NO = "no"
BORDERLINE = "borderline"

# Condition 2 answers (lookup leg). "not in table" is absence of evidence;
# "not substrate" is evidence of absence. They are not interchangeable.
SUBSTRATE = "substrate"
NOT_SUBSTRATE = "not substrate"
NOT_IN_TABLE = "not in table"

# Tiers.
HIGH = "High"
MEDIUM = "Medium"
UNKNOWN = "Unknown"
NOT_FLAGGED = None

# Integer codes for the tier grid, ordered by severity.
TIER_CODES = {NOT_FLAGGED: 0, UNKNOWN: 1, MEDIUM: 2, HIGH: 3}

# NOT_FLAGGED is None, which pandas turns into NaN inside a text column, so
# tables use this label for it instead.
NOT_FLAGGED_LABEL = "Not flagged"
TIER_LABEL_BY_CODE = {
    code: (NOT_FLAGGED_LABEL if tier is None else tier)
    for tier, code in TIER_CODES.items()
}
TIER_CODE_BY_LABEL = {label: code for code, label in TIER_LABEL_BY_CODE.items()}

# Provenance of condition 3.
SOURCE_QT_LIST = "qt list"
SOURCE_MODEL_B = "model b"

# Label attached to a measured condition 3. The original design used
# CredibleMeds clinical QT risk categories, which cannot be redistributed, so
# TDC's in vitro hERG blockade labels are used instead. A channel assay and a
# patient outcome are different kinds of evidence, so the substitution is
# recorded on every row rather than hidden.
HERG_MEASURED = "measured hERG block (TDC)"

OUTSIDE_DOMAIN = applicability.OUTSIDE


def confidence_band(probability):
    """Map a probability to YES, NO or BORDERLINE."""
    if probability >= HIGH_CONF:
        return YES
    if probability <= LOW_CONF:
        return NO
    return BORDERLINE


def _is_confident(probability):
    """True when a model leg's probability is a firm yes."""
    return probability is not None and not pd.isna(probability) and probability >= HIGH_CONF


def herb_inhibits_cyp3a4(herb_fp, model_a):
    """Condition 1 for one compound: Model A's probability and band."""
    row = np.asarray(herb_fp).reshape(1, -1)
    probability = float(model_a.predict_proba(row)[0, 1])
    return {
        "call": confidence_band(probability),
        "prob": probability,
        "source": "model a",
    }


def drug_is_cyp3a4_substrate(drug_name, substrate_table):
    """Condition 2 for one drug: a lookup, never a prediction.

    ``substrate_table`` maps a normalised drug name to its record; build it
    with ``build_substrate_lookup`` or ``lookups_from_panel``. A drug absent
    from the table returns NOT_IN_TABLE, which never counts as a link holding,
    because guessing here would invent a link in the chain.
    """
    key = normalize_drug_name(drug_name)
    record = substrate_table.get(key) if key else None
    if record is None:
        return {"call": NOT_IN_TABLE, "strength": None}

    # "strength" carries how firmly the source supports the call, and limits
    # how strongly a flagged pair may be stated.
    return {
        "call": SUBSTRATE,
        "strength": record.get("strength"),
        "matched_name": record.get("name"),
    }


def drug_blocks_herg(drug_name, drug_fp, model_b, qt_list):
    """Condition 3 for one drug: measured blockade if known, else Model B.

    The measured list is consulted first and a listed drug is never given a
    model probability, since a laboratory result outranks a prediction. With no
    structure and no listing the call is BORDERLINE with source "unavailable",
    rather than a prediction on a padded zero vector.
    """
    key = normalize_drug_name(drug_name)
    record = qt_list.get(key) if (key and qt_list is not None) else None
    if record is not None:
        return {
            "call": YES,
            "prob": None,
            "source": SOURCE_QT_LIST,
            "risk_category": record.get("risk_category"),
            "matched_name": record.get("name"),
        }

    if drug_fp is None or model_b is None:
        return {
            "call": BORDERLINE,
            "prob": None,
            "source": "unavailable",
            "risk_category": None,
        }

    row = np.asarray(drug_fp).reshape(1, -1)
    probability = float(model_b.predict_proba(row)[0, 1])
    return {
        "call": confidence_band(probability),
        "prob": probability,
        "source": SOURCE_MODEL_B,
        "risk_category": None,
    }


def tier_from_calls(domain_status, cond1_call, cond1_confident,
                    cond2_call, cond3_call, cond3_confident):
    """The tier rule, on plain values. Returns HIGH, MEDIUM, UNKNOWN or None.

    Checked in order:

    1. compound outside Model A's applicability domain -> UNKNOWN. This
       overrides everything: with no comparable training chemistry, condition 1
       is not weak evidence but absent evidence, and the drug-side links cannot
       substitute for a missing first link.
    2. any link actively refuted -> not flagged. A measured hERG non-blocker
       has no route to the arrhythmia however strong the other two links are.
       This is distinct from a link with no data.
    3. all three links firm, both model legs confident -> HIGH.
    4. two links firm, or all three with one borderline -> MEDIUM.
    5. otherwise -> not flagged.

    A borderline model leg counts as a weak hold, not a failure. That is what
    makes rule 4's second case reachable: the yes band and the confidence band
    share the 0.70 cut-off, so if borderline were a failure then "all three
    hold, one leg borderline" could never occur.

    The lookup leg has no weak form: NOT_IN_TABLE is a gap in the source, not a
    weak yes, so it never counts as holding.
    """
    if domain_status == OUTSIDE_DOMAIN:
        return UNKNOWN

    if cond1_call == NO or cond2_call == NOT_SUBSTRATE or cond3_call == NO:
        return NOT_FLAGGED

    firm = [cond1_call == YES, cond2_call == SUBSTRATE, cond3_call == YES]
    firm_count = sum(firm)

    if firm_count == 3:
        return HIGH if (cond1_confident and cond3_confident) else MEDIUM
    if firm_count == 2:
        return MEDIUM

    weak = [
        cond1_call in (YES, BORDERLINE),
        cond2_call == SUBSTRATE,
        cond3_call in (YES, BORDERLINE),
    ]
    if all(weak):
        return MEDIUM
    return NOT_FLAGGED


def assign_tier(cond1, cond2, cond3, domain_status):
    """Tier for one pair, from the three condition dicts.

    Condition 3 counts as confident when it came from the measured list, since
    a laboratory result is a stronger statement than any probability the models
    produce.
    """
    return tier_from_calls(
        domain_status=domain_status,
        cond1_call=cond1.get("call"),
        cond1_confident=_is_confident(cond1.get("prob")),
        cond2_call=cond2.get("call"),
        cond3_call=cond3.get("call"),
        cond3_confident=(cond3.get("source") == SOURCE_QT_LIST
                         or _is_confident(cond3.get("prob"))),
    )


def rank_score(prob_a, prob_b):
    """Ranking score for a pair: the weaker of the two model legs.

    Used only to order pairs inside one tier; it can never move a pair between
    tiers. ``prob_b`` is None when condition 3 was measured, which is the
    strongest form of that link, so the score is then Model A's probability
    alone.
    """
    if prob_a is None and prob_b is None:
        return 0.0
    if prob_b is None:
        return float(prob_a)
    if prob_a is None:
        return float(prob_b)
    return float(min(prob_a, prob_b))


def build_substrate_lookup(df, name_col="name", strength_col="strength"):
    """Build the condition 2 lookup: normalised name -> record."""
    lookup = {}
    for _position, row in df.iterrows():
        key = normalize_drug_name(row[name_col])
        if not key:
            continue
        lookup[key] = {
            "name": row[name_col],
            "strength": row[strength_col] if strength_col in df.columns else None,
        }
    return lookup


def build_qt_lookup(df, name_col="name", category_col="risk_category"):
    """Build the condition 3 measured lookup: normalised name -> record."""
    lookup = {}
    for _position, row in df.iterrows():
        key = normalize_drug_name(row[name_col])
        if not key:
            continue
        lookup[key] = {
            "name": row[name_col],
            "risk_category": row[category_col] if category_col in df.columns else None,
        }
    return lookup


def lookups_from_panel(panel):
    """Build both drug-side lookups from the single drug panel table.

    Conditions 2 and 3 are two columns of one table - ``strength``, present for
    every drug in the panel, and ``herg_measured``, true only where a hERG
    assay exists - so deriving both from one source removes any chance of them
    disagreeing about which drugs are in the screen.

    Returns ``(substrate lookup, measured hERG lookup)``.
    """
    measured = panel[panel["herg_measured"].astype(bool)].copy()
    measured["risk_category"] = HERG_MEASURED
    return build_substrate_lookup(panel), build_qt_lookup(measured)


def herb_condition_table(herb_df, herb_fps, herb_bits, model_a, domain):
    """Evaluate the herb side once per compound.

    Returns one row per compound with the domain verdict, the domain score,
    and condition 1. Model A is not run on compounds outside the domain: their
    tier is UNKNOWN regardless, and a probability that the tier logic discards
    tends to get quoted anyway. Their ``cond1_prob`` is NaN and ``cond1_call``
    is None.

    ``herb_bits`` must be the binary fingerprint matrix
    (``features.bits_from_matrix(herb_fps)``); ``herb_fps`` is the model
    matrix. See ``applicability`` for why they are not interchangeable.
    """
    herb_df = herb_df.reset_index(drop=True)
    herb_fps = np.asarray(herb_fps)
    if herb_bits is None:
        herb_bits = herb_fps

    verdicts, domain_scores = applicability.check_molecules(herb_bits, domain)
    inside = np.array([verdict == applicability.INSIDE for verdict in verdicts])

    probabilities = np.full(len(herb_df), np.nan)
    if inside.any():
        probabilities[inside] = model_a.predict_proba(herb_fps[inside])[:, 1]

    calls = [
        confidence_band(probability) if is_inside else None
        for probability, is_inside in zip(probabilities, inside)
    ]

    table = pd.DataFrame({
        "herb_identifier": herb_df.get("identifier", pd.Series(herb_df.index)),
        "herb_name": herb_df.get("name", pd.Series(herb_df.index)),
        "domain_status": verdicts,
        "domain_score": np.asarray(domain_scores, dtype=float),
        "cond1_call": calls,
        "cond1_prob": probabilities,
    })
    # Only the matched jamu species are carried through. COCONUT's raw
    # organisms field lists every species the compound was ever reported from,
    # often over a hundred, which makes any downstream table unreadable.
    if "matched_species" in herb_df.columns:
        table["herb_species"] = herb_df["matched_species"].values
    return table


def drug_condition_table(drug_df, drug_fps, model_b, substrate_table, qt_list):
    """Evaluate the drug side once per drug.

    Returns one row per drug with conditions 2 and 3, including which source
    condition 3 came from. ``drug_fps`` entries may be None, for a drug whose
    structure RDKit could not parse.
    """
    drug_df = drug_df.reset_index(drop=True)

    rows = []
    for position, drug_name in enumerate(drug_df["name"]):
        cond2 = drug_is_cyp3a4_substrate(drug_name, substrate_table)
        fingerprint = None if drug_fps is None else drug_fps[position]
        cond3 = drug_blocks_herg(drug_name, fingerprint, model_b, qt_list)
        rows.append({
            "drug": drug_name,
            "cond2_call": cond2["call"],
            "cond2_strength": cond2.get("strength"),
            "cond3_call": cond3["call"],
            "cond3_prob": cond3.get("prob"),
            "cond3_source": cond3.get("source"),
            "cond3_risk_category": cond3.get("risk_category"),
        })
    return pd.DataFrame(rows)


def tier_grid(herb_conditions, drug_conditions):
    """Tier code for every (compound, drug) pair.

    Returns an ``(n_compounds, n_drugs)`` int8 array of ``TIER_CODES`` values,
    so a full 1,861 x 342 screen is under a megabyte.

    The tier depends only on each side's condition state, so the rule is
    evaluated once per distinct (compound state, drug state) combination - a
    handful in practice - and the result expanded to the full grid. That is the
    same answer a pair-by-pair loop gives, computed from the small number of
    cases that actually differ.
    """
    herb_keys = list(zip(
        herb_conditions["domain_status"],
        herb_conditions["cond1_call"],
        [_is_confident(p) for p in herb_conditions["cond1_prob"]],
    ))
    drug_keys = list(zip(
        drug_conditions["cond2_call"],
        drug_conditions["cond3_call"],
        [source == SOURCE_QT_LIST or _is_confident(prob)
         for source, prob in zip(drug_conditions["cond3_source"],
                                 drug_conditions["cond3_prob"])],
    ))

    unique_herb = {key: index for index, key in enumerate(dict.fromkeys(herb_keys))}
    unique_drug = {key: index for index, key in enumerate(dict.fromkeys(drug_keys))}

    lookup = np.empty((len(unique_herb), len(unique_drug)), dtype=np.int8)
    for (status, cond1_call, cond1_confident), herb_index in unique_herb.items():
        for (cond2_call, cond3_call, cond3_confident), drug_index in unique_drug.items():
            tier = tier_from_calls(
                domain_status=status,
                cond1_call=cond1_call,
                cond1_confident=cond1_confident,
                cond2_call=cond2_call,
                cond3_call=cond3_call,
                cond3_confident=cond3_confident,
            )
            lookup[herb_index, drug_index] = TIER_CODES[tier]

    herb_index = np.array([unique_herb[key] for key in herb_keys])
    drug_index = np.array([unique_drug[key] for key in drug_keys])
    return lookup[np.ix_(herb_index, drug_index)]


def compound_ledger(herb_conditions, grid):
    """One row per compound covering every drug it was paired with.

    This is the complete accounting: each compound appears exactly once,
    whether it was flagged, refuted or Unknown, with how many of the drugs in
    the panel fall into each tier and the best tier it reached. ``outcome``
    collapses that into one label, so the rows sum to the number of compounds
    screened with nothing dropped.
    """
    n_drugs = grid.shape[1]
    counts = {
        tier: (grid == code).sum(axis=1)
        for tier, code in TIER_CODES.items()
    }
    best_code = grid.max(axis=1)

    ledger = herb_conditions.copy()
    ledger["pairs_evaluated"] = n_drugs
    ledger["high_pairs"] = counts[HIGH]
    ledger["medium_pairs"] = counts[MEDIUM]
    ledger["unknown_pairs"] = counts[UNKNOWN]
    ledger["not_flagged_pairs"] = counts[NOT_FLAGGED]
    ledger["best_tier"] = [TIER_LABEL_BY_CODE[int(code)] for code in best_code]

    outcomes = []
    for status, best, call in zip(ledger["domain_status"], ledger["best_tier"],
                                  ledger["cond1_call"]):
        if status == OUTSIDE_DOMAIN:
            outcomes.append("Unknown: outside Model A's domain")
        elif best == HIGH:
            outcomes.append("High tier with at least one drug")
        elif best == MEDIUM:
            outcomes.append("Medium tier only")
        elif call == NO:
            outcomes.append("Not flagged: predicted non-inhibitor")
        else:
            outcomes.append("Not flagged: no drug completed the chain")
    ledger["outcome"] = outcomes
    return ledger


def flagged_pairs(herb_conditions, drug_conditions, grid, keep_tiers=(HIGH, MEDIUM)):
    """Expand the tier grid into one row per pair, for the tiers requested.

    ``keep_tiers=None`` returns every pair, which is n_compounds x n_drugs rows
    and is only practical for small inputs; the per-compound counts in
    ``compound_ledger`` cover the full grid without materialising it.
    """
    if keep_tiers is None:
        keep_codes = set(TIER_CODES.values())
    else:
        keep_codes = {
            TIER_CODES[tier] if tier in TIER_CODES else TIER_CODE_BY_LABEL[tier]
            for tier in keep_tiers
        }

    mask = np.isin(grid, sorted(keep_codes))
    herb_rows, drug_rows = np.nonzero(mask)
    codes = grid[herb_rows, drug_rows]

    herb_side = herb_conditions.iloc[herb_rows].reset_index(drop=True)
    drug_side = drug_conditions.iloc[drug_rows].reset_index(drop=True)
    pairs = pd.concat([herb_side, drug_side], axis=1)
    pairs["tier"] = [TIER_LABEL_BY_CODE[int(code)] for code in codes]

    # The weaker of the two model legs. np.fmin ignores a NaN leg, which is a
    # measured condition 3 or an unscored compound, and both NaN means neither
    # leg has a probability to rank on.
    weaker = np.fmin(pairs["cond1_prob"].to_numpy(dtype=float),
                     pairs["cond3_prob"].to_numpy(dtype=float))
    pairs["rank_score"] = np.nan_to_num(weaker, nan=0.0)

    pairs = pairs.assign(_severity=codes).sort_values(
        ["_severity", "rank_score"], ascending=[False, False]
    ).drop(columns="_severity")
    return pairs.reset_index(drop=True)


def run_screen(herb_df, drug_df, model_a, model_b, substrate_table, qt_list, domain,
               herb_fps, herb_bits=None, drug_fps=None, keep_tiers=(HIGH, MEDIUM)):
    """Run the whole screen and report on every compound and every pair.

    Returns a dict with:

    ``herb_conditions``  one row per compound: domain verdict and condition 1
    ``drug_conditions``  one row per drug: conditions 2 and 3
    ``tier_grid``        tier code for all n_compounds x n_drugs pairs
    ``compounds``        the complete per-compound ledger, nothing dropped
    ``pairs``            pair rows for ``keep_tiers`` only
    ``totals``           pair counts per tier over the whole grid

    Inputs: ``herb_fps`` is the model feature matrix for the compounds,
    ``herb_bits`` the binary fingerprints for the domain gate (derived with
    ``features.bits_from_matrix`` if omitted), and ``drug_fps`` a list aligned
    with ``drug_df`` whose entries may be None.
    """
    herb_conditions = herb_condition_table(herb_df, herb_fps, herb_bits, model_a, domain)
    drug_conditions = drug_condition_table(
        drug_df, drug_fps, model_b, substrate_table, qt_list
    )
    grid = tier_grid(herb_conditions, drug_conditions)

    return {
        "herb_conditions": herb_conditions,
        "drug_conditions": drug_conditions,
        "tier_grid": grid,
        "compounds": compound_ledger(herb_conditions, grid),
        "pairs": flagged_pairs(herb_conditions, drug_conditions, grid, keep_tiers),
        "totals": {
            label: int((grid == code).sum())
            for code, label in TIER_LABEL_BY_CODE.items()
        },
    }
