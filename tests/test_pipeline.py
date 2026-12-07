"""Unit tests for the parts of the pipeline that do not require RDKit.

RDKit's compiled extensions are blocked by Windows Smart App Control on the
development machine, so features.py and explain.py are not exercised here.
Everything downstream of a fingerprint is numpy, scipy and sklearn, and that is
what these tests cover, using synthetic sparse binary fingerprints of the same
shape and density RDKit produces (1024 bits, ~50 set).

    python -m pytest tests/ -q
    python tests/test_pipeline.py
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

import applicability
import benchmark
import coconut
import combine
import names
import stats

RNG = np.random.default_rng(42)
FP_SIZE = 1024
BITS_SET = 50


def random_fps(n, size=FP_SIZE, bits=BITS_SET, rng=RNG):
    """n independent sparse 0/1 rows, mutually dissimilar."""
    fps = np.zeros((n, size), dtype=np.uint8)
    for row in range(n):
        fps[row, rng.choice(size, size=bits, replace=False)] = 1
    return fps


def clustered_fps(n, size=FP_SIZE, bits=BITS_SET, shared=40, rng=RNG):
    """n rows sharing a common core, so they are mutually similar.

    The core is drawn from a fixed seed rather than the caller's rng, otherwise
    two calls with different seeds would produce two unrelated clusters instead
    of members of one cluster.
    """
    core = np.random.default_rng(0).choice(size, size=shared, replace=False)
    fps = np.zeros((n, size), dtype=np.uint8)
    for row in range(n):
        fps[row, core] = 1
        extra = rng.choice(np.setdiff1d(np.arange(size), core),
                           size=bits - shared, replace=False)
        fps[row, extra] = 1
    return fps


# ---------------------------------------------------------------- applicability

def test_tanimoto_known_values():
    a = np.array([1, 1, 0, 0])
    b = np.array([1, 0, 1, 0])
    # shared 1, union 2 + 2 - 1 = 3
    assert abs(applicability.tanimoto(a, b) - 1 / 3) < 1e-9
    assert applicability.tanimoto(a, a) == 1.0
    assert applicability.tanimoto(np.array([1, 0]), np.array([0, 1])) == 0.0
    # Two empty fingerprints: defined as 0.0 so no nan can reach the percentile.
    assert applicability.tanimoto(np.zeros(4), np.zeros(4)) == 0.0
    print("  tanimoto known values OK")


def test_tanimoto_matrix_matches_scalar():
    a = random_fps(12)
    b = random_fps(9)
    matrix = applicability.tanimoto_matrix(a, b)
    assert matrix.shape == (12, 9)
    for i in range(12):
        for j in range(9):
            expected = applicability.tanimoto(a[i], b[j])
            assert abs(matrix[i, j] - expected) < 1e-6, (i, j, matrix[i, j], expected)
    print("  tanimoto_matrix matches the scalar version on every cell OK")


def test_tanimoto_matrix_handles_empty_row():
    empty = np.zeros((1, FP_SIZE), dtype=np.uint8)
    matrix = applicability.tanimoto_matrix(empty, random_fps(3))
    assert not np.isnan(matrix).any()
    assert (matrix == 0).all()
    print("  all-zero fingerprint gives 0.0, not nan OK")


def test_fit_domain_floor_and_shape():
    domain = applicability.fit_domain(random_fps(200))
    assert 0.0 <= domain["floor"] <= 1.0
    assert domain["train_densities"].shape == (200,)
    assert domain["k"] == applicability.K_NEIGHBOURS
    # The floor is the 5th percentile, so ~5% of training sits below it.
    below = (domain["train_densities"] < domain["floor"]).mean()
    assert 0.0 <= below <= 0.10, below
    print(f"  fit_domain floor={domain['floor']:.4f}, {below:.1%} of train below OK")


def test_fit_domain_excludes_self():
    # Identical training molecules: self-similarity is 1.0 for all of them, so
    # this checks a duplicate-heavy set does not crash and the floor stays in
    # range rather than checking the diagonal directly.
    domain = applicability.fit_domain(np.tile(random_fps(1), (20, 1)))
    assert abs(domain["floor"] - 1.0) < 1e-6
    print("  identical training set gives floor 1.0 OK")


def test_domain_rejects_dissimilar_molecule():
    domain = applicability.fit_domain(clustered_fps(150))
    inside = clustered_fps(1, rng=np.random.default_rng(7))
    outside = random_fps(1, rng=np.random.default_rng(99))

    assert applicability.check_molecule(inside[0], domain) == applicability.INSIDE
    assert applicability.check_molecule(outside[0], domain) == applicability.OUTSIDE
    print("  domain accepts a similar molecule and rejects a dissimilar one OK")


def test_check_molecules_batch_matches_single():
    domain = applicability.fit_domain(clustered_fps(80))
    queries = np.vstack([clustered_fps(5, rng=np.random.default_rng(3)),
                         random_fps(5, rng=np.random.default_rng(4))])
    verdicts, scores = applicability.check_molecules(queries, domain)
    for position in range(len(queries)):
        assert verdicts[position] == applicability.check_molecule(
            queries[position], domain
        )
    assert scores.shape == (10,)
    print("  batch domain check agrees with the single-molecule version OK")


def test_domain_save_load_roundtrip():
    import tempfile
    domain = applicability.fit_domain(random_fps(50))
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "domain.npz")
        applicability.save_domain(domain, path)
        loaded = applicability.load_domain(path)
    assert abs(loaded["floor"] - domain["floor"]) < 1e-6
    assert np.array_equal(loaded["X_train"], domain["X_train"])
    assert loaded["k"] == domain["k"]
    print("  domain save/load round trip OK")


# ------------------------------------------------------------------- statistics

def test_fisher_direction():
    # Motif in 18 of 20 positives and 2 of 20 negatives: strongly enriched.
    motif = np.array([1] * 18 + [0] * 2 + [1] * 2 + [0] * 18)
    labels = np.array([1] * 20 + [0] * 20)
    result = stats.motif_enrichment(motif, labels)
    assert result["odds_ratio"] > 1
    assert result["p_value"] < 0.001
    assert result["present_pos"] == 18
    assert result["present_neg"] == 2
    assert result["absent_pos"] == 2
    assert result["absent_neg"] == 18

    # The same motif depleted among positives must give an odds ratio below 1.
    flipped = stats.motif_enrichment(1 - motif, labels)
    assert flipped["odds_ratio"] < 1
    print(f"  Fisher direction OK (OR={result['odds_ratio']:.1f}, "
          f"p={result['p_value']:.2e})")


def test_fisher_no_association():
    result = stats.motif_enrichment(np.array([1, 0] * 50),
                                    np.array([1] * 50 + [0] * 50))
    assert result["p_value"] > 0.5
    print(f"  Fisher on no association gives p={result['p_value']:.2f} OK")


def test_bh_against_scipy():
    # Compared against scipy rather than against hand arithmetic, so an error
    # in the step-up logic cannot agree with itself.
    from scipy.stats import false_discovery_control
    pvalues = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205,
                        0.212, 0.216, 0.222, 0.44, 0.58, 0.75, 0.81])
    mine, _significant = stats.benjamini_hochberg(pvalues)
    theirs = false_discovery_control(pvalues, method="bh")
    assert np.allclose(mine, theirs), (mine, theirs)
    print("  Benjamini-Hochberg matches scipy.stats.false_discovery_control OK")


def test_bh_is_monotone_and_order_preserving():
    pvalues = np.random.default_rng(1).random(200)
    adjusted, _significant = stats.benjamini_hochberg(pvalues, alpha=0.05)
    order = np.argsort(pvalues)
    assert np.all(np.diff(adjusted[order]) >= -1e-12)
    assert adjusted.shape == pvalues.shape
    assert np.all(adjusted >= pvalues - 1e-12)
    assert adjusted.max() <= 1.0
    print("  BH adjusted values are monotone, clipped to 1, in original order OK")


def test_bh_empty():
    adjusted, significant = stats.benjamini_hochberg([])
    assert adjusted.shape == (0,)
    assert significant.shape == (0,)
    print("  BH on an empty list OK")


def test_enrichment_table():
    # Bit 0 carries the signal, bits 1-29 are noise.
    n = 400
    matrix = RNG.integers(0, 2, size=(n, 30)).astype(np.uint8)
    labels = np.zeros(n, dtype=int)
    labels[:200] = 1
    matrix[:200, 0] = 1
    matrix[200:, 0] = 0

    table = stats.enrichment_table(matrix, labels, range(30))
    assert len(table) == 30
    assert table.loc[0, "bit"] == 0
    assert table.loc[0, "significant"]
    assert (table["n_tests"] == 30).all()
    assert (table["p_adjusted"] >= table["p_value"] - 1e-12).all()
    n_sig_noise = int(table[table["bit"] != 0]["significant"].sum())
    assert n_sig_noise <= 2, n_sig_noise
    print(f"  enrichment_table ranks the planted bit first, "
          f"{n_sig_noise}/29 noise bits significant OK")


# ------------------------------------------------------------ name normalising

def test_normalize_drug_name():
    cases = {
        "Amiodarone": "amiodarone",
        "  AMIODARONE  ": "amiodarone",
        "Amiodarone Hydrochloride": "amiodarone",
        "amiodarone hcl": "amiodarone",
        "Amiodarone hydrochloride monohydrate": "amiodarone",
        "Erythromycin (oral)": "erythromycin",
        "Dofetilide [Tikosyn]": "dofetilide",
        "co-trimoxazole": "co trimoxazole",
        "Quinidine sulfate": "quinidine",
        "": "",
        None: "",
    }
    for raw, expected in cases.items():
        got = names.normalize_drug_name(raw)
        assert got == expected, f"{raw!r} -> {got!r}, expected {expected!r}"
    print("  drug name normalisation OK on all cases")


def test_normalize_keeps_leading_salt():
    # A leading salt word is part of the name as the source writes it.
    assert names.normalize_drug_name("Sodium valproate") == "sodium valproate"
    print("  leading salt word is preserved OK")


def test_match_report():
    report = names.match_report(
        ["Amiodarone HCl", "Erythromycin", "Simvastatin"],
        ["amiodarone", "Erythromycin (oral)", "Quinidine"],
    )
    assert report["matched"] == ["amiodarone", "erythromycin"]
    assert report["left_only"] == ["simvastatin"]
    assert report["right_only"] == ["quinidine"]
    print("  match_report separates matched from unmatched names OK")


# ------------------------------------------------------------------ tier logic

def cond1(call, prob):
    return {"call": call, "prob": prob, "source": "model a"}


def cond2(call, strength=None):
    return {"call": call, "strength": strength}


def cond3_model(call, prob):
    return {"call": call, "prob": prob, "source": combine.SOURCE_MODEL_B}


def cond3_measured():
    return {"call": combine.YES, "prob": None,
            "source": combine.SOURCE_QT_LIST, "risk_category": "measured block"}


def test_lookups_from_panel():
    # Both drug-side lookups come from one table: the substrate leg covers
    # every panel drug, the hERG leg only the measured ones.
    panel = pd.DataFrame({
        "name": ["amiodarone", "midazolam", "ibuprofen"],
        "strength": ["measured substrate"] * 3,
        "herg_measured": [True, False, False],
    })
    substrates, herg = combine.lookups_from_panel(panel)

    assert len(substrates) == 3
    assert len(herg) == 1
    assert combine.drug_is_cyp3a4_substrate(
        "Midazolam", substrates)["call"] == combine.SUBSTRATE

    measured = combine.drug_blocks_herg("amiodarone", None, None, herg)
    assert measured["call"] == combine.YES
    assert measured["source"] == combine.SOURCE_QT_LIST
    assert measured["prob"] is None

    # A panel drug with no hERG measurement would fall through to Model B,
    # which is absent here, so it reports unavailable rather than guessing.
    unmeasured = combine.drug_blocks_herg("midazolam", None, None, herg)
    assert unmeasured["source"] == "unavailable"
    print("  one panel table yields both drug-side lookups OK")


def test_confidence_band():
    assert combine.confidence_band(0.95) == combine.YES
    assert combine.confidence_band(combine.HIGH_CONF) == combine.YES
    assert combine.confidence_band(0.5) == combine.BORDERLINE
    assert combine.confidence_band(combine.LOW_CONF) == combine.NO
    assert combine.confidence_band(0.0) == combine.NO
    print("  confidence bands split at 0.30 and 0.70 inclusive OK")


def test_tier_domain_gate_wins():
    # All three legs say yes, but the compound is outside the domain.
    tier = combine.assign_tier(
        cond1(combine.YES, 0.95), cond2(combine.SUBSTRATE), cond3_measured(),
        combine.OUTSIDE_DOMAIN,
    )
    assert tier == combine.UNKNOWN
    print("  domain gate overrides three confident yes legs OK")


def test_tier_high():
    assert combine.assign_tier(
        cond1(combine.YES, 0.91), cond2(combine.SUBSTRATE),
        cond3_model(combine.YES, 0.88), applicability.INSIDE,
    ) == combine.HIGH
    # A measured condition 3 counts as confident without a probability.
    assert combine.assign_tier(
        cond1(combine.YES, 0.91), cond2(combine.SUBSTRATE), cond3_measured(),
        applicability.INSIDE,
    ) == combine.HIGH
    print("  High tier for three firm legs, model leg or measured leg OK")


def test_tier_medium_two_of_three():
    assert combine.assign_tier(
        cond1(combine.YES, 0.91), cond2(combine.NOT_IN_TABLE), cond3_measured(),
        applicability.INSIDE,
    ) == combine.MEDIUM
    print("  Medium tier for two of three OK")


def test_tier_medium_borderline_leg():
    # Unreachable branch if a borderline leg is not treated as a weak hold.
    assert combine.assign_tier(
        cond1(combine.BORDERLINE, 0.55), cond2(combine.SUBSTRATE),
        cond3_measured(), applicability.INSIDE,
    ) == combine.MEDIUM
    assert combine.assign_tier(
        cond1(combine.YES, 0.80), cond2(combine.SUBSTRATE),
        cond3_model(combine.BORDERLINE, 0.5), applicability.INSIDE,
    ) == combine.MEDIUM
    print("  Medium tier when all three hold but one leg is borderline OK")


def test_tier_high_needs_both_legs_confident():
    # Both calls are firm yes, but leg 1 sits below the confidence cut-off,
    # which is impossible through confidence_band and so is tested directly.
    assert combine.tier_from_calls(
        domain_status=applicability.INSIDE,
        cond1_call=combine.YES, cond1_confident=False,
        cond2_call=combine.SUBSTRATE,
        cond3_call=combine.YES, cond3_confident=True,
    ) == combine.MEDIUM
    print("  three firm legs with one unconfident leg give Medium OK")


def test_tier_not_flagged():
    assert combine.assign_tier(
        cond1(combine.NO, 0.05), cond2(combine.SUBSTRATE),
        cond3_model(combine.NO, 0.1), applicability.INSIDE,
    ) == combine.NOT_FLAGGED
    assert combine.assign_tier(
        cond1(combine.NO, 0.02), cond2(combine.NOT_SUBSTRATE),
        cond3_model(combine.NO, 0.02), applicability.INSIDE,
    ) == combine.NOT_FLAGGED
    print("  not flagged when fewer than two legs hold OK")


def test_tier_refuted_leg_breaks_the_chain():
    # A measured hERG non-blocker with a confident inhibitor and a real
    # substrate record: two legs hold but the third is refuted, not missing,
    # so the chain is broken. Contrast test_tier_medium_two_of_three, where the
    # third leg is "not in table", a gap in the source.
    assert combine.assign_tier(
        cond1(combine.YES, 0.95), cond2(combine.SUBSTRATE),
        cond3_model(combine.NO, 0.02), applicability.INSIDE,
    ) == combine.NOT_FLAGGED
    assert combine.assign_tier(
        cond1(combine.YES, 0.95), cond2(combine.NOT_SUBSTRATE), cond3_measured(),
        applicability.INSIDE,
    ) == combine.NOT_FLAGGED
    print("  a refuted leg breaks the chain, no Medium by two-of-three OK")


def test_tier_lookup_has_no_weak_form():
    # "not in table" is a gap in the substrate source, never a weak yes.
    assert combine.assign_tier(
        cond1(combine.BORDERLINE, 0.5), cond2(combine.NOT_IN_TABLE),
        cond3_model(combine.BORDERLINE, 0.5), applicability.INSIDE,
    ) == combine.NOT_FLAGGED
    print("  'not in table' never counts as a hold OK")


def test_rank_score_is_min_not_product():
    assert combine.rank_score(0.9, 0.8) == 0.8
    assert combine.rank_score(0.8, 0.9) == 0.8
    assert combine.rank_score(0.9, 0.8) != 0.9 * 0.8
    # A measured condition 3 leaves prob_b as None: leg A alone is used.
    assert combine.rank_score(0.9, None) == 0.9
    assert combine.rank_score(None, 0.4) == 0.4
    assert combine.rank_score(None, None) == 0.0
    print("  rank_score is the weakest leg, never the product OK")


def test_rank_score_never_exceeds_either_leg():
    rng = np.random.default_rng(5)
    for _ in range(500):
        a, b = rng.random(2)
        score = combine.rank_score(a, b)
        assert score <= a + 1e-12 and score <= b + 1e-12
    print("  rank_score never exceeds either leg OK")


# ------------------------------------------------------------- lookups + screen

def test_substrate_lookup():
    lookup = combine.build_substrate_lookup(pd.DataFrame({
        "name": ["Simvastatin", "Midazolam (oral)", "Amiodarone HCl"],
        "strength": ["sensitive", "sensitive", "moderate"],
    }))
    assert combine.drug_is_cyp3a4_substrate(
        "simvastatin", lookup)["call"] == combine.SUBSTRATE
    assert combine.drug_is_cyp3a4_substrate(
        "Midazolam", lookup)["call"] == combine.SUBSTRATE
    assert combine.drug_is_cyp3a4_substrate(
        "amiodarone", lookup)["strength"] == "moderate"
    assert combine.drug_is_cyp3a4_substrate(
        "aspirin", lookup)["call"] == combine.NOT_IN_TABLE
    assert combine.drug_is_cyp3a4_substrate("", lookup)["call"] == combine.NOT_IN_TABLE
    print("  substrate lookup matches across salt forms and brackets OK")


def test_measured_herg_beats_model():
    qt_lookup = combine.build_qt_lookup(
        pd.DataFrame({"name": ["Amiodarone"], "risk_category": ["measured block"]})
    )

    class AlwaysNegative:
        def predict_proba(self, rows):
            return np.array([[0.99, 0.01]])

    result = combine.drug_blocks_herg("amiodarone hcl", np.zeros(FP_SIZE),
                                      AlwaysNegative(), qt_lookup)
    assert result["call"] == combine.YES
    assert result["source"] == combine.SOURCE_QT_LIST
    assert result["prob"] is None
    assert result["risk_category"] == "measured block"
    print("  a measured hERG result overrides a negative Model B prediction OK")


def test_drug_blocks_herg_falls_back_to_model():
    qt_lookup = combine.build_qt_lookup(
        pd.DataFrame({"name": [], "risk_category": []})
    )

    class AlwaysPositive:
        def predict_proba(self, rows):
            return np.array([[0.09, 0.91]])

    result = combine.drug_blocks_herg("sometrandomdrug", np.zeros(FP_SIZE),
                                      AlwaysPositive(), qt_lookup)
    assert result["call"] == combine.YES
    assert result["source"] == combine.SOURCE_MODEL_B
    assert abs(result["prob"] - 0.91) < 1e-9
    print("  unlisted drug falls back to Model B OK")


def test_drug_blocks_herg_no_fingerprint():
    result = combine.drug_blocks_herg("unknown", None, None, {})
    assert result["prob"] is None
    assert result["source"] == "unavailable"
    print("  missing SMILES reports unavailable rather than inventing a number OK")


def _toy_screen(keep_tiers=(combine.HIGH, combine.MEDIUM)):
    """Build a small but realistic screen: 3 compounds x 2 drugs.

    Real sklearn models fitted on synthetic fingerprints, so predict_proba
    behaves as it does in the notebooks. Compounds 1 and 2 are inside the
    domain and carry the signal bit; compound 3 is far outside.
    """
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(11)
    train = clustered_fps(300, rng=rng)
    labels = np.zeros(300, dtype=int)
    train[:150, 0] = 1
    train[150:, 0] = 0
    labels[:150] = 1

    model_a = RandomForestClassifier(n_estimators=50, random_state=0).fit(train, labels)
    model_b = RandomForestClassifier(n_estimators=50, random_state=1).fit(train, labels)
    domain = applicability.fit_domain(train)

    herb_fps = np.vstack([
        clustered_fps(2, rng=np.random.default_rng(21)),
        random_fps(1, rng=np.random.default_rng(22)),
    ])
    herb_fps[0, 0] = 1
    herb_fps[1, 0] = 1
    herb_df = pd.DataFrame({
        "identifier": ["CNP1", "CNP2", "CNP3"],
        "name": ["curcumin", "gingerol", "unfamiliar scaffold"],
        "matched_species": ["Curcuma longa", "Zingiber officinale", "Curcuma longa"],
    })

    drug_df = pd.DataFrame({"name": ["Simvastatin", "Aspirin"]})
    substrates = combine.build_substrate_lookup(
        pd.DataFrame({"name": ["Simvastatin"], "strength": ["sensitive"]})
    )
    qt_lookup = combine.build_qt_lookup(
        pd.DataFrame({"name": ["Simvastatin"], "risk_category": ["measured block"]})
    )

    return combine.run_screen(
        herb_df, drug_df, model_a, model_b, substrates, qt_lookup, domain,
        herb_fps=herb_fps, drug_fps=None, keep_tiers=keep_tiers,
    )


def test_screen_end_to_end():
    pairs = _toy_screen()["pairs"]

    assert isinstance(pairs, pd.DataFrame)
    assert len(pairs) > 0
    # High before Medium, never interleaved.
    ranks = [{combine.HIGH: 0, combine.MEDIUM: 1}[tier] for tier in pairs["tier"]]
    assert ranks == sorted(ranks), ranks
    # rank_score descends inside each tier.
    for tier, group in pairs.groupby("tier"):
        scores = group["rank_score"].tolist()
        assert scores == sorted(scores, reverse=True), (tier, scores)
    # The out-of-domain compound never appears in the flagged output.
    assert "CNP3" not in set(pairs["herb_identifier"])
    print(f"  screen end to end OK ({len(pairs)} pairs flagged, "
          f"tiers {sorted(set(pairs['tier']))})")


def test_run_screen_accounts_for_every_pair():
    # The headline property the write-up depends on: every compound-drug pair
    # receives exactly one tier, and nothing is silently dropped.
    result = _toy_screen()
    grid = result["tier_grid"]

    assert grid.shape == (3, 2)
    assert sum(result["totals"].values()) == grid.size == 6
    assert set(result["totals"]) == {
        combine.HIGH, combine.MEDIUM, combine.UNKNOWN, combine.NOT_FLAGGED_LABEL
    }

    ledger = result["compounds"]
    assert len(ledger) == 3
    per_compound = (ledger["high_pairs"] + ledger["medium_pairs"]
                    + ledger["unknown_pairs"] + ledger["not_flagged_pairs"])
    assert (per_compound == ledger["pairs_evaluated"]).all()
    assert int(per_compound.sum()) == grid.size
    print("  run_screen tiers all 6 pairs and the ledger reconciles OK")


def test_ledger_labels_out_of_domain_compound():
    ledger = _toy_screen()["compounds"].set_index("herb_identifier")
    row = ledger.loc["CNP3"]
    assert row["domain_status"] == applicability.OUTSIDE
    assert row["best_tier"] == combine.UNKNOWN
    assert row["outcome"].startswith("Unknown")
    # Model A must not have been run outside the domain.
    assert pd.isna(row["cond1_prob"])
    assert row["unknown_pairs"] == 2
    print("  the out-of-domain compound is Unknown with no Model A number OK")


def test_keep_tiers_selects_rows_without_changing_tiers():
    # keep_tiers is a filter on the output only; it must not alter any verdict.
    full = _toy_screen(keep_tiers=None)
    unknown_only = _toy_screen(keep_tiers=(combine.UNKNOWN,))

    assert len(full["pairs"]) == full["tier_grid"].size
    assert np.array_equal(full["tier_grid"], unknown_only["tier_grid"])
    assert set(unknown_only["pairs"]["tier"]) == {combine.UNKNOWN}
    assert len(unknown_only["pairs"]) == full["totals"][combine.UNKNOWN]
    print("  keep_tiers filters the pair table without changing tiers OK")


def test_tier_grid_matches_pairwise_evaluation():
    # The grid is computed on distinct condition states and expanded. This
    # checks it against a direct pair-by-pair application of the rule.
    result = _toy_screen(keep_tiers=None)
    herb_conditions = result["herb_conditions"]
    drug_conditions = result["drug_conditions"]
    grid = result["tier_grid"]

    for i, herb in herb_conditions.iterrows():
        for j, drug in drug_conditions.iterrows():
            expected = combine.assign_tier(
                {"call": herb["cond1_call"], "prob": herb["cond1_prob"]},
                {"call": drug["cond2_call"]},
                {"call": drug["cond3_call"], "prob": drug["cond3_prob"],
                 "source": drug["cond3_source"]},
                herb["domain_status"],
            )
            label = expected if expected is not None else combine.NOT_FLAGGED_LABEL
            assert combine.TIER_LABEL_BY_CODE[int(grid[i, j])] == label, (i, j)
    print("  tier_grid agrees with pair-by-pair assign_tier on every cell OK")


# ----------------------------------------- structure lookup & benchmarking M11

def test_coconut_lookup_by_inchikey_connectivity_and_preference():
    import tempfile

    rows = pd.DataFrame([
        {
            "identifier": "CNP0000001.1",
            "canonical_smiles": "CCO",
            "standard_inchi_key": "MXXWOMGUGJBKIW-AAAAAAAAAA-N",
            "name": "",
            "molecular_weight": "285.3",
            "alogp": "3.0",
            "np_classifier_pathway": "Alkaloids",
            "np_classifier_superclass": "",
            "np_classifier_class": "",
            "organisms": "Piper nigrum",
        },
        {
            "identifier": "CNP0000001.2",
            "canonical_smiles": "CCO",
            "standard_inchi_key": "MXXWOMGUGJBKIW-YPCIICBESA-N",
            "name": "piperine",
            "molecular_weight": "285.3",
            "alogp": "3.0",
            "np_classifier_pathway": "Alkaloids",
            "np_classifier_superclass": "",
            "np_classifier_class": "",
            "organisms": "Piper nigrum",
        },
        {
            "identifier": "CNP0000002.0",
            "canonical_smiles": "CCC",
            "standard_inchi_key": "VFLDPWHFBUODDF-FCXRPNKRSA-N",
            "name": "",
            "molecular_weight": "368.4",
            "alogp": "3.3",
            "np_classifier_pathway": "Shikimates",
            "np_classifier_superclass": "",
            "np_classifier_class": "",
            "organisms": "Curcuma longa",
        },
    ])
    with tempfile.TemporaryDirectory() as d:
        csv_path = os.path.join(d, "mini_coconut.csv")
        rows.to_csv(csv_path, index=False)

        found = coconut.lookup_by_inchikey(
            csv_path,
            {
                "piperine": "MXXWOMGUGJBKIW-YPCIICBESA-N",
                "curcumin": "VFLDPWHFBUODDF-UHFFFAOYSA-N",
                "missing_one": "ZZZZZZZZZZZZZZ-UHFFFAOYSA-N",
            },
            connectivity_only=True,
            chunksize=2,
        )
        assert list(found["query_label"]) == ["piperine", "curcumin"]
        assert found.loc[0, "identifier"] == "CNP0000001.2"
        assert found.loc[1, "name"] == "CNP0000002.0"

        strict = coconut.lookup_by_inchikey(
            csv_path,
            {"curcumin": "VFLDPWHFBUODDF-UHFFFAOYSA-N"},
            connectivity_only=False,
        )
        assert len(strict) == 0
    print("  coconut.lookup_by_inchikey connectivity and preference OK")


def test_benchmark_overlap_removal():
    ext = pd.DataFrame({
        "name": ["drug_a", "drug_b", "drug_c"],
        "connectivity": [
            "AAAAAAAAAAAAAA-UHFFFAOYSA-N",
            "BBBBBBBBBBBBBB-YYYYYYYYYY-N",
            "CCCCCCCCCCCCCC-UHFFFAOYSA-N",
        ],
    })
    deduped, n_removed = benchmark.remove_training_overlap(
        ext, ["AAAAAAAAAAAAAA", "BBBBBBBBBBBBBB-ZZZZZZZZZZ-N"]
    )
    assert n_removed == 2
    assert list(deduped["name"]) == ["drug_c"]
    print("  benchmark.remove_training_overlap strips matching skeletons OK")


def test_benchmark_classification_metrics():
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.6, 0.2, 0.1, 0.05])
    m = benchmark.classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["n"] == 8
    assert m["tp"] == 3 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 3
    assert abs(m["sensitivity"] - 0.75) < 1e-9
    assert abs(m["specificity"] - 0.75) < 1e-9
    assert abs(m["balanced_accuracy"] - 0.75) < 1e-9
    assert abs(m["mcc"] - 0.5) < 1e-9
    assert 0.8 < m["roc_auc"] <= 1.0
    assert 0.8 < m["auprc"] <= 1.0
    print("  benchmark.classification_metrics exact values OK")


def test_benchmark_compare_external_predictions():
    ours = pd.DataFrame({
        "name": ["c1", "c2", "c3", "only_ours"],
        "standard_inchi_key": [
            "AAAAAAAAAAAAAA-UHFFFAOYSA-N",
            "BBBBBBBBBBBBBB-UHFFFAOYSA-N",
            "CCCCCCCCCCCCCC-UHFFFAOYSA-N",
            "DDDDDDDDDDDDDD-UHFFFAOYSA-N",
        ],
        "p_inhibits": [0.92, 0.15, 0.85, 0.90],
    })
    theirs = pd.DataFrame({
        "standard_inchi_key": [
            "AAAAAAAAAAAAAA-XXXXXXXXXX-N",
            "BBBBBBBBBBBBBB-YYYYYYYYYY-N",
            "CCCCCCCCCCCCCC-ZZZZZZZZZZ-N",
        ],
        "ext_prob": [0.80, 0.20, 0.10],
    })
    comp = benchmark.compare_external_predictions(ours, theirs, threshold=0.5)
    assert comp["n_overlap"] == 3
    assert abs(comp["agreement_rate"] - 2 / 3) < 1e-9
    assert comp["confusion_matrix"].shape == (2, 2)
    assert len(comp["disagreements"]) == 1
    assert comp["disagreements"].loc[0, "name"] == "c3"
    print("  benchmark.compare_external_predictions matches connectivity and flags disagreements OK")


def _run_all():
    tests = [value for key, value in sorted(globals().items())
             if key.startswith("test_")]
    print(f"running {len(tests)} tests\n")
    failed = 0
    for test in tests:
        try:
            test()
        except AssertionError as error:
            failed += 1
            print(f"  FAIL {test.__name__}: {error}")
        except Exception as error:
            failed += 1
            print(f"  ERROR {test.__name__}: {type(error).__name__}: {error}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if _run_all() else 0)
