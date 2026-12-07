"""Model-free enrichment testing for fingerprint motifs.

SHAP reports which fragments a model relied on, which is a statement about the
model. These tests ask the independent question directly from the labels: among
compounds carrying a fragment, are inhibitors over-represented relative to
compounds without it? Fisher's exact test answers it per fragment, and
Benjamini-Hochberg controls the false discovery rate across the thousands of
fragments tested.
"""

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def motif_enrichment(motif_present, labels):
    """Fisher's exact test for one motif against binary labels.

    The 2x2 table is laid out as

        [[present & positive, present & negative],
         [absent  & positive, absent  & negative]]

    so an odds ratio above 1 means the motif is more common among positives.
    Fisher rather than chi-squared because many motifs are rare and
    chi-squared is unreliable at small expected counts.

    Returns the odds ratio, the p-value and the four cell counts.
    """
    present = np.asarray(motif_present).astype(bool)
    positive = np.asarray(labels).astype(bool)
    if present.shape[0] != positive.shape[0]:
        raise ValueError("motif column and labels have different lengths")

    present_pos = int(np.count_nonzero(present & positive))
    present_neg = int(np.count_nonzero(present & ~positive))
    absent_pos = int(np.count_nonzero(~present & positive))
    absent_neg = int(np.count_nonzero(~present & ~positive))

    odds_ratio, p_value = fisher_exact(
        [[present_pos, present_neg], [absent_pos, absent_neg]]
    )
    return {
        "odds_ratio": float(odds_ratio),
        "p_value": float(p_value),
        "n_present": present_pos + present_neg,
        "present_pos": present_pos,
        "present_neg": present_neg,
        "absent_pos": absent_pos,
        "absent_neg": absent_neg,
    }


def benjamini_hochberg(pvalues, alpha=0.05):
    """Benjamini-Hochberg FDR correction.

    Returns ``(adjusted p-values in input order, significant mask)``. At
    alpha = 0.05, 2,000 independent tests yield ~100 nominally significant
    results under the null, so the raw p-values cannot be read directly.

    The reverse cumulative minimum enforces monotonicity: without it an
    adjusted value can fall below that of a fragment with a smaller raw p,
    which is incoherent. Checked against scipy's implementation in the tests.
    """
    p = np.asarray(pvalues, dtype=float)
    n = p.shape[0]
    if n == 0:
        return np.array([], dtype=float), np.array([], dtype=bool)

    order = np.argsort(p)
    ranks = np.arange(1, n + 1, dtype=float)

    scaled = p[order] * n / ranks
    adjusted_sorted = np.clip(np.minimum.accumulate(scaled[::-1])[::-1], 0.0, 1.0)

    adjusted = np.empty(n, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted, adjusted <= alpha


def enrichment_table(features_matrix, labels, bit_ids, alpha=0.05):
    """Test many fingerprint bits and return one sorted table.

    ``n_tests`` is recorded on every row: the same raw p-value adjusted across
    25 tests and across 2,000 gives different answers, so an adjusted p-value
    quoted without its test count is not interpretable.
    """
    matrix = np.asarray(features_matrix)
    bit_ids = list(bit_ids)

    rows = []
    for bit in bit_ids:
        result = motif_enrichment(matrix[:, bit], labels)
        result["bit"] = int(bit)
        rows.append(result)

    if not rows:
        return pd.DataFrame(
            columns=["bit", "odds_ratio", "p_value", "p_adjusted", "significant"]
        )

    table = pd.DataFrame(rows)
    adjusted, significant = benjamini_hochberg(table["p_value"].values, alpha=alpha)
    table["p_adjusted"] = adjusted
    table["significant"] = significant
    table["n_tests"] = len(rows)

    columns = [
        "bit", "odds_ratio", "p_value", "p_adjusted", "significant", "n_tests",
        "n_present", "present_pos", "present_neg", "absent_pos", "absent_neg",
    ]
    return table[columns].sort_values(["p_adjusted", "p_value"]).reset_index(drop=True)
