"""Applicability domain gate for Model A.

A classifier returns a confident-looking probability for any input, including a
molecule unlike anything in its training set. This module decides whether the
model has a basis for an answer at all, so such cases can be reported as
Unknown instead of as a score.

Definition used here:

    density(molecule) = mean Tanimoto to its K_NEIGHBOURS nearest training
                        molecules
    floor             = FLOOR_PERCENTILE-th percentile of the densities of the
                        training molecules themselves
    inside domain     <=> density >= floor

The floor is fitted on training fingerprints only and before any natural
product is scored; re-fitting it after seeing screening results would turn a
gate into a tunable parameter.

All inputs must be BINARY fingerprints (``features.smiles_to_bits`` or
``features.bits_from_matrix``). Tanimoto is a set measure; count or descriptor
columns make the floor meaningless.
"""

import numpy as np

K_NEIGHBOURS = 5
FLOOR_PERCENTILE = 5

INSIDE = "inside domain"
OUTSIDE = "outside domain"

# Rows per similarity block. A full 12k x 12k float32 matrix is ~600 MB, so
# densities are accumulated block by block.
_CHUNK = 2048


def tanimoto(fp_a, fp_b):
    """Tanimoto similarity of two binary fingerprints.

    ``shared / (|a| + |b| - shared)``, defined as 0.0 when both are empty so
    the value can never become nan and corrupt the percentile.
    """
    a = np.asarray(fp_a, dtype=bool)
    b = np.asarray(fp_b, dtype=bool)
    shared = int(np.count_nonzero(a & b))
    total = int(np.count_nonzero(a)) + int(np.count_nonzero(b)) - shared
    if total == 0:
        return 0.0
    return shared / total


def tanimoto_matrix(fps_a, fps_b):
    """All-pairs Tanimoto between two sets of binary fingerprints.

    Returns shape ``(len(a), len(b))``. The dot product of two 0/1 rows is
    their shared-bit count, so one matrix multiply replaces a Python loop over
    every pair.
    """
    a = np.asarray(fps_a, dtype=np.float32)
    b = np.asarray(fps_b, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if b.ndim == 1:
        b = b.reshape(1, -1)

    shared = a @ b.T
    total = (
        a.sum(axis=1, dtype=np.float32).reshape(-1, 1)
        + b.sum(axis=1, dtype=np.float32).reshape(1, -1)
        - shared
    )

    similarity = np.zeros_like(shared)
    np.divide(shared, total, out=similarity, where=total > 0)
    return similarity


def _knn_density(similarity_block, k, drop_self):
    """Mean of the k largest similarities in each row of a similarity block.

    ``drop_self=True`` discards the single highest value per row, which is the
    self-match of 1.0 present when the training set is compared against
    itself. It is dropped by position rather than by index so that genuine
    duplicate structures lose exactly one entry.
    """
    take = k + 1 if drop_self else k
    take = min(take, similarity_block.shape[1])

    # argpartition avoids sorting the full row; only the top `take` matter.
    top_idx = np.argpartition(similarity_block, -take, axis=1)[:, -take:]
    top = np.take_along_axis(similarity_block, top_idx, axis=1)
    top = np.sort(top, axis=1)[:, ::-1]

    if drop_self:
        top = top[:, 1:]
    return top[:, :k].mean(axis=1)


def fit_domain(train_bits, k=K_NEIGHBOURS, percentile=FLOOR_PERCENTILE):
    """Fit the domain on training fingerprints.

    Returns a dict holding the floor, the training fingerprints (needed to
    score new molecules later), k, the percentile used, and the per-molecule
    training densities.
    """
    bits = np.asarray(train_bits, dtype=np.uint8)
    if bits.ndim != 2 or bits.shape[0] == 0:
        raise ValueError("fit_domain needs a non-empty 2D binary fingerprint matrix")

    n = bits.shape[0]
    k_effective = min(k, max(1, n - 1))

    densities = np.empty(n, dtype=np.float32)
    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        block = tanimoto_matrix(bits[start:stop], bits)
        densities[start:stop] = _knn_density(block, k_effective, drop_self=True)

    return {
        "floor": float(np.percentile(densities, percentile)),
        "X_train": bits,
        "k": k_effective,
        "percentile": percentile,
        "train_densities": densities,
    }


def density_scores(query_bits, domain):
    """Mean Tanimoto to the k nearest training molecules, per query molecule.

    ``drop_self`` is False here: query molecules are not members of the
    training set, so their best match is a real neighbour.
    """
    queries = np.asarray(query_bits, dtype=np.uint8)
    if queries.ndim == 1:
        queries = queries.reshape(1, -1)

    train_bits = domain["X_train"]
    k = domain["k"]
    scores = np.empty(queries.shape[0], dtype=np.float32)
    for start in range(0, queries.shape[0], _CHUNK):
        stop = min(start + _CHUNK, queries.shape[0])
        block = tanimoto_matrix(queries[start:stop], train_bits)
        scores[start:stop] = _knn_density(block, k, drop_self=False)
    return scores


def check_molecules(query_bits, domain):
    """Classify many molecules. Returns ``(verdicts, density scores)``."""
    scores = density_scores(query_bits, domain)
    verdicts = [INSIDE if score >= domain["floor"] else OUTSIDE for score in scores]
    return verdicts, scores


def check_molecule(fp, domain):
    """Classify one molecule as INSIDE or OUTSIDE the domain."""
    verdicts, _scores = check_molecules(np.asarray(fp).reshape(1, -1), domain)
    return verdicts[0]


def save_domain(domain, path):
    """Write a fitted domain to a compressed .npz.

    The training fingerprint matrix travels with the floor, so the file is a
    few MB; compression keeps it well under that.
    """
    np.savez_compressed(
        path,
        floor=np.float32(domain["floor"]),
        X_train=domain["X_train"],
        k=np.int32(domain["k"]),
        percentile=np.int32(domain["percentile"]),
        train_densities=domain["train_densities"],
    )


def load_domain(path):
    """Read a domain written by ``save_domain``."""
    stored = np.load(path)
    return {
        "floor": float(stored["floor"]),
        "X_train": stored["X_train"],
        "k": int(stored["k"]),
        "percentile": int(stored["percentile"]),
        "train_densities": stored["train_densities"],
    }
