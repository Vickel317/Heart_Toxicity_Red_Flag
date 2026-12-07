"""Molecular featurisation: SMILES string -> fixed-length numeric vector.

Two representations are produced here and they are not interchangeable.

1. The model matrix (``N_FEATURES`` = 2058 columns), built by
   ``smiles_to_fp`` / ``smiles_list_to_matrix``:
       columns 0 .. FP_SIZE-1   Morgan fragment COUNTS (radius 2, 2048 bits)
       columns FP_SIZE ..       10 whole-molecule RDKit descriptors
   This is what Model A and Model B are trained on and scored with.

2. The binary fingerprint (``FP_SIZE`` = 2048 columns), built by
   ``smiles_to_bits`` / ``bits_from_matrix``. Tanimoto similarity is defined on
   sets, so the applicability domain in ``applicability.py`` requires this form.
   Passing the model matrix instead mixes counts with unbounded descriptors
   (molecular weight dominates every fragment column) and the resulting
   similarity floor collapses to 0.0, which silently disables the domain gate.

Counts rather than presence bits, and the 10 descriptors, were both kept
because they raised Model A's scaffold-split ROC-AUC from 0.760 to 0.802.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

# Morgan radius 2 is the standard circular-fingerprint setting. 2048 bits
# rather than 1024 reduces hash collisions, which matters because explain.py
# maps individual bits back to substructures.
FP_SIZE = 2048
FP_RADIUS = 2

# Shared generator instance. explain.py reuses this exact object so that bit
# indices in a SHAP explanation refer to the same substructures the models were
# trained on; two separately constructed generators would be a silent hazard if
# either set of parameters were ever edited.
MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_SIZE)

# Whole-molecule descriptors, appended after the fingerprint block. Each is a
# single named column so SHAP can attribute to it by name.
DESCRIPTORS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", Descriptors.TPSA),
    ("NumHDonors", Descriptors.NumHDonors),
    ("NumHAcceptors", Descriptors.NumHAcceptors),
    ("NumRotatableBonds", Descriptors.NumRotatableBonds),
    ("RingCount", Descriptors.RingCount),
    ("FractionCSP3", Descriptors.FractionCSP3),
    ("HeavyAtomCount", Descriptors.HeavyAtomCount),
    ("NumAromaticRings", Descriptors.NumAromaticRings),
]

N_DESCRIPTORS = len(DESCRIPTORS)
N_FEATURES = FP_SIZE + N_DESCRIPTORS

FEATURE_NAMES = [f"bit_{i}" for i in range(FP_SIZE)] + [name for name, _ in DESCRIPTORS]


def mol_to_features(mol):
    """Build the 2058-column model row for an already-parsed RDKit molecule.

    Separate from ``smiles_to_fp`` so callers that already hold a parsed
    molecule do not parse the same SMILES twice. Descriptors that raise, or
    return nan/inf, are written as 0.0 rather than aborting a whole dataset.
    """
    row = np.zeros(N_FEATURES, dtype=np.float32)

    # Typically ~45 of the 2048 bits are non-zero, so write only those.
    counts = MORGAN_GEN.GetCountFingerprint(mol).GetNonzeroElements()
    for bit, count in counts.items():
        row[bit] = count

    for position, (_name, function) in enumerate(DESCRIPTORS):
        try:
            row[FP_SIZE + position] = function(mol)
        except Exception:
            row[FP_SIZE + position] = 0.0

    return np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)


def smiles_to_fp(smiles):
    """SMILES -> model row of ``N_FEATURES`` floats, or None if unparseable.

    Name retained for compatibility; the row is a fingerprint plus descriptors,
    not a fingerprint alone.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return mol_to_features(mol)


def smiles_to_bits(smiles):
    """SMILES -> binary Morgan fingerprint of ``FP_SIZE`` uint8, or None.

    Required input form for Tanimoto similarity and the applicability domain.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    bits = np.zeros(FP_SIZE, dtype=np.uint8)
    for bit in MORGAN_GEN.GetFingerprint(mol).GetOnBits():
        bits[bit] = 1
    return bits


def bits_from_matrix(model_matrix):
    """Derive the binary fingerprint block from an existing model matrix.

    ``count > 0`` is exactly the presence bit, so the domain gate never needs a
    second fingerprint file on disk. Raises if the matrix is too narrow to hold
    a full fingerprint block.
    """
    matrix = np.asarray(model_matrix)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[1] < FP_SIZE:
        raise ValueError(
            f"expected at least {FP_SIZE} columns, got {matrix.shape[1]}; "
            "this matrix predates the current features.py, rerun notebook 01"
        )
    return (matrix[:, :FP_SIZE] > 0).astype(np.uint8)


def smiles_list_to_matrix(smiles_list):
    """Featurise many SMILES.

    Returns ``(matrix, kept)`` where ``kept`` holds the input positions that
    parsed. Callers must index their labels and metadata with ``kept``,
    otherwise rows and annotations silently go out of register.
    """
    rows = []
    kept = []
    for position, smiles in enumerate(smiles_list):
        row = smiles_to_fp(smiles)
        if row is None:
            continue
        rows.append(row)
        kept.append(position)
    if not rows:
        return np.zeros((0, N_FEATURES), dtype=np.float32), kept
    return np.vstack(rows), kept
