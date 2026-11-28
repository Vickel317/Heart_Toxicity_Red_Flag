"""SHAP attribution for the two models, mapped back onto atoms.

SHAP decomposes a single prediction into one value (phi) per feature: the
contribution of that feature, for that molecule. Positive phi pushes towards
the positive class (CYP3A4 inhibition for Model A, hERG blockade for Model B),
negative phi pushes away. For tree models the values are exact rather than
sampled.

SHAP reports in feature indices, and "bit 1536" is not a chemical statement.
The second half of this module inverts the fingerprint: RDKit records which
(centre atom, radius) environments set each bit, so a bit's phi can be
distributed over the atoms that produced it and drawn on the structure.

Caveat that applies to every atom-level figure here: Morgan environments
overlap, so adjacent atoms share credit. Read regions, not single atoms.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

import features


def _positive_class_shap(values):
    """Extract the positive-class SHAP block, whatever shape the version uses.

    Older SHAP returns ``[negative, positive]``; newer versions return one
    array with the class on the last axis. Choosing wrongly explains the
    opposite class and still looks like a valid result, so the shape is tested
    rather than assumed.
    """
    if isinstance(values, list):
        if len(values) == 2:
            return np.asarray(values[1])
        if len(values) == 1:
            return np.asarray(values[0])
        raise ValueError(f"unexpected SHAP list length: {len(values)}")

    array = np.asarray(values)
    if array.ndim == 3:
        return array[:, :, -1]
    if array.ndim == 2:
        return array
    raise ValueError(f"unexpected SHAP array shape: {array.shape}")


def shap_matrix(model, features_matrix):
    """SHAP values for the positive class, shape ``(n_rows, n_features)``.

    SHAP's built-in additivity check compares ``base value + sum(phi)`` against
    the model output and raises if they differ. On large forests the two sides
    differ by float rounding alone, so that one failure is retried with the
    check disabled; ``audit_additivity`` then quantifies the real error.
    """
    import shap

    features_matrix = np.asarray(features_matrix)
    explainer = shap.TreeExplainer(model)
    try:
        return _positive_class_shap(explainer.shap_values(features_matrix))
    except Exception as error:
        if "additivity" not in str(error).lower():
            raise
        print("note: SHAP additivity check failed, retrying without it;")
        print("      call explain.audit_additivity(model, X) for the error size.")
        return _positive_class_shap(
            explainer.shap_values(features_matrix, check_additivity=False)
        )


def audit_additivity(model, features_matrix):
    """Measure directly whether ``base + sum(phi)`` reproduces the model output.

    Returns max and mean absolute error, the base value and the scale compared
    on. Errors near 1e-6 or below are at float precision.

    The scale matters: gradient boosting explains in log-odds, a random forest
    in probability. Comparing log-odds phi against ``predict_proba`` reports
    whole-unit errors for a perfectly faithful explanation - here it read 8.64
    before the scale was selected by estimator type, and 3.6e-13 after.
    """
    import shap

    features_matrix = np.asarray(features_matrix)
    explainer = shap.TreeExplainer(model)
    values = _positive_class_shap(
        explainer.shap_values(features_matrix, check_additivity=False)
    )

    base = np.asarray(explainer.expected_value).ravel()
    base = float(base[-1]) if base.size >= 2 else float(base[0])

    if hasattr(model, "decision_function"):
        actual = model.decision_function(features_matrix)
        scale = "log-odds"
    else:
        actual = model.predict_proba(features_matrix)[:, 1]
        scale = "probability"

    error = np.abs(base + values.sum(axis=1) - actual)
    return {
        "max_error": float(error.max()),
        "mean_error": float(error.mean()),
        "base_value": base,
        "scale": scale,
    }


def explain_model(model, features_matrix, top_n=25, fingerprint_only=True):
    """Rank features by mean |phi| over a set of molecules.

    Returns ``(top feature indices, their mean |phi|, the full SHAP matrix)``.
    Ranking on absolute value keeps features that push different molecules in
    opposite directions.

    ``fingerprint_only`` restricts the ranking to the fingerprint block,
    because only those indices can be mapped to substructures; the descriptor
    columns are ranked separately by ``top_descriptors``. Without it an index
    such as 2051 (MolLogP) reaches the fragment-drawing code, which cannot
    draw it.
    """
    shap_values = shap_matrix(model, features_matrix)

    mean_abs = np.abs(shap_values).mean(axis=0)
    searchable = mean_abs[: features.FP_SIZE] if fingerprint_only else mean_abs

    top_n = min(top_n, searchable.shape[0])
    top_indices = np.argsort(searchable)[::-1][:top_n]
    return top_indices, searchable[top_indices], shap_values


def top_descriptors(shap_values, features_matrix=None):
    """Rank the 10 whole-molecule descriptors and give each a direction.

    Direction comes from the correlation between the descriptor value and its
    phi across molecules, not from mean phi. Mean phi describes only the
    molecules in the sample, so a sample of mostly small molecules made MolWt
    look protective; the correlation answers the intended question, "when this
    descriptor rises, does predicted risk rise?". For Model A MolLogP reads
    r = +0.85.

    Needs at least two molecules for a correlation; direction is "unknown"
    otherwise.
    """
    shap_values = np.asarray(shap_values)
    if shap_values.shape[1] <= features.FP_SIZE:
        return []

    rows = []
    for position, (name, _function) in enumerate(features.DESCRIPTORS):
        column = shap_values[:, features.FP_SIZE + position]

        direction = "unknown"
        correlation = float("nan")
        if features_matrix is not None:
            values = np.asarray(features_matrix)[:, features.FP_SIZE + position]
            if values.std() > 0 and column.std() > 0:
                correlation = float(np.corrcoef(values, column)[0, 1])
                direction = (
                    "higher raises risk" if correlation > 0 else "higher lowers risk"
                )

        rows.append({
            "name": name,
            "mean_abs_shap": float(np.abs(column).mean()),
            "mean_shap": float(column.mean()),
            "correlation": correlation,
            "direction": direction,
        })
    return sorted(rows, key=lambda row: row["mean_abs_shap"], reverse=True)


def bit_atom_map(mol):
    """Map every fingerprint bit this molecule sets to the atoms that set it.

    Returns ``{bit: [atom indices]}``. RDKit is asked to record the
    (centre, radius) environments while generating the fingerprint, and each
    environment is expanded to its atoms. Uses ``features.MORGAN_GEN``, the
    same generator the models were trained with, so bit indices agree.
    """
    output = rdFingerprintGenerator.AdditionalOutput()
    output.AllocateBitInfoMap()
    features.MORGAN_GEN.GetFingerprint(mol, additionalOutput=output)

    mapping = {}
    for bit, environments in output.GetBitInfoMap().items():
        atoms = set()
        for centre, radius in environments:
            atoms.add(int(centre))
            if radius == 0:
                continue
            bond_ids = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, int(centre))
            for bond_id in bond_ids:
                bond = mol.GetBondWithIdx(bond_id)
                atoms.add(bond.GetBeginAtomIdx())
                atoms.add(bond.GetEndAtomIdx())
        mapping[int(bit)] = sorted(atoms)
    return mapping


def bit_to_atoms(smiles, bit_ids):
    """``{bit: [atom indices]}`` for the requested bits of one SMILES.

    Bits the molecule does not set are omitted, and an unparseable SMILES
    returns an empty mapping.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    mapping = bit_atom_map(mol)
    return {int(bit): mapping[int(bit)] for bit in bit_ids if int(bit) in mapping}


def atom_contributions(mol, shap_row):
    """Distribute fingerprint phi over atoms. Returns one score per atom.

    Each bit's phi is split equally among the atoms of the environments that
    set it, and every atom sums the shares it receives, so an atom inside
    several risk-raising fragments accumulates a high score. Equal splitting is
    one defensible allocation, not the only one.
    """
    shap_row = np.asarray(shap_row).ravel()
    scores = np.zeros(mol.GetNumAtoms(), dtype=float)

    for bit, atoms in bit_atom_map(mol).items():
        if bit >= shap_row.shape[0] or not atoms:
            continue
        value = float(shap_row[bit])
        if value == 0.0:
            continue
        share = value / len(atoms)
        for atom_id in atoms:
            scores[atom_id] += share
    return scores


def _is_basic_nitrogen(atom):
    """True for an sp3, non-aromatic, non-amide nitrogen.

    That is the protonatable nitrogen carried by most hERG blockers; amide
    nitrogens are excluded because they are not basic at blood pH.
    """
    if atom.GetSymbol() != "N" or atom.GetIsAromatic():
        return False
    if atom.GetHybridization() != Chem.HybridizationType.SP3:
        return False
    for neighbour in atom.GetNeighbors():
        if neighbour.GetSymbol() != "C":
            continue
        for bond in neighbour.GetBonds():
            other = bond.GetOtherAtom(neighbour)
            if bond.GetBondType() == Chem.BondType.DOUBLE and other.GetSymbol() == "O":
                return False
    return True


def describe_fragment(mol, atom_ids):
    """Describe a fragment in chemical terms, for tables and the demo app.

    Properties are read from the atoms in the parent molecule, not from an
    extracted copy. Excising a ring fragment leaves open valences and RDKit
    would then report it as non-aromatic; writing the fragment out as SMILES
    and re-parsing is worse still, since a fragment such as "ccc" is not valid
    standalone SMILES and returns None.
    """
    if mol is None or not atom_ids:
        return {"summary": "no fragment", "features": []}

    atoms = [mol.GetAtomWithIdx(int(i)) for i in atom_ids]
    ring_info = mol.GetRingInfo()

    elements = sorted({atom.GetSymbol() for atom in atoms})
    n_aromatic = sum(1 for atom in atoms if atom.GetIsAromatic())
    halogens = sorted({
        atom.GetSymbol() for atom in atoms
        if atom.GetSymbol() in ("F", "Cl", "Br", "I")
    })
    basic_nitrogens = [atom.GetIdx() for atom in atoms if _is_basic_nitrogen(atom)]

    ring_sizes = set()
    for atom in atoms:
        for size in (3, 4, 5, 6, 7):
            if ring_info.IsAtomInRingOfSize(atom.GetIdx(), size):
                ring_sizes.add(size)

    flags = []
    if n_aromatic:
        flags.append(f"{n_aromatic} aromatic atom(s)")
    if ring_sizes:
        flags.append("ring size " + ", ".join(str(s) for s in sorted(ring_sizes)))
    if basic_nitrogens:
        flags.append(f"{len(basic_nitrogens)} basic nitrogen(s)")
    if halogens:
        flags.append("halogen: " + ", ".join(halogens))
    if any(atom.GetSymbol() == "O" for atom in atoms):
        flags.append("oxygen present")

    summary = f"{len(atom_ids)} atoms ({'/'.join(elements)})"
    if flags:
        summary += " - " + "; ".join(flags)

    return {
        "summary": summary,
        "n_atoms": len(atom_ids),
        "elements": elements,
        "n_aromatic": n_aromatic,
        "basic_nitrogens": basic_nitrogens,
        "halogens": halogens,
        "ring_sizes": sorted(ring_sizes),
        "features": flags,
    }


def draw_fragment(mol, atom_ids, size=(400, 300), as_svg=True):
    """Render the molecule with one fragment highlighted.

    Only bonds with both ends inside the fragment are highlighted, otherwise
    the image shows disconnected highlighted atoms. SVG by default because
    MolDraw2DCairo requires a Cairo build that fails at import where absent.
    """
    if mol is None:
        return None
    atom_ids = [int(i) for i in atom_ids]

    bond_ids = [
        bond.GetIdx() for bond in mol.GetBonds()
        if bond.GetBeginAtomIdx() in atom_ids and bond.GetEndAtomIdx() in atom_ids
    ]

    drawer = (rdMolDraw2D.MolDraw2DSVG(*size) if as_svg
              else rdMolDraw2D.MolDraw2DCairo(*size))
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol, highlightAtoms=atom_ids, highlightBonds=bond_ids
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def draw_atom_heatmap(mol, atom_scores, size=(420, 380), as_svg=True):
    """Render per-atom contributions as a similarity map.

    Green regions push the prediction down, red regions push it up.
    """
    from rdkit.Chem.Draw import SimilarityMaps

    if mol is None or atom_scores is None:
        return None

    drawer = (rdMolDraw2D.MolDraw2DSVG(*size) if as_svg
              else rdMolDraw2D.MolDraw2DCairo(*size))
    SimilarityMaps.GetSimilarityMapFromWeights(
        mol, [float(score) for score in atom_scores], draw2d=drawer
    )
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def top_bit_examples(smiles_list, labels, bit_ids, features_matrix, n_examples=3):
    """Positive-class molecules that actually contain each given bit.

    Returns ``{bit: [(row index, smiles), ...]}``, so a motif can be shown on
    real inhibitors rather than described in the abstract.
    """
    matrix = np.asarray(features_matrix)
    positive = np.asarray(labels).astype(bool)
    examples = {}
    for bit in bit_ids:
        bit = int(bit)
        rows = np.flatnonzero(matrix[:, bit].astype(bool) & positive)[:n_examples]
        examples[bit] = [(int(row), smiles_list[int(row)]) for row in rows]
    return examples


def explain_molecule(model, smiles, top_n=5):
    """Full single-molecule explanation, or None if the SMILES is unparseable.

    Returns the predicted probability, the parsed molecule, per-atom scores for
    ``draw_atom_heatmap``, the raw SHAP row, and the ``top_n`` most influential
    fragments the molecule actually contains, each labelled risk driver or
    protective.

    Only bits present in the molecule are listed. An absent fragment can still
    carry phi, since absence is informative to the model, but it cannot be
    drawn on the structure and "this absent fragment drives the risk" is not a
    reportable statement.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    row = features.mol_to_features(mol)
    probability = float(model.predict_proba(row.reshape(1, -1))[0, 1])
    shap_row = shap_matrix(model, row.reshape(1, -1))[0]

    present_bits = np.flatnonzero(row[: features.FP_SIZE] > 0)
    ranked = sorted(present_bits, key=lambda bit: abs(shap_row[bit]), reverse=True)
    atom_map = bit_atom_map(mol)

    fragments = []
    for bit in ranked:
        if len(fragments) >= top_n:
            break
        atoms = atom_map.get(int(bit))
        if not atoms:
            continue
        fragments.append({
            "bit": int(bit),
            "shap": float(shap_row[bit]),
            "role": "risk driver" if shap_row[bit] > 0 else "protective",
            "atoms": atoms,
            "description": describe_fragment(mol, atoms)["summary"],
        })

    return {
        "smiles": smiles,
        "probability": probability,
        "mol": mol,
        "atom_scores": atom_contributions(mol, shap_row),
        "shap_row": shap_row,
        "fragments": fragments,
    }
