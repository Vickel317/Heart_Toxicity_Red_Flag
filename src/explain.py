"""SHAP attribution for tree models, mapped from Morgan fingerprint bits back to atoms."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

import features


def _positive_class_shap(values):
    """Extract the positive-class SHAP matrix across SHAP return shapes."""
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
    """Positive-class SHAP values of shape (n_rows, n_features)."""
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
    """Check |base + sum(phi) - model_output| on the estimator's native scale."""
    import shap

    features_matrix = np.asarray(features_matrix)
    explainer = shap.TreeExplainer(model)
    values = _positive_class_shap(
        explainer.shap_values(features_matrix, check_additivity=False)
    )

    base = np.asarray(explainer.expected_value).ravel()
    base = float(base[-1]) if base.size >= 2 else float(base[0])

    # Boosting explains in log-odds (decision_function); forests in probability.
    if hasattr(model, "decision_function"):
        actual, scale = model.decision_function(features_matrix), "log-odds"
    else:
        actual, scale = model.predict_proba(features_matrix)[:, 1], "probability"

    error = np.abs(base + values.sum(axis=1) - actual)
    return {
        "max_error": float(error.max()),
        "mean_error": float(error.mean()),
        "base_value": base,
        "scale": scale,
    }


def explain_model(model, features_matrix, top_n=25, fingerprint_only=True):
    """Rank features by mean |SHAP|. Returns (top_indices, mean_abs, shap_values)."""
    shap_values = shap_matrix(model, features_matrix)
    mean_abs = np.abs(shap_values).mean(axis=0)
    searchable = mean_abs[: features.FP_SIZE] if fingerprint_only else mean_abs
    top_indices = np.argsort(searchable)[::-1][: min(top_n, searchable.shape[0])]
    return top_indices, searchable[top_indices], shap_values


def top_descriptors(shap_values, features_matrix=None):
    """Rank the 10 whole-molecule descriptors by mean |SHAP| and correlation direction."""
    shap_values = np.asarray(shap_values)
    if shap_values.shape[1] <= features.FP_SIZE:
        return []

    rows = []
    for position, (name, _fn) in enumerate(features.DESCRIPTORS):
        col = shap_values[:, features.FP_SIZE + position]
        direction, corr = "unknown", float("nan")
        if features_matrix is not None:
            vals = np.asarray(features_matrix)[:, features.FP_SIZE + position]
            if vals.std() > 0 and col.std() > 0:
                corr = float(np.corrcoef(vals, col)[0, 1])
                direction = "higher raises risk" if corr > 0 else "higher lowers risk"
        rows.append({
            "name": name,
            "mean_abs_shap": float(np.abs(col).mean()),
            "mean_shap": float(col.mean()),
            "correlation": corr,
            "direction": direction,
        })
    return sorted(rows, key=lambda r: r["mean_abs_shap"], reverse=True)


def bit_atom_map(mol):
    """Map each active Morgan bit in mol to the sorted atom indices that set it."""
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
            for bond_id in Chem.FindAtomEnvironmentOfRadiusN(mol, radius, int(centre)):
                bond = mol.GetBondWithIdx(bond_id)
                atoms.add(bond.GetBeginAtomIdx())
                atoms.add(bond.GetEndAtomIdx())
        mapping[int(bit)] = sorted(atoms)
    return mapping


def bit_to_atoms(smiles, bit_ids):
    """Return {bit: [atom indices]} for the requested bits of one SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    mapping = bit_atom_map(mol)
    return {int(bit): mapping[int(bit)] for bit in bit_ids if int(bit) in mapping}


def atom_contributions(mol, shap_row):
    """Split each active bit's SHAP value evenly across its atoms and sum per atom."""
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
    """True for an sp3, non-aromatic, non-amide nitrogen (common hERG pharmacophore)."""
    if atom.GetSymbol() != "N" or atom.GetIsAromatic():
        return False
    if atom.GetHybridization() != Chem.HybridizationType.SP3:
        return False
    for nbr in atom.GetNeighbors():
        if nbr.GetSymbol() != "C":
            continue
        for bond in nbr.GetBonds():
            if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetOtherAtom(nbr).GetSymbol() == "O":
                return False
    return True


def describe_fragment(mol, atom_ids):
    """Describe a substructure in plain chemical terms directly on the parent molecule."""
    if mol is None or not atom_ids:
        return {"summary": "no fragment", "features": []}

    atoms = [mol.GetAtomWithIdx(int(i)) for i in atom_ids]
    ring_info = mol.GetRingInfo()
    elements = sorted({a.GetSymbol() for a in atoms})
    n_aromatic = sum(1 for a in atoms if a.GetIsAromatic())
    halogens = sorted({a.GetSymbol() for a in atoms if a.GetSymbol() in ("F", "Cl", "Br", "I")})
    basic_nitrogens = [a.GetIdx() for a in atoms if _is_basic_nitrogen(a)]
    ring_sizes = sorted({
        size for a in atoms for size in (3, 4, 5, 6, 7)
        if ring_info.IsAtomInRingOfSize(a.GetIdx(), size)
    })

    flags = []
    if n_aromatic:
        flags.append(f"{n_aromatic} aromatic atom(s)")
    if ring_sizes:
        flags.append("ring size " + ", ".join(str(s) for s in ring_sizes))
    if basic_nitrogens:
        flags.append(f"{len(basic_nitrogens)} basic nitrogen(s)")
    if halogens:
        flags.append("halogen: " + ", ".join(halogens))
    if any(a.GetSymbol() == "O" for a in atoms):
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
        "ring_sizes": ring_sizes,
        "features": flags,
    }


def draw_fragment(mol, atom_ids, size=(400, 300)):
    """Render an SVG of mol with the given atoms and internal bonds highlighted."""
    if mol is None:
        return None
    atom_ids = [int(i) for i in atom_ids]
    bond_ids = [
        b.GetIdx() for b in mol.GetBonds()
        if b.GetBeginAtomIdx() in atom_ids and b.GetEndAtomIdx() in atom_ids
    ]
    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol, highlightAtoms=atom_ids, highlightBonds=bond_ids)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def draw_atom_heatmap(mol, atom_scores, size=(420, 380)):
    """Render a red (risk-raising) / green (protective) per-atom SVG similarity map."""
    from rdkit.Chem.Draw import SimilarityMaps

    if mol is None or atom_scores is None:
        return None
    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    SimilarityMaps.GetSimilarityMapFromWeights(mol, [float(s) for s in atom_scores], draw2d=drawer)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def explain_molecule(model, smiles, top_n=5):
    """Single-molecule explanation: probability, per-atom scores, and top present fragments."""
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
