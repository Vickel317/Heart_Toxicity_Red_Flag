"""Training and evaluation of the two classifiers.

Model A (CYP3A4 inhibition, 12,328 compounds) uses histogram gradient
boosting; Model B (hERG blockade, 655 compounds) uses a random forest. The
choice is made per dataset size and is measured in notebooks 02 and 03 rather
than assumed: boosting needs enough data for a residual to be signal rather
than noise, and at 655 compounds averaging independent trees generalises
better. Boosting is also the only option compatible with notebook 04, where
exact SHAP on a 500-tree forest of this depth costs ~7 s per molecule.

Both scaffold helpers use the Bemis-Murcko framework, so analogues of the same
ring system cannot be split across train and test.
"""

from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score


def train_gradient_boosting(features_matrix, labels):
    """Fit the Model A classifier (histogram gradient boosting).

    No class weighting: the estimator does not accept one and the CYP3A4 data
    is 41.5% positive, close enough to balanced.
    """
    model = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.08, random_state=42
    )
    model.fit(features_matrix, labels)
    return model


def train_random_forest(features_matrix, labels):
    """Fit the Model B classifier (random forest).

    ``class_weight="balanced"`` because the hERG data is 68.9% blockers, so an
    unweighted model can score well by predicting "blocker" almost always.
    """
    model = RandomForestClassifier(
        n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=42
    )
    model.fit(features_matrix, labels)
    return model


def get_auc(model, features_matrix, labels):
    """ROC-AUC of ``model`` on the given matrix, using positive-class scores."""
    probabilities = model.predict_proba(features_matrix)[:, 1]
    return roc_auc_score(labels, probabilities)


def scaffold_groups(smiles_list):
    """One Bemis-Murcko scaffold SMILES per input molecule.

    Unparseable molecules get the empty string. Pass the result as ``groups``
    to a grouped cross-validator (notebook 03 uses StratifiedGroupKFold), which
    keeps every analogue of one scaffold inside a single fold.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    labels = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            labels.append("")
            continue
        labels.append(
            MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        )
    return labels


def scaffold_split(smiles_list, test_size=0.2):
    """Split indices by scaffold so no scaffold appears on both sides.

    Returns ``(train_indices, test_indices)`` into ``smiles_list``. Scaffold
    groups are filled into the training set largest first, which leaves the
    rare scaffolds in the test set; that is the harder and more realistic
    direction, since unseen natural products are more likely to be rare than
    common. On the CYP3A4 data this split scores 0.802 against 0.913 for a
    random split, and 0.802 is the figure that is reported.

    Every molecule is placed, including the acyclic ones, which share the empty
    scaffold label and so form a single group. Dropping them instead would
    withhold several hundred compounds from training.
    """
    groups = {}
    for position, scaffold in enumerate(scaffold_groups(smiles_list)):
        groups.setdefault(scaffold, []).append(position)

    ordered = sorted(groups.values(), key=len, reverse=True)
    train_target = len(smiles_list) * (1 - test_size)

    train_idx, test_idx = [], []
    for group in ordered:
        if len(train_idx) + len(group) <= train_target:
            train_idx.extend(group)
        else:
            test_idx.extend(group)

    return sorted(train_idx), sorted(test_idx)
