# External benchmarking utilities (M11).
#
# Two jobs live here:
#   1. Score our models with the exact metrics external benchmarks publish
#      (ROC-AUC, AUPRC, Balanced Accuracy, MCC, sensitivity, specificity),
#      after removing any structural overlap with the training set by 14-char
#      InChIKey connectivity block so an external test never leaks.
#   2. Compare our calls against an external predictor's CSV (such as HerbCYP,
#      ADMETlab, or SwissADME) matched by InChIKey connectivity rather than
#      name or raw SMILES string, returning the confusion matrix, Cohen's kappa,
#      and every compound where the two disagree.

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
)


# Published reference benchmarks (sources cited in REPORT.md and notebooks).
# These are fixed literature numbers so our tables can place Model A and
# Model B next to published baselines without claiming identical test sets
# where the underlying datasets differ.
TDC_CYP3A4_VEITH_BASELINES = [
    {"model": "MapLight + GNN (TDC #1)", "metric": "AUPRC", "score": 0.916, "sd": 0.000, "split": "TDC scaffold"},
    {"model": "MapLight (TDC #5)", "metric": "AUPRC", "score": 0.881, "sd": 0.001, "split": "TDC scaffold"},
    {"model": "RDKit2D + MLP (DeepPurpose)", "metric": "AUPRC", "score": 0.829, "sd": 0.007, "split": "TDC scaffold"},
    {"model": "Morgan + MLP (DeepPurpose)", "metric": "AUPRC", "score": 0.827, "sd": 0.009, "split": "TDC scaffold"},
]

TDC_HERG_BASELINES = [
    {"model": "MapLight + GNN (TDC #1)", "metric": "ROC-AUC", "score": 0.880, "sd": 0.002, "split": "TDC scaffold"},
    {"model": "MapLight (TDC #4)", "metric": "ROC-AUC", "score": 0.871, "sd": 0.004, "split": "TDC scaffold"},
    {"model": "RDKit2D + MLP (DeepPurpose)", "metric": "ROC-AUC", "score": 0.841, "sd": 0.020, "split": "TDC scaffold"},
    {"model": "Morgan + MLP (DeepPurpose)", "metric": "ROC-AUC", "score": 0.736, "sd": 0.023, "split": "TDC scaffold"},
]

PRED_HERG_PUBLISHED = [
    {
        "tool": "Pred-hERG 5.0 (Sanches et al., 2024)",
        "dataset": "ChEMBL v30 curated (14,364 compounds, 5-fold CV)",
        "roc_auc": 0.81,
        "bacc": 0.86,
        "mcc": 0.54,
    },
    {
        "tool": "Pred-hERG 4.2 (Braga et al., 2015)",
        "dataset": "ChEMBL curated (5,984 compounds, 5-fold CV)",
        "roc_auc": None,
        "bacc": 0.80,
        "mcc": None,
    },
]


def connectivity_block(inchikey):
    # First 14 characters of a standard InChIKey identify the molecular
    # skeleton independent of stereochemistry and protonation.
    if inchikey is None or pd.isna(inchikey):
        return ""
    text = str(inchikey).strip().upper()
    if not text:
        return ""
    return text.split("-")[0][:14]


def smiles_to_connectivity(smiles_list):
    # Convert a sequence of SMILES to 14-char InChIKey connectivity blocks.
    # RDKit is imported lazily so pure-table unit tests run without RDKit.
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    blocks = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            blocks.append("")
        else:
            blocks.append(connectivity_block(MolToInchiKey(mol)))
    return blocks


def remove_training_overlap(external_df, train_blocks, key_col="connectivity"):
    # Drop any external compound whose molecular skeleton appears in the
    # training set. Keeping overlap would quietly evaluate a model on
    # molecules it already saw during training.
    train_set = {connectivity_block(b) for b in train_blocks} - {""}
    keys = external_df[key_col].fillna("").astype(str).map(connectivity_block)
    in_train = keys.isin(train_set)
    deduped = external_df.loc[~in_train].copy().reset_index(drop=True)
    return deduped, int(in_train.sum())


def classification_metrics(y_true, y_prob, threshold=0.5):
    # Standard external evaluation metrics matching TDC and Pred-hERG papers.
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) else 0.0

    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "auprc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else float("nan"),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def compare_external_predictions(
    ours_df,
    theirs_df,
    our_key_col="standard_inchi_key",
    their_key_col="standard_inchi_key",
    our_prob_col="p_inhibits",
    their_prob_col="ext_prob",
    our_name_col="name",
    threshold=0.5,
):
    # Match two prediction tables by 14-char InChIKey connectivity block and
    # quantify agreement plus every compound where the two calls disagree.
    #
    # Agreement is weak independent support; disagreement is returned in full
    # rather than silently dropped, because neither predictor is ground truth.
    left = ours_df.copy()
    right = theirs_df.copy()

    left["_conn"] = left[our_key_col].map(connectivity_block)
    right["_conn"] = right[their_key_col].map(connectivity_block)

    left = left[left["_conn"] != ""].drop_duplicates("_conn")
    right = right[right["_conn"] != ""].drop_duplicates("_conn")

    merged = left.merge(right, on="_conn", how="inner", suffixes=("_ours", "_theirs"))
    if not len(merged):
        return {
            "n_overlap": 0,
            "agreement_rate": float("nan"),
            "cohen_kappa": float("nan"),
            "confusion_matrix": np.zeros((2, 2), dtype=int),
            "disagreements": pd.DataFrame(),
            "matched": merged,
        }

    p_col_ours = our_prob_col if our_prob_col in merged.columns else f"{our_prob_col}_ours"
    p_col_theirs = their_prob_col if their_prob_col in merged.columns else f"{their_prob_col}_theirs"

    our_call = (merged[p_col_ours].astype(float) >= threshold).astype(int)
    their_call = (merged[p_col_theirs].astype(float) >= threshold).astype(int)

    cm = confusion_matrix(their_call, our_call, labels=[0, 1])
    agree = float((our_call == their_call).mean())
    if len(np.unique(our_call)) > 1 or len(np.unique(their_call)) > 1:
        kappa = float(cohen_kappa_score(their_call, our_call))
    else:
        kappa = 1.0 if agree == 1.0 else 0.0

    merged["our_call"] = our_call
    merged["their_call"] = their_call
    merged["agree"] = our_call == their_call

    name_col = our_name_col if our_name_col in merged.columns else f"{our_name_col}_ours"
    keep = [c for c in ["_conn", name_col, p_col_ours, p_col_theirs, "our_call", "their_call"] if c in merged.columns]
    disagreements = merged.loc[~merged["agree"], keep].copy()
    disagreements["prob_gap"] = (
        disagreements[p_col_ours].astype(float) - disagreements[p_col_theirs].astype(float)
    ).abs()
    disagreements = disagreements.sort_values("prob_gap", ascending=False).reset_index(drop=True)

    return {
        "n_overlap": int(len(merged)),
        "agreement_rate": agree,
        "cohen_kappa": kappa,
        "confusion_matrix": cm,
        "disagreements": disagreements,
        "matched": merged,
    }
