"""External benchmarking utilities (M11): overlap deduplication, metrics, and external comparator."""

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

# Published literature reference baselines for side-by-side tables.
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
        "roc_auc": 0.81, "bacc": 0.86, "mcc": 0.54,
    },
    {
        "tool": "Pred-hERG 4.2 (Braga et al., 2015)",
        "dataset": "ChEMBL curated (5,984 compounds, 5-fold CV)",
        "roc_auc": None, "bacc": 0.80, "mcc": None,
    },
]


def connectivity_block(inchikey):
    """First 14 characters of a standard InChIKey (molecular skeleton)."""
    if inchikey is None or pd.isna(inchikey):
        return ""
    text = str(inchikey).strip().upper()
    return text.split("-")[0][:14] if text else ""


def smiles_to_connectivity(smiles_list):
    """Convert SMILES strings to 14-char InChIKey connectivity blocks (RDKit imported lazily)."""
    from rdkit import Chem
    from rdkit.Chem.inchi import MolToInchiKey

    return [
        connectivity_block(MolToInchiKey(mol)) if (mol := Chem.MolFromSmiles(str(s))) is not None else ""
        for s in smiles_list
    ]


def remove_training_overlap(external_df, train_blocks, key_col="connectivity"):
    """Drop external rows sharing a 14-char InChIKey connectivity block with training data."""
    train_set = {connectivity_block(b) for b in train_blocks} - {""}
    in_train = external_df[key_col].fillna("").astype(str).map(connectivity_block).isin(train_set)
    return external_df.loc[~in_train].copy().reset_index(drop=True), int(in_train.sum())


def classification_metrics(y_true, y_prob, threshold=0.5):
    """Standard external evaluation metrics (ROC-AUC, AUPRC, BACC, MCC, Sens, Spec, Prec)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()) if len(y_true) else 0.0,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "auprc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else float("nan"),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else float("nan"),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) else 0.0,
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
    }


def compare_external_predictions(
    ours_df, theirs_df,
    our_key_col="standard_inchi_key", their_key_col="standard_inchi_key",
    our_prob_col="p_inhibits", their_prob_col="ext_prob",
    our_name_col="name", threshold=0.5,
):
    """Match two prediction tables by InChIKey connectivity and report agreement + disagreements."""
    left = ours_df.assign(_conn=ours_df[our_key_col].map(connectivity_block))
    right = theirs_df.assign(_conn=theirs_df[their_key_col].map(connectivity_block))
    left = left[left["_conn"] != ""].drop_duplicates("_conn")
    right = right[right["_conn"] != ""].drop_duplicates("_conn")

    merged = left.merge(right, on="_conn", how="inner", suffixes=("_ours", "_theirs"))
    if not len(merged):
        return {
            "n_overlap": 0, "agreement_rate": float("nan"), "cohen_kappa": float("nan"),
            "confusion_matrix": np.zeros((2, 2), dtype=int),
            "disagreements": pd.DataFrame(), "matched": merged,
        }

    p_ours = our_prob_col if our_prob_col in merged.columns else f"{our_prob_col}_ours"
    p_theirs = their_prob_col if their_prob_col in merged.columns else f"{their_prob_col}_theirs"
    our_call = (merged[p_ours].astype(float) >= threshold).astype(int)
    their_call = (merged[p_theirs].astype(float) >= threshold).astype(int)

    cm = confusion_matrix(their_call, our_call, labels=[0, 1])
    agree = float((our_call == their_call).mean())
    kappa = (
        float(cohen_kappa_score(their_call, our_call))
        if (len(np.unique(our_call)) > 1 or len(np.unique(their_call)) > 1)
        else (1.0 if agree == 1.0 else 0.0)
    )

    merged["our_call"], merged["their_call"], merged["agree"] = our_call, their_call, (our_call == their_call)
    name_col = our_name_col if our_name_col in merged.columns else f"{our_name_col}_ours"
    keep = [c for c in ["_conn", name_col, p_ours, p_theirs, "our_call", "their_call"] if c in merged.columns]
    disagreements = merged.loc[~merged["agree"], keep].copy()
    disagreements["prob_gap"] = (disagreements[p_ours].astype(float) - disagreements[p_theirs].astype(float)).abs()

    return {
        "n_overlap": int(len(merged)),
        "agreement_rate": agree,
        "cohen_kappa": kappa,
        "confusion_matrix": cm,
        "disagreements": disagreements.sort_values("prob_gap", ascending=False).reset_index(drop=True),
        "matched": merged,
    }
