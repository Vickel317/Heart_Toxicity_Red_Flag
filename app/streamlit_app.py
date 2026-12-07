"""Streamlit demo: screen one (herb compound, drug) pair interactively.

Calls the same functions in src/ that the notebooks call, so the tier shown
here is the tier combine.py assigns and cannot drift from the pipeline.

Requires the artefacts produced by notebooks 02, 03 and 05. If any are
missing the page names the notebook that produces them instead of raising or
substituting a placeholder value.
"""

import os
import sys

import pandas as pd
import streamlit as st

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

PROCESSED_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "processed")
)

st.set_page_config(page_title="Herb-Drug Cardiac Risk Screen", layout="centered")

st.title("Herb-Drug Cardiac Risk Screen")
st.caption(
    "Course project demo. Every result is a hypothesis for laboratory testing, "
    "not a safety claim about any herb, product, or combination."
)


# --------------------------------------------------------------------- loading

@st.cache_resource(show_spinner="Loading models...")
def load_pipeline():
    """Load models, domain and drug panel once per session.

    Returns ``(bundle, missing)``; ``missing`` lists (file, producing notebook)
    pairs and is non-empty only when the bundle is None. Cached because each
    interaction would otherwise reload a 500-tree forest and the full training
    fingerprint matrix.
    """
    import joblib

    import applicability
    import combine

    paths = {
        "model_a": os.path.join(PROCESSED_DIR, "model_a.joblib"),
        "model_b": os.path.join(PROCESSED_DIR, "model_b.joblib"),
        "domain": os.path.join(PROCESSED_DIR, "domain_a.npz"),
        "panel": os.path.join(PROCESSED_DIR, "screen_drugs.csv"),
    }
    produced_by = {
        "model_a": "notebook 02",
        "domain": "notebook 02",
        "model_b": "notebook 03",
        "panel": "notebook 05",
    }
    missing = [
        (os.path.basename(path), produced_by[key])
        for key, path in paths.items() if not os.path.exists(path)
    ]
    if missing:
        return None, missing

    panel = pd.read_csv(paths["panel"])
    substrate_lookup, qt_lookup = combine.lookups_from_panel(panel)

    bundle = {
        "model_a": joblib.load(paths["model_a"]),
        "model_b": joblib.load(paths["model_b"]),
        "domain": applicability.load_domain(paths["domain"]),
        "substrate_lookup": substrate_lookup,
        "qt_lookup": qt_lookup,
        "drug_names": sorted(set(panel["name"].astype(str))),
        "drug_smiles": {
            str(name): str(smiles)
            for name, smiles in zip(panel["name"], panel["smiles"])
            if isinstance(smiles, str) and smiles and smiles != "nan"
        },
    }
    return bundle, []


@st.cache_resource
def load_rdkit():
    """Import RDKit and the modules that need it, reporting failure as a value.

    Imported lazily so the page can still explain itself where the RDKit
    install is blocked, instead of dying at import time.
    """
    try:
        from rdkit import Chem
        import features
        import explain
        return {"Chem": Chem, "features": features, "explain": explain}, None
    except Exception as error:
        return None, f"{type(error).__name__}: {error}"


bundle, missing_files = load_pipeline()
rdkit_tools, rdkit_error = load_rdkit()

if rdkit_error:
    st.error(
        "RDKit could not be imported, so no SMILES can be parsed.\n\n"
        f"`{rdkit_error}`\n\n"
        "On Windows this is usually Smart App Control blocking RDKit's compiled "
        "libraries. Running in Google Colab avoids it."
    )
    st.stop()

if bundle is None:
    st.warning("The pipeline is not built yet. These files are missing:")
    st.table(pd.DataFrame(missing_files, columns=["missing file", "produced by"]))
    st.info("Run the notebooks in order (01, 02, 03, 05), then reload this page.")
    st.stop()

import applicability  # noqa: E402
import combine  # noqa: E402

Chem = rdkit_tools["Chem"]
features = rdkit_tools["features"]
explain = rdkit_tools["explain"]


# ----------------------------------------------------------------------- input

st.subheader("Inputs")

col_left, col_right = st.columns([3, 2])
with col_left:
    smiles_input = st.text_input(
        "Herb compound SMILES",
        value="",
        placeholder="COc1cc(C=CC(=O)CC(=O)C=Cc2ccc(O)c(OC)c2)ccc1O",
        help="A single compound from the plant, not a whole extract.",
    )
with col_right:
    drug_name = st.selectbox(
        "Drug",
        options=[""] + bundle["drug_names"],
        help="The 342 measured CYP3A4 substrates in the panel from notebook 05.",
    )

if not st.button("Screen this pair", type="primary"):
    st.stop()

smiles = smiles_input.strip()
if not smiles:
    st.error("Enter a SMILES string for the herb compound.")
    st.stop()
if not drug_name:
    st.error("Pick a drug.")
    st.stop()


# ------------------------------------------------------------------- screening

herb_features = features.smiles_to_fp(smiles)
if herb_features is None:
    st.error(
        "RDKit could not parse that SMILES. Check for unbalanced brackets or "
        "ring closure digits."
    )
    st.stop()

mol = Chem.MolFromSmiles(smiles)

# The domain gate takes the binary fingerprint, the models take the count
# matrix plus descriptors. See applicability.py: they are not interchangeable.
herb_bits = features.smiles_to_bits(smiles)
domain_status = applicability.check_molecule(herb_bits, bundle["domain"])
domain_score = float(applicability.density_scores(herb_bits, bundle["domain"])[0])

# The gate is checked before Model A runs, not after: outside the domain the
# tier is Unknown regardless, and a discarded probability still gets quoted.
if domain_status == applicability.OUTSIDE:
    cond1 = {"call": None, "prob": None, "source": "not run"}
else:
    cond1 = combine.herb_inhibits_cyp3a4(herb_features, bundle["model_a"])

cond2 = combine.drug_is_cyp3a4_substrate(drug_name, bundle["substrate_lookup"])

drug_smiles = bundle["drug_smiles"].get(str(drug_name))
drug_features = features.smiles_to_fp(drug_smiles) if drug_smiles else None
cond3 = combine.drug_blocks_herg(
    drug_name, drug_features, bundle["model_b"], bundle["qt_lookup"]
)

tier = combine.assign_tier(cond1, cond2, cond3, domain_status)


# ---------------------------------------------------------------------- output

st.divider()
st.subheader("Verdict")

if tier == combine.HIGH:
    st.error(f"**{tier} tier** - all three conditions hold and both legs are confident.")
elif tier == combine.MEDIUM:
    st.warning(f"**{tier} tier** - two of three conditions hold, or a leg is borderline.")
elif tier == combine.UNKNOWN:
    st.info(
        f"**{tier} tier** - this compound falls outside Model A's applicability "
        "domain, so the model has no basis for an answer."
    )
else:
    st.success("**Not flagged** - the chain of three conditions does not hold.")

score = combine.rank_score(cond1.get("prob"), cond3.get("prob"))
st.caption(
    f"Ranking score {score:.3f}. This orders pairs **inside** a tier only. It is "
    "the weaker of the two model legs, never their product: random forest "
    "probabilities are not calibrated, so a product would read like a joint risk "
    "while meaning nothing."
)

st.subheader("Which three conditions held")


def condition_row(label, holds, detail):
    """One row of the conditions table. ``holds`` may be True, False or None."""
    return {
        "condition": label,
        "result": {True: "yes", False: "no"}.get(holds, "unclear"),
        "detail": detail,
    }


rows = []
if cond1["call"] is None:
    rows.append(condition_row(
        "1. Herb compound inhibits CYP3A4", None,
        "Model A not run: outside the applicability domain",
    ))
else:
    rows.append(condition_row(
        "1. Herb compound inhibits CYP3A4",
        cond1["call"] == combine.YES,
        f"Model A p = {cond1['prob']:.3f} ({cond1['call']})",
    ))

rows.append(condition_row(
    "2. Drug is cleared by CYP3A4",
    cond2["call"] == combine.SUBSTRATE,
    f"substrate table lookup: {cond2['call']}"
    + (f", {cond2['strength']}" if cond2.get("strength") else ""),
))

if cond3.get("source") == combine.SOURCE_QT_LIST:
    cond3_detail = f"{cond3.get('risk_category')}"
elif cond3.get("prob") is not None:
    cond3_detail = f"Model B p = {cond3['prob']:.3f} ({cond3['call']})"
else:
    cond3_detail = "no SMILES for this drug, so Model B could not run"
rows.append(condition_row(
    "3. Drug blocks hERG", cond3["call"] == combine.YES, cond3_detail
))

st.table(pd.DataFrame(rows))

if cond3.get("source") == combine.SOURCE_QT_LIST:
    st.caption(
        "Condition 3 came from a measured hERG assay, not from Model B. A "
        "measurement outranks a prediction, so Model B was not consulted."
    )

st.subheader("Fragments behind the call")

if cond1["call"] is None:
    st.write("Model A was not run on this compound, so there is nothing to attribute.")
else:
    try:
        explanation = explain.explain_molecule(bundle["model_a"], smiles, top_n=3)
        for fragment in explanation["fragments"]:
            st.markdown(
                f"**bit {fragment['bit']}** ({fragment['role']}, "
                f"phi {fragment['shap']:+.3f}) - {fragment['description']}"
            )
            st.image(explain.draw_fragment(mol, fragment["atoms"]), width=380)
        if not explanation["fragments"]:
            st.write(
                "No fragment present in this molecule carries a non-zero "
                "contribution, so the call rests on the absence of motifs rather "
                "than on anything that can be highlighted."
            )
    except Exception as error:
        st.write(f"Fragment attribution unavailable: {type(error).__name__}: {error}")

st.subheader("Confidence")

floor = bundle["domain"]["floor"]
if domain_status == applicability.OUTSIDE:
    st.warning(
        f"**Outside the applicability domain.** Mean Tanimoto to the "
        f"{bundle['domain']['k']} nearest training compounds is {domain_score:.3f}, "
        f"below the floor of {floor:.3f}.\n\n"
        "Model A was trained on synthetic, drug-like compounds. Plant natural "
        "products often differ structurally, and below the floor the model is "
        "extrapolating rather than predicting. The honest answer is Unknown."
    )
else:
    st.success(
        f"Inside the applicability domain: similarity {domain_score:.3f} against "
        f"a floor of {floor:.3f}."
    )

st.divider()
st.caption(
    "**Limitations that decide what this output means.** Chaining two imperfect "
    "models compounds their error rates. The binary inhibits / does not inhibit "
    "label ignores potency, so a weak and a potent inhibitor score alike. The "
    "hERG label is in vitro channel blockade, not clinical torsades risk. Jamu is "
    "a multi-compound extract: one compound inhibiting CYP3A4 does not make a "
    "product containing that plant dangerous, because dose, actual content, "
    "absorption and the rest of the extract are not modelled here. Every output "
    "is a hypothesis for laboratory testing, never a safety claim."
)
