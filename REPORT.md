# Herb–Drug Cardiac Risk Screening: Predicting CYP3A4-Mediated Jamu–Drug Interactions

**Course:** Computational Biology — Final Project Report (M12)  
**Team:** Vickel · Barri Nur Pratama  
**Date:** December 2026  

---

## Executive Summary

Co-administration of Indonesian herbal preparations (*jamu*) alongside prescription medicines can create pharmacokinetic herb–drug interactions when a phytochemical inhibits **CYP3A4**, the hepatic enzyme responsible for clearing a large fraction of clinically used drugs. If a co-administered drug relies on CYP3A4 for clearance **and** blocks the cardiac **hERG** potassium channel, impaired clearance can elevate plasma drug exposure and prolong the QT interval, increasing arrhythmia risk.

This project implements a transparent, end-to-end computational screen that prioritizes *(jamu compound, prescription drug)* pairs for laboratory testing using a strict **three-condition causal chain**, an explicit **Tanimoto applicability domain gate**, exact **SHAP substructure attribution** checked independently with **Fisher's exact test + Benjamini–Hochberg FDR**, **structure-based positive and negative controls**, and **external benchmarking (M11)**.

Key outcomes across all 12 milestones:
- **Model A (CYP3A4 inhibition, `HistGradientBoostingClassifier` on 12,328 TDC `CYP3A4_Veith` compounds):** achieves **0.8022 ROC-AUC** (target ≥ 0.80) and **0.7932 AUPRC** on a deterministic Bemis–Murcko scaffold split (down from 0.9126 on a random split, exposing 0.1104 analogue leakage).
- **Model B (hERG blockade fallback, `RandomForestClassifier` on 655 TDC `hERG` compounds):** achieves **0.8694 ± 0.0329 ROC-AUC** (target ≥ 0.85) over 5 scaffold-grouped CV folds. On **12,626 structurally unseen external `hERG_Karim` compounds**, external ROC-AUC drops to **0.6991** (balanced accuracy **0.6407** at our High-tier `p ≥ 0.70` cutoff vs **0.5607** at `p ≥ 0.50`), empirically justifying why measured hERG assays are used first and Model B serves strictly as a high-threshold fallback.
- **Applicability domain shift measured directly:** fitted strictly on Model A training fingerprints (`k = 5`, 5th-percentile floor `0.2827`), only **4.7%** of held-out synthetic drugs fall outside the domain, compared with **45.8% (852 of 1,861)** of jamu natural products from COCONUT 2.0. Out-of-domain compounds are reported as `Unknown` and never scored.
- **Explainability & statistical verification:** `TreeExplainer` achieves an exact additivity error of `3.55 × 10⁻¹³` (log-odds scale). Whole-molecule lipophilicity (`MolLogP`, `r = +0.85`) and size (`MolWt`, `r = +0.80`) drive inhibition calls, consistent with CYP3A4's large hydrophobic active site. **23 of the top 25 SHAP bits** remain significantly enriched after Benjamini–Hochberg correction across all 2,047 active fragments.
- **Structure-based control audit:** replacing name search with 14-character InChIKey connectivity lookup (`src/coconut.py`) recovers **16/16** reference compounds (including `piperine`, `bergamottin`, and `curcumin`, which have blank common names in COCONUT). On truly unseen/held-out in-domain controls, Model A flags lipophilic inhibitors (`berberine` 0.864, `6',7'-dihydroxybergamottin` 0.760, `silybin` 0.734, `naringenin` 0.620, `curcumin` 0.593, `bergamottin` 0.520), rejects negative controls (`caffeine` 0.004, `salicylic acid` 0.002), and gates structurally alien terpenoids/polyketides (`andrographolide`, `hyperforin`) as `Unknown` — while exposing a clear false-negative blind spot on small polar polyphenols (`quercetin` 0.106, `resveratrol` 0.159).
- **Screening output:** **117 distinct jamu compounds** (led by dibenzylbutyrolactone lignans *Hinokinin* from *Phyllanthus niruri* at `0.979` and *rac-Cubebin* from *Zingiber officinale* at `0.976`) reach the **High** tier across **116 CYP3A4-cleared drugs** (13,572 High pairs). All outputs are **hypotheses for laboratory follow-up**, never clinical safety claims.

---

## 1. Problem Statement & Screening Architecture

A herb–drug cardiac interaction along this mechanism requires **three independent links** to hold simultaneously (`src/combine.py`):

1. **Condition 1 — Herb compound inhibits CYP3A4:** predicted by **Model A** on the phytochemical structure, *only if* the compound passes the applicability domain gate.
2. **Condition 2 — Drug is cleared by CYP3A4:** looked up in measured laboratory CYP3A4 substrate data (never predicted).
3. **Condition 3 — Drug blocks hERG:** looked up in measured laboratory hERG blockade data where available; otherwise predicted by **Model B**.

### Tier Semantics (Why Probabilities Are Never Multiplied)

Tree ensemble probabilities are uncalibrated; multiplying Model A's score by Model B's score would produce a number that resembles a joint clinical probability while having no probabilistic validity. Instead, the pipeline assigns discrete **tiers**, using `p ≥ 0.70` as a firm positive (`yes`), `p ≤ 0.30` as a firm negative (`no`), and `0.30 < p < 0.70` as `borderline` (a weak hold):

| Tier | Rule |
| --- | --- |
| **Unknown** | Herb compound falls outside Model A's applicability domain. Overrides all other legs; Model A is not run. |
| **Not flagged** | Any leg is actively refuted (`no` or `not substrate`), or fewer than two legs hold. |
| **High** | All three conditions hold firmly (`p ≥ 0.70` on model legs; measured hERG lookup counts as firm automatically). |
| **Medium** | Two of three conditions hold (with the third missing/unavailable, never refuted), or all three hold with at least one borderline leg. |

Within a single tier only, pairs are ordered by `rank_score = min(p_A, p_B)` (falling back to `p_A` when Condition 3 comes from a measured hERG assay). Ranking by the weakest leg prevents a high score on one model from masking weak evidence on the other, and never promotes a pair between tiers.

---

## 2. Data Acquisition, Curation & M8 Substitution

All three pharmacology datasets are downloaded programmatically from Harvard Dataverse (Therapeutics Data Commons, TDC) in `notebooks/01_data_loading.ipynb`; COCONUT 2.0 is the sole manual bulk archive (~248 MB zip).

| Dataset | Source | Size | Role in Pipeline |
| --- | --- | --- | --- |
| `CYP3A4_Veith` | TDC / Harvard Dataverse (`4259582`) | 12,328 compounds (41.5% inhibitors) | Model A training & scaffold evaluation (Condition 1) |
| `CYP3A4_Substrate_CarbonMangels` | TDC / Harvard Dataverse (`4259581`) | 670 drugs (347 substrates) | Measured Condition 2 substrate lookup (`notebooks/05_lookup_tables.ipynb`) |
| `hERG` | TDC / Harvard Dataverse (`4259588`) | 655 compounds (68.9% blockers) | Model B training & measured Condition 3 lookup |
| `hERG_Karim` | TDC / Harvard Dataverse (`6822246`) | 13,445 compounds (50.0% blockers) | M11 external unseen benchmark for Model B (`notebooks/03_model_b_herg.ipynb`) |
| **COCONUT 2.0** (Oct 2026) | `coconut.naturalproducts.net` | 738,794 rows scanned -> **1,861** jamu compounds | Phytochemical screening set (`src/coconut.py`) & control lookups |

### Jamu Plant Species & Synonym Resolution (M6)

COCONUT's free-text `organisms` column records the same plant under historical synonyms and spelling variants. Chunked whole-word regex matching (`src/coconut.py`) resolves botanical synonyms (e.g., *Curcuma domestica* → *Curcuma longa*; *Curcuma zanthorrhiza* → *Curcuma xanthorrhiza*; *Orthosiphon stamineus* / *O. spicatus* → *Orthosiphon aristatus*; *Justicia paniculata* → *Andrographis paniculata*) without merging distinct species (*Phyllanthus amarus* is deliberately kept separate from *Phyllanthus niruri*):

| Canonical Plant Species | Unique COCONUT Compounds |
| --- | --- |
| *Zingiber officinale* (jahe / ginger) | 911 |
| *Curcuma longa* (kunyit / turmeric) | 518 |
| *Andrographis paniculata* (sambiloto) | 361 |
| *Orthosiphon aristatus* (kumis kucing) | 258 |
| *Curcuma xanthorrhiza* (temulawak) | 104 |
| *Phyllanthus niruri* (meniran) | 51 |
| **Total unique compounds** (multi-plant compounds deduplicated by ID) | **1,861** |

### Drug Panel & The M8 Substitution

The original proposal planned to use the FDA CYP3A4 substrate table (Condition 2) and the CredibleMeds QTdrugs list (Condition 3). Both proved unusable as open datasets: the FDA table's CYP3A row lists only two *index* substrates (midazolam, triazolam) intended for clinical DDI study design rather than an exhaustive drug list, and CredibleMeds restricts bulk download behind a commercial licence.

In **M8** (`notebooks/05_lookup_tables.ipynb`), we substituted measured laboratory datasets from TDC (`CYP3A4_Substrate_CarbonMangels` and `hERG`), matching the two sets by RDKit canonical SMILES rather than text names:
- Starting from 347 measured CYP3A4 substrates (all with parseable structures), 5 drugs measured as hERG **non-blockers** in TDC `hERG` were removed (refuting Condition 3).
- The final panel (`screen_drugs.csv`) contains **342 measured CYP3A4 substrates**: **23** carry a measured hERG blocker label (e.g., amiodarone, amitriptyline, aripiprazole, chlorpromazine, cisapride, haloperidol, pimozide, quinidine, terfenadine, verapamil), while the remaining **319** fall back to Model B.
- **Explicit cost of the substitution:** in vitro hERG channel blockade is mechanistic cardiotoxicity evidence, not a clinical *torsades de pointes* rating. This restricts our screen's output strictly to mechanistic hypothesis generation.

---

## 3. Featurization, Model Selection & Validation Protocol

Every molecule is converted via `src/features.py` into a **2,058-dimensional vector**:
- **2,048 Morgan count fingerprint features** (radius 2, capturing fragment multiplicity rather than binary presence alone)
- **10 RDKit whole-molecule physicochemical descriptors** (`MolWt`, `MolLogP`, `TPSA`, `NumHDonors`, `NumHAcceptors`, `NumRotatableBonds`, `RingCount`, `FractionCSP3`, `HeavyAtomCount`, `NumAromaticRings`)

Adding fragment counts and whole-molecule descriptors raised Model A's scaffold-split ROC-AUC from 0.760 to **0.8022**, clearing the 0.80 target.

### Why Model A and Model B Use Different Algorithms

Both `HistGradientBoostingClassifier` and `RandomForestClassifier` were benchmarked head-to-head on identical scaffold splits (`notebooks/02_model_a_cyp3a4.ipynb` and `notebooks/03_model_b_herg.ipynb`), revealing a data-scale crossover:

| Model & Dataset | Algorithm | Honest Scaffold Metric | Notes |
| --- | --- | --- | --- |
| **Model A** (`CYP3A4_Veith`, *n* = 12,328) | **HistGradientBoosting** *(chosen)* | **ROC-AUC 0.8022** (AUPRC 0.7932) | Exact SHAP in 0.009 s/mol; additivity passes (`3.55e-13`) |
| Model A comparison | RandomForest (500 trees) | ROC-AUC 0.7874 | 4.28 s/mol for SHAP; fails SHAP additivity check |
| **Model B** (`hERG`, *n* = 655) | **RandomForest** (`balanced`) *(chosen)* | **ROC-AUC 0.8694 ± 0.0329** (5-fold scaffold CV) | Averages variance on small data; meets ≥ 0.85 target |
| Model B comparison | HistGradientBoosting | ROC-AUC 0.8468 ± 0.0470 | Higher fold variance; misses 0.85 target |

### Random Split vs. Bemis–Murcko Scaffold Split

Splitting `CYP3A4_Veith` randomly scatters chemical analogue series across train and test sets, inflating Model A's ROC-AUC to **0.9126** (precision 0.81, recall 0.77 on inhibitors). Grouping by Bemis–Murcko scaffold (`src/models.py`, placing largest scaffolds in train and rarer scaffolds in test — matching the harder natural-product use case) drops ROC-AUC by **0.1104** to **0.8022**. For Model B, 5-fold `StratifiedGroupKFold` over 393 distinct scaffolds yields **0.8694 ± 0.0329** (vs `0.8798 ± 0.0223` plain CV). We report the scaffold metrics as our primary numbers throughout.

---

## 4. Applicability Domain Gate

Because Model A learns from synthetic, drug-like molecules (`CYP3A4_Veith`) while the target library consists of plant natural products (COCONUT), unconstrained predictions on alien scaffolds would be silent extrapolations.

In `src/applicability.py`, we fit a `k = 5` nearest-neighbour Tanimoto density gate strictly on Model A's **training binary Morgan bits** (`features.bits_from_matrix`, never on count+descriptor features where large `MolWt` values would collapse Tanimoto similarity to 0):
- **Training 5th-percentile floor:** `0.2827` (training mean density `0.4772`, min `0.1249`).
- **Held-out synthetic drugs (`CYP3A4_Veith` test set):** **4.7%** fall below the floor.
- **Jamu natural products (1,861 COCONUT compounds):** **45.8% (852 / 1,861)** fall below the floor and are immediately assigned **Unknown** without consulting Model A.

Nearly half of the herbal chemical space lies outside synthetic drug-like chemistry — quantifying the domain-shift problem rather than masking it behind extrapolated probabilities.

---

## 5. Explainability (SHAP) & Statistical Enrichment

Using `shap.TreeExplainer` on 400 held-out `CYP3A4_Veith` molecules (`notebooks/04_shap_analysis.ipynb`, `src/explain.py`):
- **Additivity audit (log-odds scale):** max error **`3.55 × 10⁻¹³`**, mean error **`9.67 × 10⁻¹⁴`**.
- **Whole-molecule drivers (Pearson *r* between descriptor value and SHAP value):**
  - *Risk-raising:* `MolLogP` (mean |SHAP| `0.9492`, `r = +0.85`), `MolWt` (`0.2798`, `r = +0.80`), `NumRotatableBonds` (`0.2176`, `r = +0.87`), `HeavyAtomCount` (`0.1603`, `r = +0.71`), `NumAromaticRings` (`0.0818`, `r = +0.69`).
  - *Protective (risk-lowering):* `TPSA` (`0.1407`, `r = -0.27`), `FractionCSP3` (`0.0977`, `r = -0.40`), `NumHDonors` (`0.0358`, `r = -0.66`).
  - These directions agree with CYP3A4 structural pharmacology: CYP3A4 possesses a large, flexible, lipophilic active site that favours bulky, hydrophobic, aromatic ligands over small polar hydrogen-bond donors.
- **Independent Fisher's exact test + Benjamini–Hochberg FDR (`src/stats.py`):**
  - Across all 2,047 Morgan bits appearing in ≥ 10 compounds, **770 bits** remain significant after BH correction (`alpha = 0.05`; verified against `scipy.stats.false_discovery_control`).
  - Of Model A's **top 25 SHAP fingerprint bits**, **23 remain independently enriched** (e.g., aromatic nitrogen ring `bit 1603`, OR `4.53`, `p_adj = 9.96 × 10⁻¹⁰⁴`; basic nitrogen + aromatic system `bit 714`, OR `7.99`, `p_adj = 4.39 × 10⁻⁷⁵`; protective polar `bit 456`, OR `0.096`, `p_adj = 1.32 × 10⁻⁴⁹`).
  - **2 of the 25 top SHAP bits** (`bit 1697`, OR `1.08`, `p_adj = 0.416`; `bit 1114`, OR `1.00`, `p_adj = 1.000`) are **not** marginally enriched — reported transparently as interaction/model-specific features rather than standalone chemical motifs.
- **Partial drug-to-plant motif transfer (`shared_fragments.csv`, notebook 04 Part 4):** comparing the top 25 drug-side SHAP motifs against flagged jamu compounds shows that **12** are enriched in both drug inhibitors and flagged jamu compounds, **9** barely occur in these six jamu plants, and **4** point in the opposite direction — underscoring why drug-trained models only partially transfer to natural-product space.

---

## 6. Structure-Based Positive & Negative Control Validation

During the 22 November milestone review, searching COCONUT by exact common name failed to find three of five literature reference compounds (`piperine`, `bergamottin`, `curcumin`), leaving the screen without a working positive control.

Inspection of COCONUT 2.0 revealed that those three molecules **are present in COCONUT**, but their `name` column is blank (stored only under `CNP` identifiers). Implementing 14-character InChIKey connectivity lookup (`coconut.lookup_by_inchikey`) recovers **16 of 16** literature reference controls directly from COCONUT (preserving database IDs and canonical SMILES). To avoid confusing training memorization with genuine generalization, every control is cross-checked by InChIKey connectivity against `CYP3A4_Veith`:

| Compound | Role | COCONUT ID | `P(inhibits)` | Domain (Sim) | `CYP3A4_Veith` Status | Interpretation |
| --- | --- | --- | --- | --- | --- | --- |
| Ketoconazole | Positive (clinical) | `CNP0363006.1` | 0.988 | in (0.430) | `train (Y=1)` | Pipeline check (seen in train) |
| Piperine *(orig-5)* | Positive | `CNP0193594.1` | 0.962 | in (0.623) | `train (Y=1)` | Pipeline check (seen in train) |
| **Berberine** | Positive | `CNP0108877.0` | **0.864** | in (0.398) | **unseen** | **Firm High-tier hit (≥ 0.70)** |
| **6',7'-Dihydroxybergamottin** | Positive | `CNP0277201.1` | **0.760** | in (0.289) | **unseen** | **Firm High-tier hit (≥ 0.70)** |
| **Silybin** | Positive | `CNP0143722.9` | **0.734** | in (0.380) | **unseen** | **Firm High-tier hit (≥ 0.70)** |
| Naringenin | Positive | `CNP0218028.2` | 0.620 | in (0.375) | `test (Y=1)` | Borderline / > 0.50 (Medium) |
| Curcumin *(orig-5)* | Positive | `CNP0337918.1` | 0.593 | in (0.450) | **unseen** | Borderline / > 0.50 (Medium) |
| Bergamottin *(orig-5)* | Positive | `CNP0380497.1` | 0.520 | in (0.323) | **unseen** | Borderline / > 0.50 (Medium) |
| Glabridin | Positive | `CNP0157488.2` | 0.394 | in (0.283) | **unseen** | Borderline (near domain floor) |
| Resveratrol | Positive | `CNP0247661.1` | 0.159 | in (0.311) | **unseen** | **Miss (polar polyphenol)** |
| Quercetin *(orig-5)* | Positive | `CNP0103504.0` | 0.106 | in (0.320) | `test (Y=1)` | **Miss (polar polyphenol)** |
| Hyperforin | Positive | `CNP0290944.1` | — *(0.075)* | **OUT** (0.198) | **unseen** | Correctly gated as `Unknown` |
| Andrographolide *(orig-5)* | Positive | `CNP0286108.4` | — *(0.029)* | **OUT** (0.229) | **unseen** | Correctly gated as `Unknown` |
| **Caffeine** | Negative | `CNP0228556.0` | **0.004** | in (0.551) | **unseen** | **Clean negative (≤ 0.30)** |
| **Salicylic acid** | Negative | `CNP0230203.0` | **0.002** | in (0.518) | **unseen** | **Clean negative (≤ 0.30)** |
| Ascorbic acid | Negative | `CNP0367758.1` | — *(0.004)* | **OUT** (0.276) | **unseen** | Gated as `Unknown` |

**Diagnostic conclusion:** Among the 9 unseen/held-out in-domain positive controls, Model A flags **3 above the strict 0.70 High cutoff** (`berberine`, `6',7'-dihydroxybergamottin`, `silybin`), **6 above 0.50**, cleanly rejects **2/2** unseen in-domain negative controls (`caffeine`, `salicylic acid`), and properly gates structurally alien terpenoids/polyketides (`andrographolide`, `hyperforin`). Critically, both clear false negatives (`quercetin` 0.106, `resveratrol` 0.159) are **small polar polyphenols** — a blind spot directly explained by our SHAP analysis (`MolLogP r = +0.85`, `NumHDonors r = -0.66`).

---

## 7. External Benchmarking (M11)

Implemented in `src/benchmark.py`, `notebooks/03_model_b_herg.ipynb`, and `notebooks/06_herbal_screening.ipynb`.

### 7.1 Model A vs. TDC `CYP3A4_Veith` Leaderboard & HerbCYP Status

TDC's official evaluation metric for `CYP3A4_Veith` is **AUPRC** on a scaffold split:

| Model | Evaluation Protocol | AUPRC | ROC-AUC |
| --- | --- | --- | --- |
| **Model A (ours, HistGradientBoosting)** | Deterministic rare-scaffold holdout (*n* = 2,466; 51.2% pos) | **0.793** | **0.802** |
| Morgan + MLP (DeepPurpose, TDC #16) | TDC scaffold split | 0.827 ± 0.009 | — |
| RDKit2D + MLP (DeepPurpose, TDC #15) | TDC scaffold split | 0.829 ± 0.007 | — |
| MapLight (TDC #5) | TDC scaffold split | 0.881 ± 0.001 | — |
| MapLight + GNN (TDC #1) | TDC scaffold split | 0.916 ± 0.000 | — |

On our holdout split, Model A additionally reaches Balanced Accuracy `0.7215`, MCC `0.4432`, Sensitivity `0.7338`, Specificity `0.7093`, and Precision `0.7257` at `p ≥ 0.50`. It trails TDC's top graph-neural-network ensembles by ~0.08–0.12 AUPRC — an intentional trade-off for a single lightweight, exact-SHAP-interpretable tree model evaluated under a deliberately harder rare-scaffold split.

**HerbCYP status:** Our proposal planned a direct prediction comparison against `github.com/Gumgo91/HerbCYP`. Verification during M11 confirmed that this repository is not publicly available (HTTP 404; the `Gumgo91` account hosts `PKPy2`, `PKGPT`, `AutoTarget`, and `CombineMols`, with no `HerbCYP` release). Rather than leaving the benchmark unimplemented, `src/benchmark.py` (`compare_external_predictions`) and `notebooks/06_herbal_screening.ipynb` implement a fully tested InChIKey-connectivity comparator that computes agreement rate, confusion matrix, Cohen's kappa, and full disagreement tables automatically whenever an external CYP3A4 CSV (`data/raw/herbcyp_predictions.csv`) is supplied.

### 7.2 Model B vs. External `hERG_Karim` (12,626 Unseen Compounds), TDC Leaderboard & Pred-hERG

Within TDC's 655-compound `hERG` dataset, Model B (`0.869 ± 0.033` 5-fold scaffold CV ROC-AUC) is competitive with top leaderboard entries (`MapLight + GNN` 0.880 ± 0.002, `MapLight` 0.871 ± 0.004, `RDKit2D + MLP` 0.841 ± 0.020, `Morgan + MLP` 0.736 ± 0.023).

To measure true external generalization, we evaluated the saved Model B on **TDC `hERG_Karim`** (Karim et al., 2021 — 13,445 compounds) after stripping **819 compounds** whose 14-character InChIKey connectivity block overlapped Model B's 655-compound training set, leaving **12,626 strictly unseen external molecules** (49.2% positive):

| Evaluator | Dataset / Protocol | ROC-AUC | BACC | MCC | Sens | Spec |
| --- | --- | --- | --- | --- | --- | --- |
| **Model B (ours, threshold 0.50)** | External unseen `hERG_Karim` (*n* = 12,626) | **0.699** | 0.561 | 0.199 | 0.958 | 0.163 |
| **Model B (ours, High-tier threshold 0.70)** | External unseen `hERG_Karim` (*n* = 12,626) | **0.699** | **0.641** | **0.282** | 0.629 | **0.653** |
| Pred-hERG 4.2 (Braga et al., 2015) | ChEMBL curated (*n* = 5,984, 5-fold CV) | — | ~0.80 | — | — | — |
| Pred-hERG 5.0 (Sanches et al., 2024) | ChEMBL v30 (*n* = 14,364, 5-fold CV) | 0.81 | 0.86 | 0.54 | — | — |

**Key benchmark insight:** Training on only 655 compounds (68.9% positive) causes both a **0.17 ROC-AUC external drop** (`0.869 → 0.699`) and a severe **base-rate calibration shift** at `p ≥ 0.50` (95.8% sensitivity, only 16.3% specificity) when tested on a balanced 12,626-compound library. Raising the firm call threshold to **`p ≥ 0.70`** (our pipeline's High-tier cutoff) restores specificity from `0.163` to `0.653` (BACC `0.641`). This quantitatively confirms why Pred-hERG 5.0 (trained on >20× more compounds) generalizes wider, and validates our architecture's two safeguards: prioritizing measured hERG labels first and gating Model B fallback calls at `p ≥ 0.70`.

---

## 8. Jamu Screening Results

Running the full grid screen (`combine.run_screen`, `notebooks/06_herbal_screening.ipynb`) across all **1,861 COCONUT jamu compounds × 342 measured CYP3A4-substrate drugs = 636,462 pairs** reconciles every compound and every pair:

| Compound Outcome (`jamu_compound_ledger.csv`) | Compounds | Share | Pair Grid Tier | Pairs | Share |
| --- | --- | --- | --- | --- | --- |
| Unknown (outside Model A domain) | 852 | 45.8% | Unknown | 291,384 | 45.8% |
| Not flagged (predicted non-inhibitor) | 691 | 37.1% | Not flagged | 258,264 | 40.6% |
| Medium tier only | 201 | 10.8% | Medium | 73,242 | 11.5% |
| **High tier (with ≥ 1 drug)** | **117** | **6.3%** | **High** | **13,572** | **2.1%** |
| **Total screened** | **1,861** | **100%** | **Total pairs** | **636,462** | **100%** |

Because Condition 1 depends solely on the phytochemical and Conditions 2–3 solely on the drug, every High-tier phytochemical pairs with the same 116 drugs; **the compound (`jamu_compound_ledger.csv`, not the pair count) is the meaningful experimental unit.**

### High-Tier Compounds by Plant Species

| Plant Species | High-Tier Compounds |
| --- | --- |
| *Zingiber officinale* | 84 |
| *Orthosiphon aristatus* | 13 |
| *Andrographis paniculata* | 13 |
| *Phyllanthus niruri* | 8 |
| *Curcuma longa* | 7 |
| *Curcuma xanthorrhiza* | 4 |

*(Counts sum to >117 because several phytochemicals occur in multiple jamu species.)*

### Top-Ranked Phytochemical Hypotheses

| Rank | Compound (COCONUT ID) | Plant Species | `P(inhibits CYP3A4)` | Tanimoto Similarity | Dominant SHAP Region |
| --- | --- | --- | --- | --- | --- |
| 1 | **Hinokinin** (`CNP0167387.1`) | *Phyllanthus niruri* | 0.979 | 0.404 | Fused benzodioxole / oxygenated ring core |
| 2 | **rac-Cubebin** (`CNP0247228.0`) | *Zingiber officinale* | 0.976 | 0.355 | Fused benzodioxole / oxygenated ring core |
| 3 | `CNP0099030.1` | *Zingiber officinale* | 0.959 | 0.380 | Aromatic / oxygenated core |

Both top hits are **dibenzylbutyrolactone lignans** containing methylenedioxyphenyl (benzodioxole) rings — a chemical motif independently well-known in cytochrome P450 medicinal chemistry for mechanism-based CYP3A4 inhibition (as seen in piperine and podophyllotoxin analogues). Even so, these remain computational hypotheses awaiting wet-lab IC50 confirmation.

---

## 9. Reproducibility, Testing & Demo Application

- **Automated tests (`tests/test_pipeline.py`):** **42 unit tests pass** (`python -m pytest -q`), covering Tanimoto similarity and applicability domain gating, Fisher's exact test and Benjamini–Hochberg FDR (checked against SciPy), drug salt/name normalization, all tier-assignment branches (including refuted-leg chain breaking and `rank_score = min`), whole-grid `combine.run_screen` reconciliation (checked cell-for-cell against pairwise evaluation), InChIKey connectivity lookup in COCONUT, training-overlap deduplication, and external prediction comparison.
- **Notebooks (`notebooks/01`–`06`):** all six execute cleanly top-to-bottom on a standard laptop with RDKit 2026.09, scikit-learn, SHAP, and SciPy.
- **Interactive demo (`app/streamlit_app.py`):** Streamlit interface accepting any phytochemical SMILES and panel drug, running the exact `src/applicability.py`, `src/combine.py`, and `src/explain.py` functions, displaying the tier verdict, three-condition evidence table, SHAP fragment drawings, applicability domain score, and explicit limitations.

---

## 10. Limitations & Scope of Claims

1. **Error compounding across chained models:** Model A (scaffold AUC 0.802) and Model B (external AUC 0.699) each carry false-positive and false-negative rates; chaining them multiplies error paths.
2. **Binary inhibition ignores potency and kinetics:** `CYP3A4_Veith` collapses weak reversible inhibitors and potent mechanism-based inactivators into one positive class, without IC50, Ki, or time-dependent inactivation modelling.
3. **In vitro hERG blockade is not clinical QT/TdP risk (M8 substitution):** TDC `hERG` labels measure channel blockade in vitro rather than clinical arrhythmia incidence, which also depends on free plasma concentration, multi-channel currents, and patient risk factors.
4. **A phytochemical is not a jamu product:** Detecting a predicted inhibitor in COCONUT for plant *X* says nothing about its concentration in a commercial jamu preparation, oral bioavailability, gut-wall/hepatic concentration, or matrix effects from the whole extract.
5. **Polar polyphenol false-negative blind spot:** Structure-based controls revealed that Model A under-scores small polar polyphenols (`quercetin`, `resveratrol`) because `MolLogP` (`r = +0.85`) dominates its splits; low scores on polar flavonoids should not be read as proof of safety.
6. **Hypothesis generation only:** Nothing produced by this pipeline establishes that any herb, jamu product, or herb–drug combination is clinically safe or unsafe. Every flagged compound is strictly a prioritization lead for laboratory assay testing.

---

## 11. Milestone Summary (M1–M12)

| Milestone | Deliverable | Status |
| --- | --- | --- |
| **M1** · Project scoping & framing | README with tier semantics and stated limitations | Done |
| **M2** · Repository & environment | GitHub repo, `requirements.txt`, local RDKit environment | Done |
| **M3** · Training data acquisition | Automated Dataverse download for TDC datasets | Done |
| **M4** · Pipeline architecture | Modular `src/` package and 6-notebook workflow | Done |
| **M5** · Core algorithm implementation | All core modules implemented; 42 unit tests passing | Done |
| **M6** · Herbal compound set | 1,861 jamu compounds extracted from 738,794 COCONUT rows | Done |
| **M7** · Model A & B training | Model A scaffold AUC 0.802; Model B 5-fold scaffold CV 0.869 ± 0.033 | Done |
| **M8** · Drug lookup tables | 342-drug measured substrate panel (23 measured hERG blockers) | Done (substituted) |
| **M9** · Explainability & statistics | SHAP additivity `3.55e-13`; 23/25 top motifs BH-confirmed | Done |
| **M10** · Screen & demo app | 117 High-tier jamu compounds; working Streamlit demo | Done |
| **M11** · External benchmarking | TDC leaderboards, unseen `hERG_Karim` (12,626 cpds) vs Pred-hERG 5.0, structure-based controls, plug-in HerbCYP comparator | Done |
| **M12** · Final report | This document (`REPORT.md`) | Done |

---

## 12. References

1. Huang, K., Fu, T., Gao, W., et al. (2021). *Therapeutics Data Commons: Machine Learning Datasets and Tasks for Drug Discovery and Development.* NeurIPS Datasets and Benchmarks Track. (`tdcommons.ai` — `CYP3A4_Veith`, `CYP3A4_Substrate_CarbonMangels`, `hERG`, `hERG_Karim`).
2. Veith, H., Southall, N., Huang, R., et al. (2009). *Comprehensive characterization of cytochrome P450 isozyme selectivity across chemical libraries.* Nature Biotechnology, 27(11), 1050–1055.
3. Carbon-Mangels, M., & Hutter, M. C. (2011). *Selecting relevant descriptors for classification by Bayesian estimates: a comparison with decision trees and support vector machines approaches for disparate data sets.* Molecular Informatics, 30(10), 885–895.
4. Karim, A., Lee, M., Balle, T., & Sattar, A. (2021). *CardioTox net: a robust predictor for hERG channel blockade based on deep learning meta-feature ensembles.* Journal of Cheminformatics, 13(1), 60.
5. Sorokina, M., Merseburger, P., Rajan, K., Yirik, M. A., & Steinbeck, C. (2021). *COCONUT online: Collection of Open Natural Products database.* Journal of Cheminformatics, 13(1), 2 (COCONUT 2.0, October 2026 release).
6. Braga, R. C., Alves, V. M., Silva, M. F. B., et al. (2015). *Pred-hERG: A novel web-accessible computational tool for predicting cardiac toxicity.* Molecular Informatics, 34(10), 698–701.
7. Sanches, M. N., Braga, R. C., Alves, V. M., & Andrade, C. H. (2024). *Pred-hERG 5.0: A new, larger, and more accurate web-accessible tool for predicting cardiac toxicity.* Journal of Chemical Information and Modeling.
8. Lundberg, S. M., Erion, G., Chen, H., et al. (2020). *From local explanations to global understanding with explainable AI for trees.* Nature Machine Intelligence, 2(1), 56–67.
9. Benjamini, Y., & Hochberg, Y. (1995). *Controlling the false discovery rate: a practical and powerful approach to multiple testing.* Journal of the Royal Statistical Society: Series B, 57(1), 289–300.
