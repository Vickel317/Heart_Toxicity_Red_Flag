# Herb-Drug Cardiac Risk Screening (jamu x prescription drugs)

Computational biology course project.

## The question

Jamu (Indonesian herbal medicine) is often taken at the same time as
prescription drugs. Some plant compounds inhibit CYP3A4, the liver enzyme that
clears a large share of all drugs. If a drug depends on CYP3A4 for clearance,
and that same drug also blocks the hERG potassium channel, then slower
clearance could raise its blood level and lengthen the QT interval.

This project builds a narrow screen that lists which (herb compound, drug) pairs
sit on that path, so they can be prioritised for laboratory testing.

## The pipeline, end to end

Each notebook has one job, and the files one writes are the files the next
reads. Nothing is hand-entered at any step.

```
 raw data                            notebook              artefacts written
 -----------------------------------------------------------------------------
 CYP3A4_Veith          (12,328)  ->  01 data loading   ->  X_cyp3a4.npy, y_cyp3a4.npy
 hERG                  (655)         download +            X_herg.npy, y_herg.npy
 CYP3A4_Substrate      (670)         featurise             cyp3a4_clean.csv, herg_clean.csv
                                        |
 X_cyp3a4 / y_cyp3a4               ->  02 Model A       ->  model_a.joblib
                                       train, scaffold       domain_a.npz
                                       split, domain gate    split_a.npz
                                        |
 X_herg / y_herg                   ->  03 Model B       ->  model_b.joblib
                                       scaffold-grouped CV
                                        |
 model_a + split_a                 ->  04 SHAP          ->  motif_enrichment.csv
 COCONUT (jamu compounds)              attribution,          shared_fragments.csv
                                       enrichment tests      reference_compounds.csv
                                        |
 CYP3A4_Substrate + hERG           ->  05 drug panel    ->  screen_drugs.csv (342 drugs)
                                       conditions 2 and 3
                                        |
 COCONUT bulk export               ->  06 the screen    ->  herb_compounds.csv (1,861)
 + model_a + model_b                   conditions 1-3        jamu_scores.csv
 + domain_a + screen_drugs             over all 636,462      jamu_compound_ledger.csv
                                       pairs                 flagged_compounds.csv
                                                             flagged_pairs_high.csv
```

Notebooks 02 and 03 must run before 04, 06 and the app, because they write the
model and domain files everything else loads.

## Where the jamu compounds come from

This is set out stage by stage, with the raw file on screen, in **stage 1 of
notebook 06**. In short:

| Step | Result |
| --- | --- |
| COCONUT 2.0 bulk CSV export, downloaded by hand into `data/raw/` | 738,793 rows, 44 columns |
| rows whose free-text `organisms` field mentions one of the 6 genera (cheap prescreen) | 4,493 |
| whole-word match against the species synonym lists in `coconut.JAMU_SPECIES` | 1,861 |
| collapse rows sharing a COCONUT identifier, merging their species | 1,861 |
| RDKit parses the `canonical_smiles` column | 1,861, none dropped |

**Every jamu structure in this project is the `canonical_smiles` value of a
COCONUT row.** No structure is drawn, typed in or edited. The synonym lists
exist because `organisms` is contributed by many upstream databases, so
searching the accepted binomial alone loses most rows for *Curcuma
xanthorrhiza* and *Orthosiphon aristatus* - and a lost row looks exactly like
"this plant has no recorded compounds".

What is **not** done to the structures, stated because it limits the output:
no desalting, no neutralisation, no stereochemistry stripping, no
drug-likeness filter. Stereoisomers therefore remain separate rows, so a few
structures appear twice under adjacent identifiers with near-identical scores.

## The three conditions

A pair is flagged only if all three hold:

1. **The herb compound inhibits CYP3A4.** Predicted by Model A.
2. **The drug is cleared by CYP3A4.** Measured; a lookup, never a prediction.
3. **The drug blocks hERG.** Measured where an assay exists (23 drugs),
   predicted by Model B otherwise (319 drugs).

| Tier | Meaning |
| --- | --- |
| High | All three conditions hold, and both model legs are confident. |
| Medium | Two of three hold, or all three with at least one leg borderline. |
| Unknown | The compound falls outside Model A's applicability domain, so condition 1 has no answer. |
| Not flagged | A link is actively refuted, or too few links hold. |

The two model probabilities are never multiplied together. Random forest
outputs are not calibrated, so their product has no meaning. A continuous score
exists only to rank pairs **inside** a single tier, and it is the **weaker of
the two model legs**, so a pair ranks no higher than its weakest evidence.

### How "borderline" is counted

A model leg is a firm yes at `p >= 0.70`, a firm no at `p <= 0.30`, and
borderline in between. A borderline leg counts as a **weak hold**, not as a
failure.

That distinction is what makes the Medium tier's second case reachable at all.
The yes band and the confidence band use the same 0.70 cut-off, so if
borderline counted as a failure then "all three hold but one leg is borderline"
could never occur.

The lookup leg has no weak form: a drug is listed as a measured CYP3A4
substrate or it is not, and `not in table` is a gap in the source rather than a
weak yes, so it never counts as a hold.

## Results

Every notebook runs end to end with no errors. `python -m pytest -q` runs 42
tests; all pass. The full M12 write-up is in [REPORT.md](REPORT.md).

| Measure | Value | Target / Reference |
| --- | --- | --- |
| Model A, random split ROC-AUC | 0.913 | - |
| Model A, **scaffold split** ROC-AUC | **0.802** | >= 0.80 (met) |
| Model A, **scaffold split** AUPRC (TDC metric) | **0.793** | TDC Morgan+MLP 0.827 / MapLight+GNN 0.916 |
| Model B, scaffold-grouped CV ROC-AUC | **0.869 +/- 0.033** | >= 0.85 (met); TDC MapLight 0.871 |
| Model B, external unseen `hERG_Karim` (12,626 cpds) | ROC-AUC **0.699**, BACC **0.641** (p >= 0.70) | Pred-hERG 5.0: ROC-AUC 0.810, BACC 0.860 |
| Held-out drugs outside Model A's domain | 4.7% | - |
| Jamu compounds outside Model A's domain | 45.8% | reported, not hidden |
| SHAP additivity error (Model A, log-odds) | 3.6e-13 | - |

### The screen covers everything it loaded

All 1,861 compounds and all 1,861 x 342 = 636,462 pairs receive an outcome, and
the counts are reconciled against those products inside notebook 06. The High
tier is a subset of the output, not the extent of the analysis.

Per compound, over the whole 342-drug panel:

| Outcome | Compounds | Share |
| --- | --- | --- |
| Unknown: outside Model A's domain | 852 | 45.8% |
| Not flagged: predicted non-inhibitor | 691 | 37.1% |
| Medium tier only | 201 | 10.8% |
| High tier with at least one drug | 117 | 6.3% |
| **total screened** | **1,861** | 100% |

Per pair:

| Tier | Pairs | Share |
| --- | --- | --- |
| Unknown | 291,384 | 45.8% |
| Not flagged | 258,264 | 40.6% |
| Medium | 73,242 | 11.5% |
| High | 13,572 | 2.1% |
| **total** | **636,462** | 100% |

Pair counts are the wrong unit for reading this screen - they mostly reflect
how many drugs are in the panel - so `jamu_compound_ledger.csv` is the table to
work from. It has one row per compound screened, with its domain verdict, its
condition 1 probability, how many drugs fall into each tier against it, and a
single `outcome` label.

### The shortlist

Top hits are Hinokinin (0.979, *Phyllanthus niruri*) and rac-Cubebin (0.976,
*Zingiber officinale*), both dibenzylbutyrolactone lignans, and in both cases
the largest positive SHAP contribution falls on the fused aromatic/5-ring
oxygenated system rather than on the periphery. *Zingiber officinale*
contributes 84 of the 117 High-tier compounds.

### Validation, controls, and what did not transfer cleanly

**Structure-based controls partially validate the screen and expose a polar-polyphenol blind spot.**
Matching COCONUT by 14-character InChIKey connectivity (`coconut.lookup_by_inchikey`,
notebook 04) recovers all 16 literature controls — including piperine,
bergamottin and curcumin, whose COCONUT `name` column is blank. Separating
training-set overlap (`piperine` 0.962, `ketoconazole` 0.988) from truly
unseen or held-out in-domain compounds shows that Model A confidently flags
lipophilic inhibitors (`berberine` 0.864, `6',7'-dihydroxybergamottin` 0.760,
`silybin` 0.734 above 0.70; `naringenin` 0.620, `curcumin` 0.593, `bergamottin`
0.520 above 0.50), cleanly rejects unseen negative controls (`caffeine` 0.004,
`salicylic acid` 0.002), and gates alien scaffolds (`andrographolide`,
`hyperforin`) as Unknown. However, it misses small polar polyphenols
(`quercetin` 0.106, `resveratrol` 0.159), consistent with `MolLogP` (r = +0.85)
and `NumHDonors` (r = -0.66) driving Model A. All ranked hits remain untested
hypotheses.

**The transfer from drug chemistry to plant chemistry is partial.** Of the 25
fragments Model A relies on most, 12 are enriched both among drug inhibitors
and among flagged jamu compounds, 9 barely occur in these plants at all, and 4
point the other way (`shared_fragments.csv`, notebook 04 Part 4).

**External benchmarking (M11, notebooks 03 and 06).** On 12,626 unseen
`hERG_Karim` compounds (819 structural overlaps removed by InChIKey), Model B
drops from 0.869 scaffold CV to 0.699 ROC-AUC (BACC 0.641 at our High-tier
cutoff `p >= 0.70` vs 0.561 at `p >= 0.50`, compared with Pred-hERG 5.0's
0.810 ROC-AUC / 0.860 BACC trained on 14,364 compounds) — justifying why
measured hERG labels come first and Model B is a `p >= 0.70` fallback. For
Model A, `github.com/Gumgo91/HerbCYP` is unavailable (404); Stage 9 of
notebook 06 benchmarks Model A against the TDC `CYP3A4_Veith` AUPRC leaderboard
and wires `benchmark.compare_external_predictions` for any external CYP3A4 CSV.

## Data

Notebook 01 pulls three files from Harvard Dataverse automatically. COCONUT is
the only manual download.

| Dataset | Used for |
| --- | --- |
| `CYP3A4_Veith` | Model A training, condition 1 |
| `CYP3A4_Substrate_CarbonMangels` | condition 2, measured substrate labels |
| `hERG` | Model B training and condition 3 |
| [COCONUT 2.0](https://coconut.naturalproducts.net/download) | the jamu compounds (manual, ~700 MB csv into `data/raw/`) |

The FDA substrate table and the CredibleMeds QTdrugs list were the original
plan for conditions 2 and 3. Neither is usable as a dataset: the FDA page is
HTML whose CYP3A row lists only midazolam and triazolam, which are *index*
substrates for designing interaction studies rather than a substrate list, and
CredibleMeds puts bulk download behind a commercial licence. Notebook 05
explains the substitution and what it costs: the hERG label is in vitro channel
blockade, not clinical torsades risk, so the output is a mechanistic hypothesis
list rather than a clinical risk list.

## Code

| Module | Contents |
| --- | --- |
| `src/features.py` | SMILES to 2048 Morgan counts + 10 descriptors, and the binary fingerprint the domain gate needs |
| `src/models.py` | the two trainers and the scaffold split helpers |
| `src/applicability.py` | Tanimoto k-NN density domain gate |
| `src/coconut.py` | the COCONUT bulk filter, species synonyms, InChIKey structure lookup, and per-stage row counts |
| `src/names.py` | drug name normalisation for joining the drug tables |
| `src/combine.py` | the three conditions, the tier rule, and the whole-grid screen |
| `src/stats.py` | Fisher's exact test and Benjamini-Hochberg |
| `src/explain.py` | SHAP, bit-to-substructure mapping, per-atom attribution |
| `src/benchmark.py` | M11 external benchmarking (overlap deduplication, TDC/Pred-hERG metrics, InChIKey comparator) |
| `app/streamlit_app.py` | single-pair demo, calling the same functions as the notebooks |
| `REPORT.md` | M12 final project report |

`combine.run_screen` is the entry point for the screen. It evaluates the herb
side once per compound and the drug side once per drug, then tiers every pair:
because conditions 2 and 3 depend only on the drug and condition 1 only on the
compound, the rule is applied to each distinct combination of states and
expanded over the grid. `tests/test_pipeline.py` asserts that this matches a
pair-by-pair evaluation cell for cell.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
jupyter lab
```

Run the notebooks in order, 01 to 06. Notebook 06 scans the COCONUT export on
its first run (about half a minute) and caches the result as
`herb_compounds.csv` plus `herb_compounds_stages.json`; delete the CSV after
editing `JAMU_SPECIES` or the stale compound list is reused.

Tests:

```bash
python -m pytest -q
```

Demo app:

```bash
streamlit run app/streamlit_app.py
```

It reports which notebook to run if an artefact is missing, rather than
substituting a placeholder number.

Downloaded files go in `data/raw/`, derived files in `data/processed/`. Both are
gitignored, so nothing large or licence-restricted ends up in the repo.

### If RDKit will not import on Windows

```
ImportError: DLL load failed while importing rdBase:
An Application Control policy has blocked this file.
```

This is Windows **Smart App Control** blocking RDKit's unsigned compiled
libraries. Reinstalling does not help, because the replacement binaries are
blocked too. Check it with:

```powershell
Get-ItemProperty 'HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy' |
  Select-Object VerifiedAndReputablePolicyState   # 1 = on, 0 = off, 2 = evaluation
```

Two ways round it:

- **Google Colab**, which the build plan already allows for. Nothing in this
  repo depends on running locally, and the CYP3A4 training is faster there.
- **Turn Smart App Control off**, in Windows Security -> App & browser control.
  Note that this is one way: re-enabling it requires resetting Windows.

Everything downstream of a fingerprint is pure numpy, scipy and sklearn, so the
test suite runs with Smart App Control left on.

## Limitations

These are not footnotes. They decide what the output is allowed to mean.

- **Chaining two imperfect models compounds errors.** Model A and Model B each
  have their own false positive and false negative rate. Putting them in series
  multiplies the ways a flagged pair can be wrong, and the tier label does not
  repair that.
- **Binary inhibits / does not inhibit ignores strength.** A weak inhibitor and
  a potent one get the same label. Real risk depends on how strongly and at
  what concentration.
- **Unknown is the largest single group.** 852 compounds (45.8%) are outside
  Model A's domain and have no condition 1 answer. They are not safe compounds;
  they are unscored compounds.
- **Jamu is a multi-compound extract.** "Compound X inhibits CYP3A4" does not
  mean a jamu product containing plant X is dangerous. Dose, how much of the
  compound is actually in the product, absorption, and the rest of the extract
  all matter and none of them are modelled here.
- **Every output is a hypothesis for lab testing, never a safety claim.**
  Nothing this project produces says a specific herb, product, or combination
  is safe or unsafe for a person. It only says which pairs look worth measuring
  first.
