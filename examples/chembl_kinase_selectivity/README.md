# ChEMBL kinase selectivity generation example (E2)

A multi-objective REINVENT bias example: generate molecules predicted **potent on VEGFR2**
and **inactive on FLT3, FGFR1, CSF1R** (kinase selectivity), while hitting lipophilicity,
solubility, and molecular-weight windows and avoiding flagged substructures. Built to
re-test the scoring-aggregation comparison (batch-norm vs fixed) in a >2-objective regime.

Relationship to E2: this directory supplies the datasets (`data/`) and the six RF prediction
models (`pred_models/`) that the E2 experiment scored against. The E2 run itself is driven by a
standalone harness (`docs/experiments/e2_harness/`, analyzed in
`docs/experiments/E2_chembl_kinase_scoring.md`) that reads this directory's models and data but
reimplements the bias loop, so it does **not** use `input_bias_kinase.yml`. The
`input_bias_kinase.yml` here is a ready-to-run template encoding E2's recommended scoring for your
own runs.

This README documents the data provenance, the cleaning steps (so results are reproducible), and
the chosen cutoffs.

## Data provenance

| target | role | source | ChEMBL release |
|--------|------|--------|----------------|
| VEGFR2 (CHEMBL279) | primary potency | Landrum "max curation" IC50 set | 32 |
| FLT3 (CHEMBL1974) | anti-target | Landrum "max curation" IC50 set | 32 |
| FGFR1 (CHEMBL3650) | anti-target | raw ChEMBL REST API | 37 |
| CSF1R (CHEMBL1844) | anti-target | raw ChEMBL REST API | 37 |

VEGFR2/FLT3 come from [Landrum & Riniker, "Combining IC50 or Ki Values From Different Sources is a
Source of Significant Noise", ChemRxiv 2024](https://doi.org/10.26434/chemrxiv-2024-2smhk) ([data
repo](https://github.com/rinikerlab/overlapping_assays)). FGFR1/CSF1R are not in that set, so
they were pulled raw from the ChEMBL REST API and cleaned with the simpler pipeline below.

Note: VEGFR2/FLT3 come from ChEMBL 32 (the Landrum release). FGFR1/CSF1R were pulled from the live
ChEMBL REST API on 2026-12-08, when the current release was ChEMBL 37 (prepared May 2026); the script
does not record the release, so this is inferred from the pull date. Re-running
`2_download_clean_chembl.py` later will query whatever release is then current and may return
different rows — the committed `data/` CSVs are the reproducible snapshot. The two-release mix is
documented for transparency and is acceptable for a methods demo.

Note: the Landrum repo's FLT3 file contents are swapped vs its YAML `num_points`. The file
named `target_CHEMBL1974-1` actually holds the larger set (516 rows, median 7.21); `-2`
holds 203. We use the larger set by content.

## Cleaning steps

Both paths reuse `gen_chem_1D/data/data_cleaning.py::clean_smiles` (remove unrenderable
SMILES, keep largest fragment = desalt, filter by heavy-atom count + supported elements,
strip stereochemistry, canonicalize, dedupe by InChIKey).

Landrum targets (`1_download_clean_landrum.py`): download csv.gz -> median pChEMBL per compound
(median collapses replicate measurements robustly, resisting outlier assays) -> `clean_smiles`.

Raw-ChEMBL anti-targets (`2_download_clean_chembl.py`):
1. REST query: `standard_type=IC50`, `pchembl_value` not null, target = the CHEMBL id.
2. drop rows with any `data_validity_comment`.
3. keep `standard_relation = '='` (drop censored).
4. median pChEMBL per compound; drop compounds with replicate spread std > 1.0 pChEMBL unit
   (our heuristic for dropping compounds with inconsistent replicate measurements).
5. `clean_smiles`.

Methodology note: the Landrum & Riniker paper motivates caution when combining IC50 values from
different sources, but its recommendation is upstream of this — it curates *which assays* may be
combined using ChEMBL assay metadata ("maximal curation") and does not prescribe a per-compound
median or an SD-based replicate filter. The median aggregation and the spread filter above are our
own simpler heuristics, not the paper's method; we did not implement maximal curation.

### Resulting counts

| target | raw IC50 | unique compounds | after spread filter | final cleaned |
|--------|---------:|-----------------:|--------------------:|--------------:|
| VEGFR2 | 1751 | 1682 | — | 1635 |
| FLT3   | 516  | 508  | — | 499  |
| FGFR1  | 5853 | 3594 | 3399 | 3284 |
| CSF1R  | 3303 | 2251 | 2241 | 2157 |

Reading the columns:
- **unique compounds:** after collapsing replicate measurements to one median pChEMBL per compound.
- **after spread filter** (raw-ChEMBL anti-targets only): drops compounds whose replicate pChEMBL
  values disagree by std > 1.0 unit (our heuristic for inconsistent measurements). The Landrum
  VEGFR2/FLT3 sets are already curated, so no spread filter is applied there (—).
- **final cleaned:** after `clean_smiles` — removes molecules that fail to parse, fall outside the
  heavy-atom-count or supported-element limits, or collapse to a duplicate InChIKey after
  desalting/standardization. (E.g. VEGFR2 loses 47 compounds here, FGFR1 loses 115.)

## Scoring objectives and cutoffs

Potency cutoff rule (set with the project owner): acceptable = 60th percentile of the
dataset, worst = min, best = max. For the three anti-targets this is mirrored — acceptable
= 40th percentile, and worst/best are swapped (worst = max, best = min) so that **low**
predicted potency scores high.

| objective | type | direction | scale `[acc, worst, best]` or window |
|-----------|------|-----------|--------------------------------------|
| `rf_vegfr2` | RF regression | maximize | `[7.30, 4.26, 9.70]` |
| `rf_flt3` | RF regression | minimize | `[6.89, 10.00, 4.00]` |
| `rf_fgfr1` | RF regression | minimize | `[6.94, 10.00, 4.05]` |
| `rf_csf1r` | RF regression | minimize | `[7.40, 9.70, 4.24]` |
| `rf_lipo` | RF regression (existing) | window | `[1, 3, 0, 4]` |
| `rf_logSolubility` | RF regression (existing, ESOL) | window | `[-7, -4, -8, 0]` |
| `mw` | RDKit calc | window | `[450, 550, 300, 700]` |

## Structural alerts (substructure penalties)

SMARTS from Pat Walters' `rd_filters`:
https://github.com/PatWalters/rd_filters/blob/master/rd_filters/data/alert_collection.csv

Applied additively and clamped: `final = clip(objective_score + Σ delta, floor, 1)`, where each
matched alert contributes its `delta`. **Penalty-weight guide** (delta values):
- `-0.2` mild penalty (discourage, still allowed)
- `-0.5` strong discouragement
- `-1`   forbidden (floor 0 → reward driven to 0; negative floor → active suppression)
- `+0.2` modest reward (bias *toward* a liked scaffold — REINVENT cannot reward via substructure,
  only penalize; this repo can do both)

`substructure_floor` defaults to 0 (rewards stay in [0,1]); set it negative (e.g. −1) only to push
the agent below neutral for a truly forbidden group.

The 8 alerts used here (delta −0.2 each):
1. hydrazine `N[NH2]` — Brenk et al. 2008, ChemMedChem 3:435 (doi:10.1002/cmdc.200700139).
2. aromatic nitro `[N+](=O)[O-]` — Kazius et al. 2005, J Med Chem 48:312 (doi:10.1021/jm040835a).
3. Michael acceptor `C=!@CC=[O,S]` — Brenk et al. 2008.
4. pyrrole (PAINS) — Baell & Holloway 2010, J Med Chem 53:2719 (doi:10.1021/jm901137j).
5. rhodanine `C(=C)1SC(=S)NC(=O)1` — Baell & Holloway 2010.
6. epoxide/aziridine `C1[O,S,N]C1` — Brenk et al. 2008 (Glaxo).
7. isocyanate/isothiocyanate `N=C=[S,O]` — Brenk et al. 2008 (Glaxo).
8. quinone `O=C1[#6]~[#6]C(=O)[#6]~[#6]1` — Glaxo hard filter (redox-active).

## Generative prior

E2 uses the repo ChEMBL prior `pretrained_models/reinvent/chembl/` (Br/Cl token support). A prior
trained only on this experiment's datasets (~12.7k molecules) would be a viable target-focused
alternative.

## Reproduce

The per-target datasets in `data/` are committed. The six RF models (`pred_models/*.pkl`, ~94 MB)
are gitignored and regenerated from those datasets by step 3 below. Training uses a fixed
`random_state`, so the rebuilt models reproduce the predictions of the models used in the
experiments (verified: 0.0 prediction difference for `rf_lipo` over a 20-molecule sample, despite a
newer scikit-learn). The small `rf_*_preds.csv` files are kept for model-quality parity plots.

Four yaml configs are used: three to train the models (the `pred_model` config trains from one input
file at a time, and the six RF models come from three separate datasets) and one for the bias loop.
- `input_pred_models.yml` — trains the 4 kinase RF models (vegfr2, flt3, fgfr1, csf1r) from
  `data/kinase_combined.csv`.
- `input_lipo.yml` — trains `rf_lipo` from the step_by_step lipophilicity dataset.
- `input_esol.yml` — trains `rf_logSolubility` from the fully_automated ESOL dataset.
- `input_bias_kinase.yml` — the REINVENT bias loop; references all six trained models and encodes
  E2's recommended scoring.

```
# (optional) rebuild the datasets from source -- requires network:
../../.venv/bin/python 1_download_clean_landrum.py   # VEGFR2 + FLT3 -> data/
../../.venv/bin/python 2_download_clean_chembl.py    # FGFR1 + CSF1R -> data/
../../.venv/bin/python 3_combine_kinase_data.py      # -> data/kinase_combined.csv

# step 3: train one RF per target -> pred_models/
../../.venv/bin/python ../../gen_chem_1D/pred_models/train_pred_models.py --yaml_file input_pred_models.yml  # vegfr2, flt3, fgfr1, csf1r
../../.venv/bin/python ../../gen_chem_1D/pred_models/train_pred_models.py --yaml_file input_lipo.yml         # lipo
../../.venv/bin/python ../../gen_chem_1D/pred_models/train_pred_models.py --yaml_file input_esol.yml         # logSolubility

# step 4: run the REINVENT bias loop with the recommended scoring (see input_bias_kinase.yml)
mkdir -p gen_model
../../.venv/bin/python ../../gen_chem_1D/gen_models/reinvent/train_agent.py --yaml_file input_bias_kinase.yml
```
