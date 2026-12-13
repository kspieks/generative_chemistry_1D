# Handa CDK2 selectivity generation example (E3)

A multi-objective REINVENT bias example: generate molecules predicted **potent on CDK2** and
**inactive on GSK3 and EGFR** (kinase selectivity), within lipophilicity, solubility, and
molecular-weight windows, avoiding flagged substructures. Built to re-test the scoring-aggregation
comparison (batch-norm vs fixed) from E2 on an independent target domain.

Relationship to E3: this directory supplies the datasets (`data/`) and the RF prediction models
(`pred_models/`) that the E3 experiment scored against. The E3 run is driven by a standalone harness
(`docs/experiments/e3_harness/`, analyzed in `docs/experiments/E3_handa_kinase_selectivity.md`) that
reads this directory's models and data but reimplements the bias loop, so it does **not** use
`input_bias_handa.yml`. That file is a ready-to-run template encoding E3's recommended scoring for
your own runs.

## Data provenance

Source: [Handa, Thomas, Kageyama, Iijima & Bender, "On the difficulty of validating molecular
generative models realistically: a case study on public and proprietary data," J. Cheminformatics
2023, 15:112](https://doi.org/10.1186/s13321-023-00781-1). The five public datasets are the paper's
Additional files 1–5, drawn from ExCAPE-DB: DRD2, GSK3, CDK2, EGFR, ADRB2. Each sheet is
`[Pseudo_time_series, CID, SMILES, pXC50]`. The pseudo-time axis (Handa's rediscovery variable) is
not used here.

Download the five `Supporting_Dataset_*.xlsx` from the article, then:

```
uv run --with openpyxl python prepare_data.py --src <dir_with_the_xlsx>
```

`prepare_data.py` drops potential outlier pXC50 (> 12; only affects DRD2), standardizes with the repo
`clean_smiles` (desalt, heavy-atom/element filter, strip stereo, canonicalize, dedupe by InChIKey),
collapses duplicate SMILES by median pXC50, and writes `data/<target>_cleaned.csv` plus
`data/handa_combined.csv`. The cleaned CSVs are committed; the raw xlsx and the RF pkls are not.

### Target biology

The paper chose targets for diversity (GPCR / kinase / kinase-receptor). CDK2 and GSK3 are both
CMGC-group kinases (genuinely cross-reactive); EGFR is a receptor tyrosine kinase (more distant);
DRD2 and ADRB2 are class A aminergic GPCRs (unrelated to the kinases). Only the kinases form a
meaningful selectivity task, so the primary task is CDK2 potent with GSK3 (hard) and EGFR (easier)
as anti-targets. DRD2/ADRB2 are excluded from the primary task (see "GPCR exclusion").

### Resulting counts

| target | role | raw | cleaned | pXC50 median | ≥7 | ≤6 |
|--------|------|----:|--------:|-------------:|---:|---:|
| CDK2 | primary potency | 2065 | 2042 | 5.97 | 547 | 1057 |
| GSK3 | anti-target | 4646 | 4614 | 5.40 | 799 | 3061 |
| EGFR | anti-target | 4777 | 4706 | 6.01 | 1407 | 2348 |
| DRD2 | (GPCR, excluded) | 4341 | 4088 | 6.70 | 1629 | 1071 |
| ADRB2 | (GPCR, excluded) | 2616 | 2544 | 5.45 | 625 | 1535 |

## Scoring objectives and cutoffs

Absolute activity tiers from the paper (high ≥ 7, low ≤ 6): potent = pXC50 ≥ 7,
inactive = ≤ 6. `scale = [acceptable, worst, best]` (maximize → best high; minimize → best low),
with min/max from each cleaned dataset.

| objective | type | direction | scale |
|-----------|------|-----------|-------|
| `rf_cdk2` | RF regression | maximize | `[7.0, 2.91, 10.00]` |
| `rf_gsk3` | RF regression | minimize | `[6.0, 10.89, 1.30]` |
| `rf_egfr` | RF regression | minimize | `[6.0, 11.52, 1.60]` |
| `rf_lipo` | RF regression | window | `[1, 3, 0, 4]` |
| `rf_logSolubility` | RF regression | window | `[-7, -4, -8, 0]` |
| `mw` | RDKit calc | window | `[450, 550, 300, 700]` |

**Cutoff feasibility rule (from E3):** an absolute cutoff's difficulty is set by where it sits
relative to the model's training-distribution median. For an **anti-target**, "inactive ≤ T" is
achievable only if T is at or above the training median — true for GSK3 (5.40) and EGFR (6.01). For
a **potent target**, the closer "≥ T" is to the median, the easier — CDK2's median is 5.97, so
"≥ 7" is a top-quartile stretch (its RF predicts ≥ 7 for only ~24% of molecules), which is why E3's
absolute selectivity rate is lower than E2's (where VEGFR2's median was 7.05). See the E3 report.

## GPCR exclusion

DRD2 and ADRB2 are kept out of the primary task. A smoke test adding them as anti-targets dropped the
anti-rate from ~0.89 to ~0.34 — not because the molecules are GPCR-active, but because **DRD2's
training median (6.70) sits above the ≤ 6 inactive threshold**, so its RF predicts ~6 for essentially
any molecule, which causes the objective of "DRD2 ≤ 6" to by nearly unsatisfiable. 
In contrast, ADRB2 (median 5.45) is the opposite — trivially satisfied, adding no selectivity pressure. 
Their RF models are trained (for the smoke test and a possible future GPCR-selectivity sub-study) but not used in the primary task.

## Structural alerts

The same 8 substructure alerts as the ChEMBL example, SMARTS from Pat Walters'
[`rd_filters`](https://github.com/PatWalters/rd_filters/blob/master/rd_filters/data/alert_collection.csv),
applied additively and clamped: `final = clip(objective_score + Σ delta, floor, 1)`, delta −0.2 each
(hydrazine, aromatic nitro, Michael acceptor, pyrrole PAINS, rhodanine PAINS, epoxide/aziridine,
isocyanate/isothiocyanate, quinone). `substructure_floor` defaults to 0.

## Generative prior

E3 uses the repo ChEMBL prior `pretrained_models/reinvent/chembl/` (same as E2; Br/Cl token support).
A prior trained only on the Handa datasets could be a viable target-focused alternative.

## Reproduce

The per-target datasets in `data/` are committed. The seven RF models (`pred_models/*.pkl`) are
gitignored and regenerated from those datasets by step 2 below; training uses a fixed `random_state`,
so rebuilt models reproduce the predictions used in the experiments. The small `rf_*_preds.csv` files
are kept for model-quality parity plots.

Four yaml configs are used: three to train the models (the `pred_model` config trains from one input
file at a time, and the models come from three datasets) and one for the bias loop.
- `input_pred_models.yml` — trains the 5 Handa RF models (cdk2, gsk3, egfr, drd2, adrb2) from
  `data/handa_combined.csv`. drd2/adrb2 are trained only for the smoke test or a potential GPCR study.
- `input_lipo.yml` — trains `rf_lipo` from the step_by_step lipophilicity dataset.
- `input_esol.yml` — trains `rf_logSolubility` from the fully_automated ESOL dataset.
- `input_bias_handa.yml` — the REINVENT bias loop; references all six primary-task objectives (five
  RF models + MW) and encodes E3's recommended scoring (batch_norm + inverse_fraction, std_k 1.0,
  substructure_floor 0.0).

```
# step 0 (optional): rebuild data/ from the downloaded xlsx
uv run --with openpyxl python prepare_data.py --src <dir_with_the_xlsx>

# step 1: train one RF per target -> pred_models/
../../.venv/bin/python ../../gen_chem_1D/pred_models/train_pred_models.py --yaml_file input_pred_models.yml  # cdk2, gsk3, egfr, drd2, adrb2
../../.venv/bin/python ../../gen_chem_1D/pred_models/train_pred_models.py --yaml_file input_lipo.yml         # lipo
../../.venv/bin/python ../../gen_chem_1D/pred_models/train_pred_models.py --yaml_file input_esol.yml         # logSolubility

# step 2: run the REINVENT bias loop with the recommended scoring
mkdir -p gen_model
../../.venv/bin/python ../../gen_chem_1D/gen_models/reinvent/train_agent.py --yaml_file input_bias_handa.yml
```
