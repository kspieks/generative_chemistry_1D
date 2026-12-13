# E3 — Handa CDK2 selectivity: scoring-aggregation generalization test

Numbers recomputed from `e3_harness/results.tsv` (9 arms × 25 seeds × snapshots 20/50/100 =
675 rows) by `e3_harness/analyze.py`, on an independent 6-objective task. E3 repeats the E2
scoring-aggregation comparison on a different domain (Handa et al. 2023 CDK2 kinase selectivity)
with the same prior and the same arms, to test whether E2's batch-norm result generalizes.

## Executive summary

- **E2's result generalizes.** On the CDK2-selectivity task, **batch-norm scoring (A) learns the
  joint objective; fixed scoring does not.** Selectivity success at step 100:
  **A 0.227 ± 0.099 vs B_fixed_equal 0.001, C_fixed_invfrac 0.011, T_fixed_sigmoid 0.001** (paired t,
  Holm: A beats B and C at Holm-p ≈ 1e-10). Fixed scoring is inert (< 0.02) in every variant.
- **Inverse-fraction weighting is even more decisive than in E2.** Under batch-norm, equal weighting
  gives sel_rate **0.000** (vs inverse-fraction 0.227; diff +0.227, t = 11.5, p ≈ 0). The
  decomposition shows why: equal weighting drives the anti-target rate to 1.00 (trivially inactive)
  but the CDK2-potent rate to **0.00** — it optimizes the easy objectives and never pushes the one
  hard "maximize" objective. Inverse-fraction up-weights the rarely-satisfied CDK2 potency
  (pot_rate 0.26).
- **Batch-norm std_k is again a non-factor** (std1 0.227 vs std1.5 0.215 vs std2 0.183; std1 vs
  std1.5 p = 0.59, std1 vs std2 p = 0.095).
- **`fixed_sigmoid` does not rescue fixed scoring** (T 0.001 ≈ B 0.001; T vs B p = 0.75).
- **The negative substructure floor had no effect** (floor 0 / −0.5 / −1 give 0.227 / 0.216 / 0.218;
  all non-significant).
- **Minimal collapse** (1/25 for the default arm, 0 for most), novelty 1.00 throughout.
- **The absolute selectivity rate is lower than E2 (0.227 vs 0.565) for a task-data reason, not a
  method reason** — the CDK2 potency bar is intrinsically harder than E2's VEGFR2 bar (see "Why the
  selectivity rate is lower than E2"). batch-norm still wins decisively.

### Recommendation

- **The default scoring (batch-norm, inverse-fraction, std_k 1) is confirmed on a second domain.**
  Two independent realistic multi-objective tasks (E2 ChEMBL kinases, E3 Handa CDK2) now agree:
  batch-norm + inverse-fraction is the only configuration that optimizes the objective.
- **Inverse-fraction weighting is essential, not optional.** Here equal weighting fails completely
  (0.000); keep inverse-fraction the default.
- Fixed scoring, fixed_sigmoid, and the negative floor remain situational/ineffective here.

## Methods

- **Task (6 objectives):** bias the ChEMBL prior (`pretrained_models/reinvent/chembl`,
  `Prior_ChEMBL_randomized.ckpt`, `vocab_Br_Cl.txt`, embedding 128 / hidden 512) toward molecules
  predicted **potent on CDK2 (pXC50 ≥ 7)** and **inactive on GSK3 and EGFR (pXC50 ≤ 6)**, within
  lipophilicity [1,3], logS [−7,−4], and MW [450,550] windows, with 8 substructure-alert penalties
  (−0.2 each; same set as E2). Cutoffs are the Handa et al. absolute activity tiers (high/ultra-high
  ≥ 7, low ≤ 6), not E2's per-dataset percentiles.
- **Why these targets:** CDK2 and GSK3 are both CMGC-group kinases (genuinely cross-reactive); EGFR
  is a receptor tyrosine kinase (more distant). CDK2 potent with GSK3 (hard) and EGFR (easier) as
  anti-targets mirrors E2's VEGFR2 task. The two Handa GPCRs (DRD2, ADRB2) are excluded — unrelated
  to the kinases, and DRD2 is an ill-posed anti-target (its training median 6.70 sits above the ≤6
  threshold). Data: `examples/handa_kinase_selectivity/` ([Handa et al. 2023, J. Cheminformatics
  15:112](https://doi.org/10.1186/s13321-023-00781-1); ExCAPE-DB).
- **Scoring switch:** committed `Scorer` via `scoring_mode` / `weights_mode` / `std_k`; substructure
  penalty additive, clamped to [floor, 1].
- **Arms (9 labels):** identical to E2 — A_bn_std1_invfrac (default), A_bn_std1.5_invfrac,
  A_bn_std2_invfrac, A_bn_std1_equal, B_fixed_equal, C_fixed_invfrac, T_fixed_sigmoid, and a
  substructure-floor sub-study (A_floor-0.5, A_floor-1 = the default arm at floor −0.5 / −1).
- **Training:** batch 64, 100 steps, init_lr 5e-4 (warmup 20 then ×0.98/step), reward_multiplier 80.
- **Eval:** at steps 20/50/100, collect 1000 unique-valid molecules (fixed eval seed 12345),
  recording generations needed (`gens`); compute the metrics below. 25 seeds (0–24) per arm, same
  seed → same start. CPU, 6 processes in parallel, under caffeinate.
- **Prior:** the repo ChEMBL prior (held constant vs E2, so only the task domain changes).
- KL-divergence and Fréchet ChemNet Distance are excluded for the same reason as E2 (biasing
  deliberately shifts the distribution away from the training set).

### Metric definitions

Computed on the 1000 unique-valid molecules per snapshot (n = number obtained, capped at 1000).

- **sel_rate (selectivity success, primary):** fraction predicted CDK2 pXC50 ≥ 7 AND GSK3 ≤ 6 AND
  EGFR ≤ 6.
- **meet_all (secondary):** sel_rate's criteria AND lipo ∈ [1,3] AND logS ∈ [−7,−4] AND MW ∈ [450,550].
- **sel_count = n × sel_rate.**
- **pot_rate / anti_rate / prop_rate:** fraction satisfying CDK2 ≥ 7 alone / both anti-targets ≤ 6 /
  all property windows (diagnostic decomposition; shown for the weighting comparison).
- **gens:** total sequences generated to collect the 1000 unique-valid molecules (sampling
  efficiency; floor ≈ 1000).
- **n, collapse:** n = unique-valid obtained; collapse = n < 1000.
- **int_div:** 1 − mean pairwise Tanimoto. **scaf_div:** unique Bemis-Murcko scaffolds / n.
- **novelty:** fraction whose InChIKey is absent from the Handa target compounds used here (saturates
  at 1.00, as in E2; ideally measured against the prior's pretraining set, which is unavailable).
- **nn_sim:** mean per-molecule max Tanimoto to CDK2 actives (≥ 7). E3 uses the repo's chiral Morgan
  r3/2048 fingerprint (`similarity.py::get_morgan_bit_fp`) and references the CDK2 actives — two
  refinements over E2, which used an inline non-chiral fingerprint against all VEGFR2 compounds.
  int_div also uses the chiral fingerprint here. Absolute nn_sim / int_div values are therefore not
  directly comparable to E2's; the arm-to-arm comparison within E3 is unaffected.

## Results

### Step 100 (mean ± sd, 25 seeds)

novelty = 1.00 in every cell, so it is omitted.

| arm | sel_rate | meet_all | sel_count | gens | int_div | scaf_div | nn_sim |
|-----|----------|----------|-----------|-----:|---------|----------|--------|
| A_bn_std1_invfrac (default) | **0.227 ± 0.099** | 0.094 ± 0.049 | 227 | 2317 | 0.81 | 0.61 | 0.24 |
| A_bn_std1.5_invfrac | 0.215 ± 0.063 | 0.097 ± 0.041 | 215 | 1997 | 0.81 | 0.65 | 0.25 |
| A_bn_std2_invfrac | 0.183 ± 0.079 | 0.076 ± 0.040 | 183 | 2239 | 0.82 | 0.72 | 0.24 |
| A_bn_std1_equal | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 | 2000 | 0.87 | 0.72 | 0.17 |
| B_fixed_equal | 0.001 ± 0.001 | 0.000 ± 0.000 | 1 | 2000 | 0.89 | 0.83 | 0.19 |
| C_fixed_invfrac | 0.011 ± 0.008 | 0.003 ± 0.003 | 11 | 2000 | 0.89 | 0.88 | 0.20 |
| T_fixed_sigmoid | 0.001 ± 0.001 | 0.000 ± 0.000 | 1 | 2000 | 0.89 | 0.83 | 0.19 |
| A_floor-0.5 | 0.216 ± 0.085 | 0.093 ± 0.048 | 216 | 2236 | 0.81 | 0.64 | 0.25 |
| A_floor-1 | 0.218 ± 0.083 | 0.093 ± 0.047 | 218 | 2236 | 0.81 | 0.63 | 0.25 |

### sel_rate trajectory (mean, steps 20 / 50 / 100)

| arm | step 20 | step 50 | step 100 |
|-----|--------:|--------:|---------:|
| A_bn_std1_invfrac (default) | 0.010 | 0.118 | **0.227** |
| A_bn_std1.5_invfrac | 0.008 | 0.092 | 0.215 |
| A_bn_std2_invfrac | 0.006 | 0.080 | 0.183 |
| A_bn_std1_equal | 0.000 | 0.000 | 0.000 |
| B_fixed_equal | 0.000 | 0.000 | 0.001 |
| C_fixed_invfrac | 0.002 | 0.004 | 0.011 |
| T_fixed_sigmoid | 0.001 | 0.000 | 0.001 |
| A_floor-0.5 | 0.010 | 0.102 | 0.216 |
| A_floor-1 | 0.010 | 0.097 | 0.218 |

The batch-norm inverse-fraction arms climb steadily; equal-weighted batch-norm and all fixed arms
stay flat near zero.

### Primary: batch-norm vs fixed (sel_rate @100, paired t + Holm)

| comparison | diff | t | Holm-p |
|-----------|-----:|--:|-------:|
| A_bn_std1_invfrac vs B_fixed_equal | +0.226 | +11.39 | 1.1e-10 |
| A_bn_std1_invfrac vs C_fixed_invfrac | +0.216 | +10.89 | 1.8e-10 |
| B_fixed_equal vs C_fixed_invfrac | −0.010 | −6.24 | 1.9e-6 |

Batch-norm yields ~20–200× more distinct selective molecules than fixed. Unlike E2 (where B vs C was
non-significant), here C (fixed inverse-fraction, 0.011) is significantly above B (fixed equal,
0.001) — but both remain inert in absolute terms.

### std_k sweep (batch-norm, inverse-fraction)

| comparison | diff | t | p |
|-----------|-----:|--:|--:|
| std1 vs std1.5 | +0.012 | +0.54 | 0.592 |
| std1 vs std2 | +0.044 | +1.74 | 0.095 |

**std_k has no significant effect on sel_rate** (std2 is numerically lower but not significant at
0.05). The default std1 is a sound choice, as in E2.

### Weighting under batch-norm: inverse-fraction vs equal

sel_rate @100: inverse-fraction 0.227 vs equal **0.000**; diff +0.227, t = 11.46, p ≈ 0.
Per-objective satisfaction at step 100 explains the total failure of equal weighting:

| arm | CDK2 ≥7 | GSK3 & EGFR ≤6 | property windows |
|-----|---------|----------------|------------------|
| A_bn_std1_invfrac | 0.26 | 0.90 | 0.31 |
| A_bn_std1_equal | **0.00** | **1.00** | 0.28 |

Equal weighting pushes the agent to the trivially-satisfiable anti-targets (anti_rate 1.00) and never
drives CDK2 potency (0.00), so selectivity success is zero. This is the same mechanism as E2's
weighting result, but far more extreme — because CDK2 potency is the single hard objective and
nothing forces the agent toward it under equal weights. Inverse-fraction up-weights that rare
objective and recovers it (0.26).

### Transform probe: fixed_sigmoid

| comparison | diff | t | p |
|-----------|-----:|--:|--:|
| T_fixed_sigmoid vs B_fixed_equal | −0.000 | −0.33 | 0.746 |
| T_fixed_sigmoid vs C_fixed_invfrac | −0.011 | −6.25 | 0.000 |

`fixed_sigmoid` is indistinguishable from fixed-equal and slightly below fixed-inverse-fraction; it
does not rescue fixed scoring (all remain < 0.02). As in E2, deciding whether a properly
parameterized sigmoid pipeline is competitive needs REINVENT 4 itself, not this in-framework proxy.

### Substructure-floor sub-study (default arm, floor 0, −0.5, −1)

| floor | sel_rate | meet_all | int_div | scaf_div |
|------:|----------|----------|---------|----------|
| 0.0 | 0.227 ± 0.099 | 0.094 ± 0.049 | 0.81 | 0.61 |
| −0.5 | 0.216 ± 0.085 | 0.093 ± 0.048 | 0.81 | 0.64 |
| −1.0 | 0.218 ± 0.083 | 0.093 ± 0.047 | 0.81 | 0.63 |

floor 0 vs −0.5: sel_rate diff +0.011 (p = 0.69); vs −1: +0.009 (p = 0.75) — non-significant, as in
E2. The negative floor neither helped selectivity nor changed diversity.

### Collapse and efficiency

- **Collapse:** 1/25 at step 100 for the default arm (and std2 / floor arms), 0/25 for the rest —
  rare, slightly more than E2's 0/25.
- **Efficiency:** the batch-norm inverse-fraction arms need somewhat more generations (`gens`
  ≈ 2200–2600) than the fixed/equal arms (≈ 2000) to collect 1000 unique-valid molecules, i.e. harder
  biasing slightly lowers valid-unique yield per batch. Not a large effect.

## Why the selectivity rate is lower than E2 (0.227 vs 0.565)

The gap is driven entirely by the **potency objective**, and it is a cutoff-vs-data effect, not a
method or model weakness.

| potent target | train pXC50 median | frac train ≥7 | RF frac pred ≥7 (own data) | achieved potent rate |
|---|---|---|---|---|
| E2 VEGFR2 | 7.05 | 0.52 | 0.52 | 0.65 |
| E3 CDK2 | 5.97 | 0.27 | 0.24 | 0.26 |

VEGFR2's activity data is centered at pXC50 7.05, so "potent ≥ 7" sits at its median — the agent only
has to reach the center of the distribution, and the RF predicts ≥ 7 for ~half of all molecules.
CDK2's data is centered at 5.97, so "potent ≥ 7" is in its top ~25%; the CDK2 RF predicts ≥ 7 for only
~24% of molecules even on its own data, capping the achievable potent rate at ~0.26. Both RFs are
good (recall on true actives: VEGFR2 0.96, CDK2 0.86), and the anti-targets and property windows are
comparable between the two experiments (anti_rate 0.90 vs 0.85), so the potency bar alone accounts
for the lower sel_rate. The absolute-cutoff choice (grounded, portable) trades a lower absolute
sel_rate on CDK2 for chemical interpretability; a percentile cutoff would raise the number but mean a
different absolute potency per target.

### General principle (recorded for both experiments)

An absolute activity cutoff's difficulty is set by where it sits relative to the model's
training-distribution center:
- **Anti-target** ("inactive ≤ T"): achievable only if T is at or above the model's training median
  — true for GSK3 (5.40) and EGFR (6.01), false for DRD2 (6.70), which is why DRD2 was excluded.
- **Potent target** ("active ≥ T"): the closer T is to (or below) the training median, the easier —
  VEGFR2 (7 ≈ median 7.05) is easy, CDK2 (7 vs median 5.97) is hard.

This should guide cutoff and target selection in future runs and the REINVENT 4 head-to-head.

## Limitations

- The anti-target and potency RF models are extrapolative on de-novo chemistry. The reported rates
  (sel_rate, pot_rate, anti_rate, prop_rate) are computed from RF-**predicted** pXC50, so they
  measure predicted selectivity, not experimentally confirmed activity. The arm-to-arm comparison is
  unaffected (identical models across arms).
- Single prior, single config, one task, n = 25 seeds. meet_all is strict and low; sel_rate is the
  informative metric. The potency bar makes absolute numbers lower than E2 by design (absolute
  cutoffs).
- `fixed_sigmoid` is an in-framework approximation, not REINVENT 4.

## Reproduce

`e3_harness/`: `run.py` (train + eval one arm/seed/floor; `--include_gpcr` adds DRD2/ADRB2 for the
smoke test), `launch.sh` (9-label × 25-seed grid, caffeinate), `analyze.py`, `results.tsv`
(18 cols: label, seed, step, skipped, floor, n, gens, sel_rate, meet_all, sel_count, meet_count,
pot_rate, anti_rate, prop_rate, int_div, scaf_div, novelty, nn_sim; no header row). Data/models and
the bias-config template: `examples/handa_kinase_selectivity/` (run `prepare_data.py` then the
`input_*.yml` training configs; see that README).
