# E2 — ChEMBL kinase selectivity: scoring-aggregation comparison

Numbers recomputed from `e2_harness/results.tsv` (9 arms × 25 seeds × snapshots 20/50/100 =
675 rows) by `e2_harness/analyze.py`, on a realistic 7-objective task.

## Executive summary

- On the 7-objective kinase-selectivity task, **batch-norm scoring (A) learns the joint objective;
  fixed scoring (B equal, C inverse-fraction) essentially does not.** Selectivity success at
  step 100: **A 0.565 ± 0.099 vs B 0.063 ± 0.029, C 0.068 ± 0.025** (paired t, Holm: A beats both
  at Holm-p < 1e-17; B vs C not significant, p = 0.41). Batch-norm re-centers each objective on the
  batch mean and amplifies within-batch contrast into a usable gradient; fixed aggregation leaves a
  weak, diffuse signal the agent barely acts on.
- **Batch-norm std_k does not matter here.** std1 vs std1.5 vs std2 (inverse-fraction weights) are
  statistically indistinguishable on sel_rate @100 (std1 0.565, std1.5 0.588, std2 0.532; std1 vs
  std1.5 p = 0.445, std1 vs std2 p = 0.446).
- **Under batch-norm, inverse-fraction weighting beats equal weighting** (0.565 vs 0.458, diff
  +0.107, t = 4.03, p = 0.0005). Mechanism: equal weighting over-optimizes the three easy
  anti-targets (anti_rate 0.95) at the cost of VEGFR2 potency (veg_rate 0.49) and the property
  windows (prop_rate 0.07), so its meet_all collapses to 0.042. Inverse-fraction balances the
  objectives (veg 0.65, anti 0.85, prop 0.28).
- **`fixed_sigmoid` does not rescue fixed scoring.** T vs B +0.019 (p = 0.017), T vs C +0.015
  (p = 0.030): statistically detectable but tiny — T sits at 0.083, still ~7× below batch-norm.
- **The negative substructure floor had no effect on this task.** floor 0, −0.5, and −1 give the
  same sel_rate (0.565 vs 0.572 vs 0.572; 0 vs −0.5 p = 0.79), and the −0.5 and −1 rows are
  byte-identical across all 25 seeds, i.e. `score + penalty` never dropped below −0.5 during
  training, so the lower clamp never bound differently.
- **No collapse anywhere (0/25 in every arm)** and **no sampling-efficiency difference** (≈1975–2040
  generations to collect 1000 unique-valid molecules in all arms).

### Recommendation

- **Keep batch-norm (std_k 1, inverse-fraction) as the default scoring.** It is the only method that
  optimizes this multi-objective task, it does not collapse here, and within batch-norm it is the
  best weighting choice while std_k is a non-factor.
- **Do not make fixed scoring (or fixed_sigmoid) the default.** On this task both fixed weightings
  and fixed_sigmoid are inert (sel_rate ~0.06–0.08 vs batch-norm's 0.565). Keep them selectable for
  cases where a stationary reward is wanted, but not as the default.
- **Leave the default substructure floor at 0.** The negative floor was inert on this task; keep it
  configurable for tasks where alert hits are frequent, but it buys nothing here.

## Methods

- **Task:** bias the ChEMBL prior (`pretrained_models/reinvent/chembl`,
  `Prior_ChEMBL_randomized.ckpt`, `vocab_Br_Cl.txt`, embedding 128 / hidden 512) toward molecules
  predicted **potent on VEGFR2 (pIC50 ≥ 7.0)** and **inactive on FLT3, FGFR1, CSF1R (pIC50 ≤ 6.5)**,
  within lipophilicity [1,3], logS [−7,−4], and MW [450,550] windows, with **8** substructure-alert
  penalties (−0.2 each: hydrazine, nitro, Michael acceptor, pyrrole PAINS, rhodanine PAINS,
  epoxide/aziridine, isocyanate/isothiocyanate, quinone). Data/models: see
  `examples/chembl_kinase_selectivity/README.md` (6 RF regressors).
- **Scoring switch:** this run drives the committed `Scorer` directly via its
  `scoring_mode` / `weights_mode` / `std_k` arguments. The substructure penalty is
  **additive, clamped to [floor, 1]** — the committed `train_agent` fix:
  `score = clip(score + Σ(frac·ss), floor, 1)`.
- **Arms (9 labels):**
  - **Primary** scoring comparison — **A_bn_std1_invfrac** (batch-norm, std_k 1, inverse-fraction;
    the repo default), **B_fixed_equal** (fixed, equal), **C_fixed_invfrac** (fixed, inverse-fraction).
  - **std_k sweep** (batch-norm, inverse-fraction) — **A_bn_std1.5_invfrac**, **A_bn_std2_invfrac**.
  - **Weighting under batch-norm** — **A_bn_std1_equal** (batch-norm, equal) vs the default
    (batch-norm, inverse-fraction).
  - **Transform probe** — **T_fixed_sigmoid** (fixed_sigmoid, equal), an in-repo approximation of
    REINVENT's per-component sigmoid transform.
  - **Substructure-floor sub-study** — the default arm re-run with floor **−0.5** (`A_floor-0.5`)
    and **−1** (`A_floor-1`); the floor-0 case is the default arm itself.
- **Training:** batch size 64, 100 steps, init_lr 5e-4 (warmup 20 then ×0.98/step), reward_multiplier 80.
- **Eval:** at steps 20/50/100, sample up to 8×1000 molecules (fixed eval seed 12345) to collect
  1000 unique-valid, recording the number of generations needed (`gens`). From raw RF/MW predictions,
  compute these metrics: selectivity success (primary), meet_all_7 (secondary), counts, per-objective
  satisfaction, internal diversity (1 − mean pairwise Tanimoto, Morgan r3/2048), scaffold diversity,
  novelty vs training actives, nearest-neighbour Tanimoto to VEGFR2 actives. Collapse = n < 1000.
- 25 seeds (0–24) per arm, same seed → same start. CPU, 6 processes in parallel, under caffeinate.
- KL-divergence and Fréchet ChemNet Distance (FCD) were considered — they are the standard
  distribution-learning metrics in de-novo generation benchmarks such as GuacaMol (Brown et al.,
  2019), which is why they were on the table — but deliberately excluded here. Both score how
  closely the generated set matches the training distribution, and REINVENT biasing intentionally
  pushes the distribution away from the training set toward the objective. A well-biased agent is
  therefore expected to score poorly on them, so they would penalize exactly the behavior the task
  wants rather than measure it.

### Metric definitions

Computed on the 1000 unique-valid molecules sampled from the agent snapshot (n = number obtained,
capped at 1000).

- **sel_rate (selectivity success, primary):** fraction predicted VEGFR2 pIC50 ≥ 7.0 AND FLT3,
  FGFR1, CSF1R all ≤ 6.5.
- **meet_all_7 (secondary):** fraction meeting sel_rate's criteria AND lipo ∈ [1,3] AND
  logS ∈ [−7,−4] AND MW ∈ [450,550].
- **sel_count = n × sel_rate; meet_count = n × meet_all_7.**
- **veg_rate / anti_rate / prop_rate:** fraction satisfying VEGFR2 alone / all 3 anti-targets alone
  / all 3 property windows alone. This is a diagnostic decomposition of sel_rate; it is shown for the
  weighting comparison below rather than in the main results table (which would otherwise be 10
  columns wide), and the full per-arm values are in `results.tsv`.
- **gens:** total sequences generated to collect the 1000 unique-valid molecules (sampling
  efficiency; lower is better; floor ≈ 1000).
- **n, collapse:** n = unique-valid molecules obtained; collapse = n < 1000.
- **int_div:** 1 − mean pairwise Tanimoto (Morgan r3/2048).
- **scaf_div:** unique Bemis-Murcko scaffolds / n.
- **novelty:** fraction of generated molecules whose InChIKey is absent from the reference set.
  Ideally the reference set is the set of SMILES the prior was trained on, so novelty measures "not already
  in the pretraining data." That corpus is not available for the committed ChEMBL prior, so here the
  reference set is instead the four target-activity datasets (the RF-training actives for
  VEGFR2/FLT3/FGFR1/CSF1R). Exact-InChIKey overlap with that relatively small actives set is
  near-zero for de novo molecules, so novelty saturates at 1.00 here and carries no signal on this
  task (nn_sim is the informative structural-closeness metric). It is kept because against a larger
  or overlapping reference set, it would discriminate.
- **nn_sim (nearest-neighbour similarity):** for each generated molecule, its maximum Tanimoto
  similarity (Morgan r3/2048) to any known VEGFR2 active, averaged over the sample. It measures how
  structurally close the generated set sits to the known actives — high values mean the agent is
  reproducing known chemotypes, low values mean it is exploring novel chemical space. Because
  InChIKey novelty saturates at 1.00 here, nn_sim is the metric that actually captures
  closeness-to-actives; the observed ≈0.17 indicates the generated molecules are structurally
  distinct from the training actives rather than near-duplicates. The harness computes this inline;
  it is the batch mean of the per-molecule nearest-neighbour similarity that the repo's
  `gen_chem_1D/data/postprocess/similarity.py::get_top_N_most_similar` reports as `match1_sim`. One
  difference: the harness uses a non-chiral Morgan r3/2048 fingerprint, whereas
  `get_top_N_most_similar` includes chirality, so absolute nn_sim values are not directly comparable
  between the two (the arm-to-arm comparison is unaffected, since every arm uses the same fingerprint).

## Results

### Step 100 (mean ± sd, 25 seeds)

novelty = 1.00 in every cell (see the metric definition), so it is omitted.

| arm | sel_rate | meet_all_7 | sel_count | gens | int_div | scaf_div | nn_sim |
|-----|----------|-----------|-----------|-----:|---------|----------|--------|
| A_bn_std1_invfrac (default) | **0.565 ± 0.099** | 0.182 ± 0.061 | 565 | 1996 | 0.84 | 0.78 | 0.17 |
| A_bn_std1.5_invfrac | 0.588 ± 0.108 | 0.201 ± 0.094 | 588 | 1995 | 0.84 | 0.67 | 0.18 |
| A_bn_std2_invfrac | 0.532 ± 0.135 | 0.184 ± 0.095 | 532 | 1994 | 0.85 | 0.69 | 0.18 |
| A_bn_std1_equal | 0.458 ± 0.107 | 0.042 ± 0.032 | 458 | 1975 | 0.83 | 0.59 | 0.17 |
| B_fixed_equal | 0.063 ± 0.029 | 0.005 ± 0.006 | 63 | 2000 | 0.89 | 0.81 | 0.20 |
| C_fixed_invfrac | 0.068 ± 0.025 | 0.011 ± 0.007 | 68 | 2000 | 0.89 | 0.87 | 0.20 |
| T_fixed_sigmoid | 0.083 ± 0.024 | 0.006 ± 0.005 | 83 | 1999 | 0.89 | 0.79 | 0.19 |
| A_floor-0.5 | 0.572 ± 0.096 | 0.199 ± 0.082 | 572 | 1993 | 0.85 | 0.72 | 0.17 |
| A_floor-1 | 0.572 ± 0.096 | 0.199 ± 0.082 | 572 | 1993 | 0.85 | 0.72 | 0.17 |

### sel_rate trajectory (mean, steps 20 / 50 / 100)

| arm | step 20 | step 50 | step 100 |
|-----|--------:|--------:|---------:|
| A_bn_std1_invfrac (default) | 0.136 | 0.362 | **0.565** |
| A_bn_std1.5_invfrac | 0.147 | 0.370 | 0.588 |
| A_bn_std2_invfrac | 0.140 | 0.337 | 0.532 |
| A_bn_std1_equal | 0.096 | 0.301 | 0.458 |
| B_fixed_equal | 0.057 | 0.069 | 0.063 |
| C_fixed_invfrac | 0.063 | 0.078 | 0.068 |
| T_fixed_sigmoid | 0.057 | 0.075 | 0.083 |
| A_floor-0.5 | 0.139 | 0.350 | 0.572 |
| A_floor-1 | 0.139 | 0.350 | 0.572 |

All batch-norm arms climb steadily across the 100 steps; the three fixed arms (B, C, T) stay flat
near their starting rate.

### Primary: batch-norm vs fixed (sel_rate @100, paired t + Holm)

| comparison | diff | t | Holm-p |
|-----------|-----:|--:|-------:|
| A_bn_std1_invfrac vs C_fixed_invfrac | +0.497 | +25.13 | 2.9e-18 |
| A_bn_std1_invfrac vs B_fixed_equal | +0.502 | +23.48 | 9.2e-18 |
| B_fixed_equal vs C_fixed_invfrac | −0.005 | −0.85 | 0.41 (ns) |

Batch-norm yields ~8–9× more distinct selective molecules than fixed (565 vs 63/68). The two fixed
arms are indistinguishable from each other; both sit near zero regardless of weighting.

### std_k sweep (batch-norm, inverse-fraction)

| comparison | diff | t | p |
|-----------|-----:|--:|--:|
| std1 vs std1.5 | −0.023 | −0.78 | 0.445 |
| std1 vs std2 | +0.033 | +0.77 | 0.446 |

**std_k has no detectable effect on sel_rate.** std1.5 has the numerically highest mean (0.588) but
the difference is within noise. The default std1 is as good as any.

### Weighting under batch-norm: inverse-fraction vs equal

sel_rate @100: inverse-fraction 0.565 vs equal 0.458, diff +0.107, t = 4.03, p = 0.0005. The gap is
larger on meet_all_7 (0.182 vs 0.042). Per-objective satisfaction at step 100 explains it:

| arm | VEGFR2 ≥7 | all 3 anti ≤6.5 | property windows |
|-----|-----------|-----------------|------------------|
| A_bn_std1_invfrac | 0.65 | 0.85 | 0.28 |
| A_bn_std1_equal | 0.49 | **0.95** | **0.07** |

Equal weighting pushes hardest on the three easy anti-targets (highest anti_rate of any arm, 0.95)
but under-drives VEGFR2 potency and the property windows, so even though its raw sel_rate is high,
its fully-compliant yield collapses. Inverse-fraction up-weights the rarely-satisfied objectives and
balances all seven.

### Transform probe: does fixed_sigmoid rescue fixed scoring?

| comparison | diff | t | p |
|-----------|-----:|--:|--:|
| T_fixed_sigmoid vs B_fixed_equal | +0.019 | +2.56 | 0.017 |
| T_fixed_sigmoid vs C_fixed_invfrac | +0.015 | +2.31 | 0.030 |

`fixed_sigmoid` is statistically a hair above the other fixed arms but remains inert in absolute
terms (0.083 vs batch-norm's 0.565): the logistic transform does not close the gap to batch-norm.

**Why it underperforms is not settled by this experiment.** The repo's `fixed_sigmoid` is only an
approximation of REINVENT 4's per-component transforms and differs from it in at least two ways:
(1) it applies a single fixed logistic centered at 0.5 (`sigmoid_k` 10) uniformly to every
objective's already-[0,1]-mapped score, whereas REINVENT 4 fits per-component sigmoid parameters
(low/high/steepness) to each objective's meaningful range; and (2) REINVENT 4 wraps scoring in a
different RL pipeline (loss, learning-rate schedule, diversity filter, experience replay). A
plausible but unverified mechanism for the poor showing here: if the prior rarely satisfies the hard
objectives, those raw scores sit well below 0.5, and a steep logistic centered at 0.5 saturates them
all toward 0, flattening the batch gradient — the contrast batch-norm restores by re-centering each
objective on the batch mean. This run did not log the per-objective raw-score distributions, so that
mechanism is a hypothesis, not a measured result. Deciding whether a sigmoid-transform approach is
competitive requires running REINVENT 4 itself on this task, not this in-framework approximation.

### Substructure-floor sub-study (default arm, floor 0, −0.5, −1)

| floor | sel_rate | meet_all_7 | int_div | scaf_div |
|------:|----------|-----------|---------|----------|
| 0.0 | 0.565 ± 0.099 | 0.182 ± 0.061 | 0.84 | 0.78 |
| −0.5 | 0.572 ± 0.096 | 0.199 ± 0.082 | 0.85 | 0.72 |
| −1.0 | 0.572 ± 0.096 | 0.199 ± 0.082 | 0.85 | 0.72 |

floor 0 vs −0.5: sel_rate diff −0.007 (p = 0.79), int_div diff −0.004 (p = 0.41), scaf_div diff
+0.059 (p = 0.18) — all non-significant. The −0.5 and −1 rows are **byte-identical across all 25
seeds**: `score + penalty` never fell below −0.5 during training, so the lower clamp never bound
differently between the two. On this task the negative floor neither helped selectivity nor changed
diversity. (It may still matter on a task where generated molecules routinely trigger multiple
alerts and drive the penalized score deeply negative; that did not happen here.)

### Collapse and efficiency

- **Collapse:** 0/25 at step 100 in every arm. Batch-norm holds full diversity (int_div ≈ 0.84,
  novelty 1.0, no n < 1000).
- **Efficiency:** `gens` to collect 1000 unique-valid molecules is ≈1975–2040 everywhere (about two
  1000-sequence batches), with no meaningful difference across arms. Neither aggregation method nor
  floor changes sampling efficiency on this task.

## Limitations

- The anti-target RF models are trained mostly on potent compounds, so "inactive ≤6.5" predictions
  are extrapolative. Absolute sel_rate is **model-predicted** selectivity, not ground truth, and a
  strongly-biased agent may partly exploit anti-target model blind spots (generated molecules are
  novel, nn_sim ≈ 0.17). The A/B/C comparison is unaffected (identical models across arms).
- Single prior, single config (reward_multiplier 80, init_lr 5e-4, 100 steps), one chemical task,
  n = 25 seeds. meet_all_7 is strict and low everywhere; selectivity success is the informative
  metric. The negative-floor null is specific to this task's alert-hit rate.
- The `fixed_sigmoid` arm is an in-framework approximation, not REINVENT 4; it cannot settle whether
  a properly-parameterized sigmoid-transform pipeline is competitive on this task (see the Transform
  probe section).

## Reproduce

`e2_harness/`: `run.py` (train + eval one arm/seed/floor, committed scoring switch),
`launch.sh` (9-label × 25-seed grid, caffeinate, 6 parallel processes), `analyze.py`, `results.tsv`
(18 cols: label, seed, step, skipped, floor, n, gens, sel_rate, meet_all, sel_count, meet_count,
veg_rate, anti_rate, prop_rate, int_div, scaf_div, novelty, nn_sim; no header row). Data/models:
`examples/chembl_kinase_selectivity/`.
