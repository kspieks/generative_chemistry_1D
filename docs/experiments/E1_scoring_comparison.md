# E1 — Batch-norm vs fixed scoring in the REINVENT bias loop

> **E1 is Superseded by E2 (`E2_chembl_kinase_scoring.md`).** E1 is a simple 2-objective test that is
> effectively single-hard-objective (the lipophilicity window is satisfied by ~90–97% of molecules
> everywhere, so the metric is MW-dominated). Its headline recommendation — add fixed scoring and
> default to it — is contradicted by E2, a realistic 7-objective kinase-selectivity task
> where batch-norm is the only method that learns the objective and does not collapse (0/25),
> while fixed scoring is inert. For the default scoring choice, follow E2. The only conclusion E1
> supports is **batch-norm can over-amplify and collapse diversity on easy or
> few-objective tasks**, where per-batch normalization sharpens noise rather than real signal.

All numbers recomputed from `e1_harness/results.tsv` (20 seeds, snapshots at steps 20/50/100) by the
`e1_harness/` analysis scripts.

## Executive summary

- On an easy 2-objective (MW-dominated) de-novo generation task, the repo's batch-norm scoring (per-batch
  normalization + inverse-fraction weights) gives **no significant change in the fraction of generated 
  molecules that satisfy the objectives** (meet_all) vs fixed scoring, but it **collapses diversity 
  in 15/20 runs** and **~doubles the variance**.
- For this simplistic example, **batch-norm has a genuine short-horizon advantage and a long-horizon instability problem.** 
  At step 20, batch-norm is significantly ahead of fixed-equal (B) on meet_all (Holm p = 0.039); 
  however, by step 100 batch-norm is the worst option on every axis.
- On the decision metric — **distinct molecules meeting all objectives** (n × meet_all) at step 100
  — **B fixed-equal is best: 251.7 ± 47.7 (floor 152)**; batch-norm is worst at 111.0 ± 135.0
  (floor 15), a >2× gap.
- Collapse is detectable in-training (the loop skipping steps = collapse, 20/20) and is not a fixed
  property of a seed (the same seed collapses under some std_k, not others).
- Widening the batch-norm std window (std1.5, std2) does not fix collapse or variance.

### Recommendation

- **Do not act on E1's original recommendation.** E1 originally recommended defaulting
  to fixed scoring. However, E2, on a realistic 7-objective task, shows the opposite: batch-norm is the
  only method that optimizes the objective, fixed scoring is inert, and batch-norm does not collapse
  there. **The default remains batch-norm (inverse-fraction, std_k 1) — see E2.**
- **What is still valid from E1:** batch-norm can collapse diversity and inflate variance on easy or
  few-objective tasks, where there is little real between-molecule signal and per-batch
  normalization amplifies noise instead. Treat heavy diversity collapse — the training loop skipping
  steps — as a warning sign, and consider fixed scoring only for such easy/few-objective cases, not
  as the general default.

## Methods

- **Task:** de-novo generation from the small tutorial prior in `examples/step_by_step/gen_model/Prior.ckpt`, trained on the lipophilicity dataset `lipo_cleaned.smi`, with the agent
  initialized from that same prior (no input SMILES, no scaffold enforced). This is **not** the
  ChEMBL prior used in E2. Two objectives in the weighted sum: `rf_lipo` (acceptable window [1,3])
  and `mw` (RDKit MolWt, [450,550]). Two substructure penalties (hydrazothiourea, benzene; −0.2 each)
  applied identically in all conditions, so they do not affect the comparison.
- **Conditions (5):** all share clip-to-[0,1] per-objective scores and the fraction computation;
  they differ only in `MultiScore.__call__`:
  - **A = batch-norm** (center each objective on the batch mean ± std_k·std, then min-max rescale
    the summed scalar) with inverse-fraction weights, at std_k = **1.0** (the repo default), **1.5**,
    **2.0**.
  - **B = fixed** (no batch-norm) with equal weights.
  - **C = fixed** with inverse-fraction weights.
- **Training:** policy-gradient bias loop faithful to `train_agent` (same sampling / likelihood /
  loss, reusing the repo helpers); the batch-norm condition reproduces the committed batch-norm
  aggregation. Batch size 64, 100 steps, init_lr 6e-4 (linear warmup over the first 20 steps, then
  ×0.98/step), reward_multiplier 80. Steps with < 5 valid-unique molecules are skipped. (The
  substructure penalty here uses the older multiplicative form `score × (1 + Σδ)` that `train_agent`
  used when E1 was run; the committed code has since moved to an additive clamp. The penalty is
  identical across conditions, so it does not affect the A/B/C comparison.)
- **Design:** 20 seeds (0–19) × 5 conditions; same seed → same starting state.

### Metric definitions

Computed at each snapshot on up to 500 unique-valid molecules sampled from the agent (fixed eval
seed 12345).

- **meet_all:** share of the sample with RF-lipo ∈ [1,3] AND MW ∈ [450,550] (both objective
  windows). Because lipo is satisfied almost everywhere, this effectively tracks MW — effectively a
  single-hard-objective metric.
- **n, collapse:** n = unique-valid molecules obtained (diversity proxy, capped at 500); collapse =
  n < 500 at that step (the agent could not produce 500 distinct valid molecules).
- **count = n × meet_all:** distinct in-window molecules from the sample. This is the decision
  metric — it rewards both quality and diversity, and penalizes a collapsed run.

## Results

### Full metrics, all conditions × steps (mean ± sd, 20 seeds)

| condition | step | meet_all | count = n×meet_all | collapse | mean n |
|-----------|-----:|----------|--------------------|---------:|-------:|
| A std1 (batch-norm, default) | 20 | 0.257 ± 0.045 | 128.6 ± 22.3 | 0/20 | 500 |
| A std1 (batch-norm, default) | 50 | 0.353 ± 0.139 | 100.3 ± 81.3 | 15/20 | 269 |
| A std1 (batch-norm, default) | 100 | 0.396 ± 0.217 | 111.0 ± 135.0 | 15/20 | 215 |
| A std1.5 | 20 | 0.227 ± 0.049 | 113.5 ± 24.3 | 0/20 | 500 |
| A std1.5 | 50 | 0.344 ± 0.125 | 141.6 ± 91.0 | 8/20 | 369 |
| A std1.5 | 100 | 0.475 ± 0.233 | 195.7 ± 159.5 | 9/20 | 330 |
| A std2 | 20 | 0.248 ± 0.038 | 124.0 ± 19.2 | 0/20 | 500 |
| A std2 | 50 | 0.332 ± 0.159 | 133.6 ± 110.5 | 9/20 | 328 |
| A std2 | 100 | 0.457 ± 0.260 | 192.6 ± 166.8 | 9/20 | 319 |
| B fixed-equal | 20 | 0.211 ± 0.045 | 105.5 ± 22.6 | 0/20 | 500 |
| B fixed-equal | 50 | 0.352 ± 0.071 | 176.2 ± 35.5 | 0/20 | 500 |
| B fixed-equal | 100 | **0.503 ± 0.095** | **251.7 ± 47.7** | **0/20** | 500 |
| C fixed-invfrac | 20 | 0.226 ± 0.045 | 113.2 ± 22.3 | 0/20 | 500 |
| C fixed-invfrac | 50 | 0.392 ± 0.101 | 193.1 ± 58.2 | 2/20 | 476 |
| C fixed-invfrac | 100 | 0.483 ± 0.101 | 240.1 ± 56.5 | 1/20 | 488 |

### Significance: meet_all vs batch-norm (paired t, Holm-corrected within each step)

| step | option | mean diff | raw p | Holm p |
|-----:|--------|-----------|-------|--------|
| 20 | B fixed-equal | −0.046 | 0.010 | **0.039** |
| 20 | A std1.5 | −0.030 | 0.026 | 0.077 |
| 20 | C fixed-invfrac | −0.031 | 0.061 | 0.123 |
| 20 | A std2 | −0.009 | 0.453 | 0.453 |
| 50 | all options | ≤ \|0.04\| | ≥ 0.38 | ≥ 0.987 |
| 100 | B fixed-equal | +0.107 | 0.062 | 0.248 |
| 100 | C fixed-invfrac | +0.087 | 0.155 | 0.464 |
| 100 | A std1.5 | +0.079 | 0.305 | 0.611 |
| 100 | A std2 | +0.061 | 0.461 | 0.461 |

The only Holm-significant meet_all difference is at step 20, where **batch-norm beats B**. No
meet_all comparison is significant at step 100 — on quality alone the methods tie, so the robust
findings are collapse, variance, and yield, not meet_all.

### Distinct in-window molecules (count) at step 100, ranked

| option | count mean ± sd | min | max |
|--------|-----------------|----:|----:|
| B fixed-equal | **251.7 ± 47.7** | 152 | 329 |
| C fixed-invfrac | 240.1 ± 56.5 | 34 | 291 |
| A std1.5 | 195.7 ± 159.5 | 4 | 453 |
| A std2 | 192.6 ± 166.8 | 5 | 432 |
| A std1 (batch-norm, default) | 111.0 ± 135.0 | 15 | 396 |

On this easy task, fixed scoring yields ~2.2–2.3× more distinct in-window molecules than batch-norm,
at ~half the variance and with no collapse. B edges C on both mean and floor.

### Collapse and variance

- **Collapse (McNemar vs batch-norm, n < 500 at step 100):** B p = 0.0001, C p = 0.0001 (significant,
  all discordant pairs one way); std1.5 p = 0.11, std2 p = 0.15 (ns).
- **Variance (Levene on meet_all vs batch-norm):** B p = 0.0013, C p = 0.0011 (sd ratios 0.44, 0.47);
  std1.5 / std2 ns.
- **Mechanism:** all seeds start at n = 500 (step 20); 15/20 batch-norm seeds collapse by step 50 and
  stay collapsed; "loop skipped ≥ 1 step" and "collapsed at step 100" agree on 20/20. Onset
  coincides with the end of LR warmup (step 20). Under batch-norm the 20 seeds are bimodal: 5/20 stay
  healthy (meet_all mean 0.669) and 15/20 collapse (mean 0.306); which seeds stay healthy is not
  predictable in advance.

### std_k sweep: widening the window does not fix collapse

Widening the batch-norm std window (std1.5, std2) leaves collapse (9/20) and variance statistically
unchanged vs std1. The instability is not a tuning artifact of the window width on this task.

## Limitations

- **This is an easy, MW-dominated task.** lipo_ok ≈ 0.90–0.97 everywhere, so meet_all ≈ mw_ok —
  effectively a single-hard-objective test. This is exactly the regime E2 shows is *not*
  representative: batch-norm's collapse here does not generalize to the realistic 7-objective task,
  where batch-norm is stable and wins. **E1's "default to fixed" recommendation does not carry over.**
- n = 20 seeds; underpowered for the ~0.1 meet_all gap (quality is statistically unchanged — the
  robust findings are collapse, variance, and yield, not meet_all).
- Single config, single prior — and that prior is the small step_by_step tutorial prior trained on
  the lipophilicity dataset, so the lipo objective is largely pre-satisfied. E2 uses the repo ChEMBL
  prior on a different task; the differing prior and task are part of why the two experiments reach
  different conclusions. The LR-warmup timing of collapse onset is a hypothesis, not a proven cause.
- E1 measures diversity only via `n`/collapse (no internal-diversity, scaffold, or novelty metrics);
  E2 adds those.

## Reproduce

`e1_harness/`: `variants.py` (conditions), `run.py` (train + eval one cond/seed),
`launch.sh` (5×20 grid), `analyze.py` (all analysis; run in place, reads the sibling `results.tsv`),
`results.tsv` (columns: cond, seed, step, skipped, n, meet_all, lipo_ok, mw_ok).
Config: the bias stage of `examples/step_by_step/input_bias_sample_iter2.yml`, with `num_steps`
overridden to 100; the prior, vocab, and `rf_lipo.pkl` are the committed step_by_step artifacts.
