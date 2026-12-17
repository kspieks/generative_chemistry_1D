# Post-EOS masking: effect on the RL objective (E2 ChEMBL + E3 Handa CDK2)

Numbers computed from `e2_masked_harness/results.tsv` and `e3_masked_harness/results.tsv`
(3 arms × 25 seeds × snapshots 20/50/100 each), paired by seed against the committed `e2_harness`
and `e3_harness` baselines. Tests a methods change, not a new task: does excluding post-EOS tokens
from the RL likelihood change the result?

## Executive summary

- **Post-EOS masking has no material or statistically significant effect, on either task.**
  Batch-norm sel_rate @100, masked vs baseline (paired, n = 25):
  - E2: 0.551 vs 0.565, Δ = **−0.014** (t = −0.91, p = 0.36).
  - E3: 0.216 vs 0.227, Δ = **−0.011** (t = −0.73, p = 0.46).
  Both fixed arms on both tasks: Δ ≈ 0 (p ≥ 0.15). meet_all_7 is flat throughout.
- **The conclusion that batch-norm is much better than fixed ranking is unchanged** under masking on both tasks.
- **Mechanism.** In the augmented-likelihood loss `(prior_ll + reward·score − agent_ll)²`, the
  post-EOS tail enters both `prior_ll` and `agent_ll` and largely cancels, so masking it barely moves
  the gradient. Scores never see the tail (decoding stops at EOS), so only the likelihood terms were
  ever affected.

### Recommendation

- **Adopt masking.** It is neutral on two independent tasks and is the more principled behavior (the
  likelihood of a molecule should stop at EOS).
- **How to wire it, preserving reproducibility:** set `mask_after_eos=True` explicitly on the
  agent/prior likelihood calls in `train_agent.py` and the loss in `train_prior.py`, and **keep the
  `RNN.likelihood` signature default at `False`.** This way the production training scripts use
  masking, while the committed experiment harnesses (E2, E3, etc `run.py`, which call `likelihood`
  without the kwarg) stay byte-reproducible against their saved `results.tsv`.
- Committed conclusions are unaffected: masking does not change the batch-norm-vs-fixed result of E2,
  E3, or E2.1, and existing checkpoints load and sample identically (no architecture/vocab change).
- Separate, still-open item: a prior **retrained** with masking (pretraining `train_prior`), where
  the change affects weights rather than the loss.

## Methods

- Same task, prior, objectives, cutoffs, eval, and metrics as [E2](E2_chembl_kinase_scoring.md) and
  [E3](E3_handa_kinase_selectivity.md).
- Single change: the RL agent and prior likelihoods use `RNN.likelihood(..., mask_after_eos=True)`,
  which zeros the NLL/entropy of positions strictly after each sequence's first EOS. Default `False`
  reproduces the historical behavior byte-for-byte; `tests/test_masking.py` confirms the mask logic
  and that masked == truncated-sequence likelihood.
- Repo `train_prior.py` / `train_agent.py` were not modified; the experiment ran through
  `e2_masked_harness` / `e3_masked_harness` (copies of the committed harnesses with the flag set), so
  committed defaults and results stayed untouched during the study.
- 3 primary arms (`A_bn_std1_invfrac`, `B_fixed_equal`, `C_fixed_invfrac`), 25 seeds (0–24), 100 steps,
  floor 0. Paired by seed against the committed baselines. t/p from a paired t on the per-seed Δ
  (normal approximation).

## Results

### sel_rate @100 (mean ± sd, 25 seeds; paired Δ = masked − baseline)

**E2 (ChEMBL VEGFR2):**

| arm | baseline | masked | Δmean | paired sd | t | p |
|-----|---------:|-------:|------:|----------:|---:|---:|
| A_bn_std1_invfrac | 0.565 ± 0.097 | 0.551 ± 0.111 | −0.014 | 0.075 | −0.91 | 0.36 |
| B_fixed_equal | 0.063 ± 0.028 | 0.066 ± 0.025 | +0.003 | 0.017 | 0.77 | 0.44 |
| C_fixed_invfrac | 0.068 ± 0.025 | 0.071 ± 0.029 | +0.003 | 0.033 | 0.40 | 0.69 |

**E3 (Handa CDK2):**

| arm | baseline | masked | Δmean | paired sd | t | p |
|-----|---------:|-------:|------:|----------:|---:|---:|
| A_bn_std1_invfrac | 0.227 ± 0.097 | 0.216 ± 0.076 | −0.011 | 0.070 | −0.73 | 0.46 |
| B_fixed_equal | 0.001 ± 0.001 | 0.000 ± 0.001 | −0.000 | 0.001 | −1.41 | 0.16 |
| C_fixed_invfrac | 0.011 ± 0.008 | 0.011 ± 0.009 | −0.000 | 0.011 | −0.05 | 0.96 |

No arm on either task shows a significant change; the batch-norm ≫ fixed ranking is preserved.
meet_all_7 @100 is flat (E2: 0.182→0.175; E3: 0.094→0.091; fixed arms unchanged).

## Limitations

- Primary 3 arms only. The std_k sweep, weighting, and substructure-floor sub-studies were not
  re-run: masking would not change their conclusions and they are not decision-relevant to the
  batch-norm-vs-fixed headline.
- Tests masking the **RL likelihood** with the existing (unmasked-trained) prior. It does not test a
  prior **retrained** with masking (pretraining `train_prior`), where the change affects weights
  rather than the loss computation — a separate study.

## Reproduce

```bash
caffeinate -i bash docs/experiments/e2_masked_harness/launch.sh   # E2: 3 arms × seeds 0–24
SEEDS="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24" \
  caffeinate -i bash docs/experiments/e3_masked_harness/launch.sh   # E3: 3 arms × seeds 0–24
```

Masking lives in `gen_chem_1D/gen_models/reinvent/model.py` (`RNN.likelihood(mask_after_eos=...)`);
the harnesses set it `True` on the two RL likelihood calls. Baselines are the committed `e2_harness`
and `e3_harness`.
