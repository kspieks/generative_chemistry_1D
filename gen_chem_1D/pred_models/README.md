# Scoring and reward

This document describes how a generated molecule becomes a reward during agent training. 
The code is in `scoring_functions.py` (per-molecule scores) and `gen_models/reinvent/train_agent.py`
(substructure penalty and the final reward).

## Pipeline

For a batch of SMILES, `MultiScore.__call__`:

1. Each scorer maps a molecule to a raw value (an RDKit property via `CalcProp`, or a
   random-forest prediction via `RFPredictor`), then to a `[0, 1]` score with its scale.
2. Scores are clipped to `[0, 1]`.
3. `frac[j]` = fraction of the batch whose objective `j` score exceeds its acceptable value.
4. Weights are proportional to `1 / frac` (see below).
5. Each objective is batch-normalized (see below).
6. Weighted sum across objectives.
7. The summed score is min-max rescaled across the batch to `[0, 1]`.

`train_agent` then applies any substructure penalty and scales by `reward_multiplier`
before the score enters the loss.

## Scale forms (`ConvertScore`)

Each objective is configured with 1, 3, or 4 numbers. The transform is a linear ramp or a tent.

| Values | Meaning | Score of a value `x` |
|---|---|---|
| `[acceptable]` | the raw value is already in `[0, 1]` | `x` unchanged |
| `[acceptable, worst, best]` | linear ramp | `(x - worst) / (best - worst)` |
| `[acc_low, acc_high, min, max]` | tent over a window | `1 - abs(mid - x) / w`, where `mid = (acc_low + acc_high)/2` and `w = max(abs(min - mid), abs(max - mid))` |

- The 3-value ramp keeps rewarding improvement all the way to `best`; it does not plateau.
- The 4-value tent peaks at the window midpoint and falls off linearly on both sides. A
  molecule at a window edge scores below 1, so the middle of an acceptable window is rewarded
  more than its edges. This is a tent, not a plateau.
- `acc` (the score at the acceptable value) is the threshold used for `frac` in step 3.

## Inverse-fraction weighting (step 4)

`weights ∝ 1 / frac`, normalized to sum to 1. When an objective is satisfied by no molecule in
the batch (`frac == 0`), its `frac` is set to 0.001 so the weight stays finite. The objective
that the fewest molecules currently satisfy gets the most weight, so the agent is pushed toward
whatever is hardest in the current batch. The weights change from batch to batch.

This is a weighted arithmetic sum: a high score on one objective can still compensate for a low
score on another. It is not a geometric mean, which would drive the combined score toward 0
when any single objective is near 0.

## Batch normalization (step 5)

Each objective is centered on the batch: `(score - (mean - std)) / (2*std)`, then clipped to
`[0, 1]`. Values more than one standard deviation from the batch mean saturate at 0 or 1. The
final summed score is then min-max rescaled across the batch (step 7).

Consequence: a molecule's reward depends on the other molecules in the batch (non-stationary).
The same molecule can get a different reward in a different batch. This differs from Reinvent
3.2 and REINVENT4, which use fixed transforms, so a molecule's component scores do not depend
on the batch.

Degenerate batches: if an objective has zero spread in a batch (every molecule identical on
that objective), or if every molecule ends with the same summed score, the normalization
divides by zero and produces NaN. The agent loop skips batches with fewer than `MIN_BATCH_SIZE`
valid unique molecules, which removes the common cause.

## Substructure penalties (`train_agent`)

Configured under `substructure_matching` as SMILES or SMARTS patterns mapped to a value. After
`MultiScore`, the reward is multiplied by `factor = 1 + sum(value_i * match_i)`, where `match_i`
is 1 if the molecule contains pattern `i`.

The value you set is a weight, not the factor itself:
- Penalize a pattern with a negative value. `-0.2` gives `factor = 0.8`, so a matching molecule
  keeps 80% of its reward. A single `-0.2` does not make the reward negative; the reward only
  goes negative if the matched values sum below `-1`.
- Encourage a pattern with a positive value. `+0.2` gives `factor = 1.2`, a 20% boost. You do
  not need a value above 1 to reward a pattern; any positive value raises the reward above its
  `MultiScore` value.

Notes:
- The factor scales only that molecule's own reward, so it does not change any other molecule's
  reward. Typical configs use one or two patterns at about `+/- 0.2`, keeping the factor near 1.
- A value negative enough (or enough matching negative patterns summing below `-1`) drives the
  reward below 0, which actively pushes the agent away from the pattern. For penalizing motifs
  linked to toxicity this is the intended behavior, so the factor is deliberately not clamped to
  `[0, 1]`.
- A molecule whose `MultiScore` reward is already 0 (the batch minimum, after step 7) cannot be
  changed by the multiplicative factor.

## Choosing a scale per property

The current code offers only the linear ramp (1 or 3 values) and the tent (4 values). REINVENT4
additionally offers sigmoid, step, and double-sigmoid transforms. Because the score enters the loss as a constant, the transform shape sets only the
relative reward among molecules, not any gradient.

| Property (`CALC_PROPS`) | Typical goal | Scale to use today | Note |
|---|---|---|---|
| `mw` (molecular weight) | a window (e.g. 450-550) | 4-value tent | both too small and too large are bad |
| `logp` (MolLogP) | a window (e.g. 1-3) | 4-value tent | both extremes bad, like mw |
| `tpsa` | an upper ceiling (e.g. < 90 or < 140) | 3-value ramp, `best` low and `worst` high | monotonic, lower is better |
| `hbd` (H-bond donors) | ceiling (Lipinski <= 5) | 3-value ramp down | integer, few distinct values |
| `hba` (H-bond acceptors) | ceiling (Lipinski <= 10) | 3-value ramp down | integer, small range |
| `rotb` (rotatable bonds) | ceiling (Veber <= 10) | 3-value ramp down | integer, small range |
| `num_aromatic_rings` | ceiling (e.g. <= 3) | 3-value ramp down | integer; high counts linked to attrition |
| `fracsp3` (fraction sp3) | higher, or a lower bound | 3-value ramp up | already in [0, 1] |
| `coo_counts` (carboxylic acids) | a count target (often 0 or <= 1) | 3-value ramp | integer threshold |

- Continuous properties (`mw`, `logp`, `tpsa`, `fracsp3`) are where a smooth sigmoid or
  double-sigmoid would change behavior most, by rewarding a whole acceptable range evenly
  instead of peaking at a single point.
- Integer, small-range properties (`hbd`, `hba`, `rotb`, `coo_counts`, `num_aromatic_rings`)
  take few distinct values, so the ramp captures the intent and a smoother transform would add
  little.
- `rf_*` predictions use the same scale forms; pick ramp or tent by whether the target is
  "higher is better" or "inside a window".

## Potency and selectivity (`rf_*` predictors)

Potency against a biological target is a predicted property, so it is an `rf_*` objective (an
`RFPredictor`, and in future a Chemprop predictor), not a `CALC_PROPS` entry. A typical
selectivity design uses one predictor per target.

| Objective | Goal | Scale to use | Scale example (3-value `[acceptable, worst, best]`) |
|---|---|---|---|
| on-target potency (e.g. VEGFR pIC50) | higher is better | 3-value ramp up | `[7, 5, 9]`: worst at pIC50 5, best at 9 |
| off-target potency (e.g. another kinase) | lower is better | 3-value ramp down | `[6, 8, 4]`: worst at 8, best at 4 (worst > best, so the ramp decreases) |

To bias the generator toward a VEGFR inhibitor that spares other kinases, add the on-target
predictor as a "higher is better" objective and each off-target predictor as a "lower is
better" objective (a 3-value scale with `worst > best` makes `(x - worst)/(best - worst)`
decrease as the predicted off-target potency rises). Selectivity then emerges from satisfying
all of these at once, rather than from a single selectivity score.

Two points specific to this repo's reward:

- The combination in step 6 is a weighted arithmetic sum, which is compensatory. A molecule
  that is very potent on-target but also potent off-target can still score well, because the
  high on-target score offsets the poor off-target score. That is the opposite of selectivity.
  This is the case where a geometric mean matters most: it drives the combined score toward 0
  if any single objective is poor, so a molecule only scores well when it is potent on-target
  *and* clean off-target. Modeling selectivity directly (for example scoring the predicted on-
  minus off-target potency as one derived objective) is another option; the current code scores
  each predictor independently.
- The inverse-fraction weighting (step 4) already shifts weight toward whichever objective the
  batch currently fails most, so if few molecules are selective, the off-target objective is
  up-weighted automatically. This is still compensatory within a batch, not a hard "all must
  pass" rule.

