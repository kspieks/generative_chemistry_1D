"""Scoring-function variants for experiment E1 (stationary vs non-stationary).

Each variant replaces MultiScore.__call__. All variants share the clip-to-[0,1]
on the per-objective scores and the fraction computation; they differ in:
  - batch_norm: whether each objective is centered on the batch mean +- std_k*std
    and the final scalar is min-max rescaled (non-stationary), or the clipped
    per-objective scores are combined directly (stationary, fixed).
  - std_k: width of the centering window in std units (only used if batch_norm).
  - weights_mode: 'inverse_fraction' (repo default) or 'equal'.
"""
import numpy as np


def make_call(batch_norm=True, std_k=1.0, weights_mode='inverse_fraction'):
    def __call__(self, smiles_list):
        scores = np.vstack([s(smiles_list) for s in self.scorers]).T
        scores = np.clip(scores, 0, 1)

        frac = np.sum(scores > self.acclist, axis=0) / len(scores)

        if weights_mode == 'inverse_fraction':
            frac2 = np.array([f if f > 0 else 0.001 for f in frac])
            weights = 1 / frac2 / np.sum(1 / frac2)
        else:  # equal
            weights = np.ones(scores.shape[1]) / scores.shape[1]

        if batch_norm:
            std_tmp = np.std(scores, axis=0)
            mean_tmp = np.mean(scores, axis=0)
            mint = mean_tmp - std_k * std_tmp
            maxt = mean_tmp + std_k * std_tmp
            spread = maxt - mint
            constant = spread == 0
            scores = (scores - mint) / np.where(constant, 1.0, spread)
            scores[:, constant] = 0.5
            scores = np.clip(scores, 0, 1)

        scalar_scores = np.sum(scores * weights, axis=1)

        if batch_norm:
            rng = np.max(scalar_scores) - np.min(scalar_scores)
            if rng == 0:
                scalar_scores = np.full_like(scalar_scores, 0.5)
            else:
                scalar_scores = (scalar_scores - np.min(scalar_scores)) / rng

        return scalar_scores.astype(np.float32), frac

    return __call__


# condition name -> kwargs
CONDITIONS = {
    'A_bn_std1_invfrac':   dict(batch_norm=True,  std_k=1.0, weights_mode='inverse_fraction'),
    'A_bn_std1.5_invfrac': dict(batch_norm=True,  std_k=1.5, weights_mode='inverse_fraction'),
    'A_bn_std2_invfrac':   dict(batch_norm=True,  std_k=2.0, weights_mode='inverse_fraction'),
    'B_fixed_equal':       dict(batch_norm=False,            weights_mode='equal'),
    'C_fixed_invfrac':     dict(batch_norm=False,            weights_mode='inverse_fraction'),
}
