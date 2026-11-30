"""Tests for the scoring aggregation modes and the additive substructure penalty.

Run: `python tests/test_scoring_functions.py` or `pytest tests/test_scoring_functions.py`.
"""

import warnings

import numpy as np

import gen_chem_1D.pred_models.scoring_functions as SF

# 3 molecules x 2 objectives, non-degenerate
S = np.array([[0.9, 0.2], [0.5, 0.8], [0.1, 0.6]])
SMIS = ["C", "CC", "CCC"]


def _multiscore(mode, wm="inverse_fraction", std_k=1.0):
    m = SF.MultiScore(
        {"mw": [450, 550, 300, 700], "tpsa": [60, 90, 0, 140]},
        scoring_mode=mode,
        weights_mode=wm,
        std_k=std_k,
    )
    m.scorers = [(lambda c: lambda x, features=None: S[:, c])(c) for c in range(2)]
    m.acclist = [0.5, 0.5]
    return m


def _invfrac_weights():
    frac = np.sum(np.clip(S, 0, 1) > [0.5, 0.5], axis=0) / len(S)
    frac2 = np.array([f if f > 0 else 0.001 for f in frac])
    return 1 / frac2 / np.sum(1 / frac2)


def test_batch_norm_matches_historical_formula():
    sc = np.clip(S, 0, 1)
    w = _invfrac_weights()
    mn, sd = sc.mean(0), sc.std(0)
    norm = np.clip((sc - (mn - sd)) / ((mn + sd) - (mn - sd)), 0, 1)
    scal = np.sum(norm * w, axis=1)
    ref = (scal - scal.min()) / (scal.max() - scal.min())
    got, _ = _multiscore("batch_norm")(SMIS)
    assert np.allclose(got, ref, atol=1e-6)


def test_fixed_is_weighted_sum():
    got, _ = _multiscore("fixed")(SMIS)
    assert np.allclose(got, np.sum(np.clip(S, 0, 1) * _invfrac_weights(), axis=1), atol=1e-6)


def test_fixed_equal_is_mean():
    got, _ = _multiscore("fixed", "equal")(SMIS)
    assert np.allclose(got, np.clip(S, 0, 1).mean(1), atol=1e-6)


def test_fixed_sigmoid_sharpens():
    got, _ = _multiscore("fixed_sigmoid", "equal")(SMIS)
    sig = 1 / (1 + np.exp(-10 * (np.clip(S, 0, 1) - 0.5)))
    assert np.allclose(got, sig.mean(1), atol=1e-6)


def test_std_k_ignored_for_fixed_warns():
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        _multiscore("fixed", std_k=2.0)
        assert any("std_k" in str(x.message) for x in wl)


def test_degenerate_batch_no_nan():
    Sd = np.array([[0.5, 0.5], [0.5, 0.5]])
    m = SF.MultiScore(
        {"mw": [450, 550, 300, 700], "tpsa": [60, 90, 0, 140]}, scoring_mode="batch_norm"
    )
    m.scorers = [(lambda c: lambda x, features=None: Sd[:, c])(c) for c in range(2)]
    m.acclist = [0.5, 0.5]
    g, _ = m(["C", "CC"])
    assert not np.any(np.isnan(g))


def test_invalid_modes_raise():
    for bad in [dict(scoring_mode="nope"), dict(weights_mode="nope")]:
        try:
            SF.MultiScore({"mw": [450, 550, 300, 700]}, **bad)
            assert False, "expected ValueError"
        except ValueError:
            pass


def test_additive_substructure_penalty():
    """Mirror train_agent's additive clamp: final = clip(score + sum(deltas), floor, 1)."""

    def apply(score, deltas, floor):
        return float(np.clip(score + sum(deltas), floor, 1.0))

    assert apply(0.9, [-0.2], 0.0) == 0.7  # mild penalty
    assert apply(0.0, [-0.2, -0.2], 0.0) == 0.0  # clamp cannot penalize a zero-score molecule
    assert apply(0.0, [-0.2, -0.2], -1.0) == -0.4  # negative floor can
    assert apply(0.9, [-0.2] * 6, 0.0) == 0.0  # no sign-flip overshoot (old form gave -0.18)
    assert apply(0.5, [0.2], 0.0) == 0.7  # reward a liked scaffold


def test_rf_predictor_reuses_shared_features():
    """RFPredictor.predict must use a provided feature matrix and NOT re-featurize."""
    import gen_chem_1D.pred_models.scoring_functions as sfmod

    orig = sfmod.create_features

    def boom(*a, **k):
        raise AssertionError("create_features should not run when features are provided")

    sfmod.create_features = boom
    try:
        rf = sfmod.RFPredictor.__new__(sfmod.RFPredictor)  # skip __init__ / model load
        rf.model = type("M", (), {"predict": staticmethod(lambda X: X.sum(axis=1))})()
        out = rf.predict(["C", "CC"], features=np.array([[1.0, 2.0], [3.0, 4.0]]))
        assert np.allclose(out, [3.0, 7.0])
    finally:
        sfmod.create_features = orig


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nall {len(fns)} tests passed")
