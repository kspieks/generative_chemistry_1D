"""Analyze E3 results (Handa CDK2-selectivity sweep): scoring-mode / weighting / std / sigmoid arms + floor sub-study.

Reads results.tsv (9 labels x 25 seeds x snapshots 20/50/100). Columns match run.py's writer.
All comparisons are paired on seed; p-values use Holm within each family. Objective only.
Primary task: CDK2 potent (pXC50>=7), GSK3 + EGFR inactive (<=6), + lipo/logS/MW windows.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

COLS = [
    "label", "seed", "step", "skipped", "floor", "n", "gens", "sel_rate", "meet_all",
    "sel_count", "meet_count", "pot_rate", "anti_rate", "prop_rate", "int_div",
    "scaf_div", "novelty", "nn_sim",
]
df = pd.read_csv(Path(__file__).with_name("results.tsv"), sep="\t", header=None, names=COLS)
for c in COLS:
    if c != "label":
        df[c] = pd.to_numeric(df[c], errors="coerce")

STEPS = [20, 50, 100]
ALL = ["A_bn_std1_invfrac", "A_bn_std1.5_invfrac", "A_bn_std2_invfrac", "A_bn_std1_equal",
       "B_fixed_equal", "C_fixed_invfrac", "T_fixed_sigmoid", "A_floor-0.5", "A_floor-1"]


def sub(label, step):
    return df[(df.label == label) & (df.step == step)].sort_values("seed")


def paired(a, b, col="sel_rate", step=100):
    x = sub(a, step).set_index("seed")[col]
    y = sub(b, step).set_index("seed")[col]
    j = x.dropna().index.intersection(y.dropna().index)
    x, y = x.loc[j].values, y.loc[j].values
    t, p = stats.ttest_rel(x, y)
    return x.mean() - y.mean(), t, p, len(j)


def holm(items):  # items: list of (label, diff, t, p); returns with holm p
    items = sorted(items, key=lambda r: r[3])
    m = len(items)
    return [(lab, d, t, p, min((m - i) * p, 1.0)) for i, (lab, d, t, p) in enumerate(items)]


print("rows per label:", df.groupby("label").size().to_dict())
print()

print("=== per-arm @ each step: mean +/- sd over 25 seeds ===")
print(f'{"arm":20s}{"stp":>4s}{"n":>6s}{"coll":>6s}{"gens":>7s}{"sel_rate":>15s}{"meet_all":>14s}'
      f'{"sel_ct":>8s}{"pot":>6s}{"anti":>6s}{"prop":>6s}{"idiv":>6s}{"scaf":>6s}{"nov":>6s}{"nn":>6s}')
for label in ALL:
    for st in STEPS:
        d = sub(label, st)
        coll = int((d.n < 1000).sum())
        sr, ma = d.sel_rate, d.meet_all
        print(f"{label:20s}{st:>4d}{d.n.mean():>6.0f}{coll:>5d}{d.gens.mean():>7.0f}"
              f"{sr.mean():>8.3f}+/-{sr.std(ddof=1):<5.3f}{ma.mean():>7.3f}+/-{ma.std(ddof=1):<5.3f}"
              f"{d.sel_count.mean():>8.0f}{d.pot_rate.mean():>6.2f}{d.anti_rate.mean():>6.2f}"
              f"{d.prop_rate.mean():>6.2f}{d.int_div.mean():>6.2f}{d.scaf_div.mean():>6.2f}"
              f"{d.novelty.mean():>6.2f}{d.nn_sim.mean():>6.2f}")
    print()

print("=== PRIMARY: sel_rate @100, batch-norm(A) vs fixed(B,C), paired t + Holm ===")
for lab, d, t, p, hp in holm([
    (f"{a} vs {b}", *paired(a, b)[:3])
    for a, b in [("A_bn_std1_invfrac", "B_fixed_equal"),
                 ("A_bn_std1_invfrac", "C_fixed_invfrac"),
                 ("B_fixed_equal", "C_fixed_invfrac")]
]):
    print(f"  {lab:38s} diff={d:+.3f} t={t:+.2f} raw_p={p:.2e} holm={hp:.2e}")
print()

print("=== std_k sweep (batch-norm, inverse_fraction), sel_rate @100 vs std1 ===")
for b in ["A_bn_std1.5_invfrac", "A_bn_std2_invfrac"]:
    d, t, p, n = paired("A_bn_std1_invfrac", b)
    print(f"  A_bn_std1_invfrac vs {b:20s} diff={d:+.3f} t={t:+.2f} p={p:.3f} (n={n})")
print()

print("=== weighting under batch-norm: inverse_fraction vs equal, sel_rate @100 ===")
d, t, p, n = paired("A_bn_std1_invfrac", "A_bn_std1_equal")
print(f"  A_bn_std1_invfrac vs A_bn_std1_equal diff={d:+.3f} t={t:+.2f} p={p:.4f} (n={n})")
print()

print("=== sigmoid rescue? T_fixed_sigmoid vs B and C, sel_rate @100 ===")
for b in ["B_fixed_equal", "C_fixed_invfrac"]:
    d, t, p, n = paired("T_fixed_sigmoid", b)
    print(f"  T_fixed_sigmoid vs {b:16s} diff={d:+.3f} t={t:+.2f} p={p:.3f} (n={n})")
print()

print("=== substructure-floor sub-study (same arm, floor 0 / -0.5 / -1) @100 ===")
print(f'{"arm":18s}{"floor":>6s}{"sel_rate":>15s}{"meet_all":>14s}{"int_div":>8s}{"scaf":>6s}{"nn":>6s}')
for label, fl in [("A_bn_std1_invfrac", 0.0), ("A_floor-0.5", -0.5), ("A_floor-1", -1.0)]:
    d = sub(label, 100)
    print(f"{label:18s}{fl:>6.1f}{d.sel_rate.mean():>8.3f}+/-{d.sel_rate.std(ddof=1):<5.3f}"
          f"{d.meet_all.mean():>7.3f}+/-{d.meet_all.std(ddof=1):<5.3f}"
          f"{d.int_div.mean():>8.3f}{d.scaf_div.mean():>6.2f}{d.nn_sim.mean():>6.2f}")
for b in ["A_floor-0.5", "A_floor-1"]:
    for col in ["sel_rate", "int_div", "scaf_div"]:
        d, t, p, n = paired("A_bn_std1_invfrac", b, col=col)
        print(f"  floor0 vs {b:12s} {col:9s} diff={d:+.3f} p={p:.3f}")
print()

print("=== collapse (n<1000) @100 per arm ===")
for label in ALL:
    print(f"  {label:20s} {(sub(label,100).n < 1000).sum()}/25")
