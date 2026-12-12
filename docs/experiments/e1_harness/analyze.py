"""E1 analysis: batch-norm vs fixed scoring. Objective stats only.

Reads results.tsv next to this script (columns:
cond, seed, step, skipped, n, meet_all, lipo_ok, mw_ok) and reproduces every
number in docs/experiments/E1_scoring_comparison.md. Run with no arguments:
    python analyze.py
"""
from pathlib import Path

import numpy as np
from scipy import stats

RESULTS = Path(__file__).with_name("results.tsv")

CONDS = ["A_bn_std1_invfrac", "A_bn_std1.5_invfrac", "A_bn_std2_invfrac",
         "B_fixed_equal", "C_fixed_invfrac"]
LABEL = {"A_bn_std1_invfrac": "A std1 (batch-norm)", "A_bn_std1.5_invfrac": "A std1.5",
         "A_bn_std2_invfrac": "A std2", "B_fixed_equal": "B fixed-equal",
         "C_fixed_invfrac": "C fixed-invfrac"}
CUR = "A_bn_std1_invfrac"
STEPS = [20, 50, 100]
NSEED = 20

rows = []
with open(RESULTS) as f:
    for line in f:
        p = line.rstrip("\n").split("\t")
        if len(p) != 8:
            continue
        rows.append(dict(cond=p[0], seed=int(p[1]), step=int(p[2]), skipped=int(p[3]),
                         n=int(p[4]), meet_all=float(p[5]), lipo_ok=float(p[6]), mw_ok=float(p[7])))


def vec(cond, step, field):
    d = {r["seed"]: r[field] for r in rows if r["cond"] == cond and r["step"] == step}
    return np.array([d[s] for s in range(NSEED)])


def count(cond, step):
    return vec(cond, step, "n") * vec(cond, step, "meet_all")


# ---- A: full table, all conditions x steps ----
print("=== A: full metrics, all conditions x steps (mean +/- sd, ddof=1) ===")
hdr = f'{"condition":20s} {"step":>4s} | {"meet_all":>15s} | {"count=n*ma":>15s} | {"collapse":>8s} | {"meanN":>6s}'
print(hdr); print("-" * len(hdr))
for c in CONDS:
    for st in STEPS:
        ma, n, ct = vec(c, st, "meet_all"), vec(c, st, "n"), count(c, st)
        print(f"{LABEL[c]:20s} {st:>4d} | {ma.mean():6.3f} +/- {ma.std(ddof=1):6.3f} | "
              f"{ct.mean():6.1f} +/- {ct.std(ddof=1):6.1f} | {int((n < 500).sum()):3d}/20  | {n.mean():6.0f}")
    print()

# ---- B: paired t vs batch-norm, Holm within each step ----
print("=== B: paired t-test on meet_all vs batch-norm (A std1), Holm within each step ===")
for st in STEPS:
    base = vec(CUR, st, "meet_all")
    res = []
    for c in CONDS:
        if c == CUR:
            continue
        x = vec(c, st, "meet_all")
        t, p = stats.ttest_rel(x, base)
        res.append((c, x.mean() - base.mean(), t, p))
    res.sort(key=lambda r: r[3])
    m = len(res)
    print(f"  -- step {st} --")
    for i, (c, d, t, p) in enumerate(res):
        holm = min((m - i) * p, 1.0)
        sig = " *" if holm < 0.05 else ""
        print(f"    {LABEL[c]:20s} diff={d:+.3f} t={t:+.2f} raw_p={p:.3f} holm_p={holm:.3f}{sig}")
print()

# ---- C: ranked distinct in-window molecules (count) at step 100 ----
print("=== C: distinct in-window molecules (count = n*meet_all) at step 100, ranked ===")
for c in sorted(CONDS, key=lambda c: -count(c, 100).mean()):
    ct = count(c, 100)
    print(f"  {LABEL[c]:20s} {ct.mean():6.1f} +/- {ct.std(ddof=1):6.1f}   (min {ct.min():.0f}, max {ct.max():.0f})")
print()

# ---- D: step-100 per-condition summary incl. lipo_ok / mw_ok ----
print("=== D: step-100 summary (lipo_ok shows lipo is near-saturated -> MW-dominated) ===")
print(f'  {"condition":20s} {"meet_all":>8s} {"minN":>5s} {"lipo_ok":>8s} {"mw_ok":>7s}')
for c in CONDS:
    print(f"  {LABEL[c]:20s} {vec(c,100,'meet_all').mean():8.3f} {int(vec(c,100,'n').min()):5d} "
          f"{vec(c,100,'lipo_ok').mean():8.3f} {vec(c,100,'mw_ok').mean():7.3f}")
print()

# ---- E: McNemar collapse vs batch-norm (exact binomial on discordant pairs) ----
print("=== E: McNemar collapse (n<500) vs batch-norm, exact binomial ===")
base_col = vec(CUR, 100, "n") < 500
for c in CONDS:
    if c == CUR:
        continue
    col = vec(c, 100, "n") < 500
    b = int(np.sum(base_col & ~col))   # batch-norm collapsed, c did not
    cc = int(np.sum(~base_col & col))  # c collapsed, batch-norm did not
    nd = b + cc
    p = 1.0 if nd == 0 else stats.binomtest(min(b, cc), nd, 0.5).pvalue
    print(f"  {LABEL[c]:20s} bn_only={b:2d} other_only={cc:2d} discordant={nd:2d} p={p:.4f}")
print()

# ---- F: Levene variance on meet_all vs batch-norm ----
print("=== F: Levene test for equal variance of meet_all vs batch-norm (center=median) ===")
base = vec(CUR, 100, "meet_all")
for c in CONDS:
    if c == CUR:
        continue
    x = vec(c, 100, "meet_all")
    w, p = stats.levene(x, base, center="median")
    print(f"  {LABEL[c]:20s} W={w:.3f} p={p:.4f}  sd_ratio(c/bn)={x.std(ddof=1) / base.std(ddof=1):.3f}")
print()

# ---- G: collapse mechanism ----
print("=== G: collapse mechanism (batch-norm, A std1) ===")
n20, n50, n100 = vec(CUR, 20, "n"), vec(CUR, 50, "n"), vec(CUR, 100, "n")
coll50, coll100 = n50 < 500, n100 < 500
print(f"  all seeds n@20 == 500: {bool((n20 == 500).all())}")
print(f"  collapse@50: {int(coll50.sum())}/20   collapse@100: {int(coll100.sum())}/20   "
      f"seeds collapsed at both 50 and 100: {int((coll50 & coll100).sum())}/20")
sk100 = vec(CUR, 100, "skipped")
print(f"  (loop skipped >=1 step) == (collapsed@100) agreement: {int(((sk100 > 0) == coll100).sum())}/20")
ma100 = vec(CUR, 100, "meet_all")
print(f"  bimodal: healthy {int((~coll100).sum())}/20 meet_all mean={ma100[~coll100].mean():.3f}  "
      f"collapsed {int(coll100.sum())}/20 meet_all mean={ma100[coll100].mean():.3f}")
print("  seed-level collapse agreement across batch-norm std variants (n<500 @100):")
bn = ["A_bn_std1_invfrac", "A_bn_std1.5_invfrac", "A_bn_std2_invfrac"]
for s in range(NSEED):
    flags = "".join("C" if vec(c, 100, "n")[s] < 500 else "." for c in bn)
    print(f"    seed {s:2d}: std1={flags[0]} std1.5={flags[1]} std2={flags[2]}")
