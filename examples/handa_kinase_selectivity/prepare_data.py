"""Convert the Handa et al. 2023 Supporting Datasets (xlsx) into cleaned per-target CSVs.

Source: Handa, Thomas, Kageyama, Iijima, Bender, "On the difficulty of validating molecular
generative models realistically: a case study on public and proprietary data," J. Cheminformatics
2023, 15:112, doi:10.1186/s13321-023-00781-1. The five public datasets are Additional files 1-5
(ExCAPE-DB: DRD2, GSK3, CDK2, EGFR, ADRB2). Download those xlsx from the article, then:

    uv run --with openpyxl python prepare_data.py --src <dir_with_the_xlsx>

Each sheet has columns [Pseudo_time_series, CID, SMILES, pXC50]. This script drops unphysical
pXC50 (> 12), standardizes with the repo clean_smiles (desalt, heavy-atom/element filter, strip
stereo, canonicalize, dedupe by InChIKey), collapses duplicate SMILES by median pXC50, and writes
data/<target>_cleaned.csv (columns SMILES, <target>) plus data/handa_combined.csv (all targets).
"""
import argparse
import os
import sys

import pandas as pd
from rdkit import RDLogger

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
from gen_chem_1D.data.data_cleaning import clean_smiles

RDLogger.DisableLog("rdApp.*")

TARGETS = {
    "drd2": "Supporting_Dataset_1_DRD2.xlsx",
    "gsk3": "Supporting_Dataset_2_GSK3.xlsx",
    "cdk2": "Supporting_Dataset_3_CDK2.xlsx",
    "egfr": "Supporting_Dataset_4_EGFR.xlsx",
    "adrb2": "Supporting_Dataset_5_ADRB2.xlsx",
}
PXC50_CAP = 12.0  # drop unphysical values (> ~1 pM); only affects DRD2 (15.0, 12.52)
OUTDIR = os.path.join(os.path.dirname(__file__), "data")


def clean_one(name, path):
    df = pd.read_excel(path)
    smi = [c for c in df.columns if c.startswith("SMILES")][0]
    pxc = [c for c in df.columns if c.startswith("pXC50")][0]
    d = df[[smi, pxc]].rename(columns={smi: "SMILES", pxc: name})
    n_raw = len(d)
    d = d[d[name] <= PXC50_CAP]
    n_capped = n_raw - len(d)
    kept, _disc = clean_smiles(d.copy())
    kept = kept.groupby("SMILES", as_index=False).agg(**{name: (name, "median")})
    s = kept[name]
    print(f"{name:5s}: raw={n_raw} capped={n_capped} cleaned={len(kept)}  "
          f"pXC50 min={s.min():.2f} max={s.max():.2f} >=7:{(s >= 7).sum()} <=6:{(s <= 6).sum()}")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="./handa_supporting_data",
                    help="directory containing the five Supporting_Dataset_*.xlsx files")
    a = ap.parse_args()
    os.makedirs(OUTDIR, exist_ok=True)
    per_target = {}
    for name, fname in TARGETS.items():
        path = os.path.join(a.src, fname)
        cleaned = clean_one(name, path)
        cleaned.to_csv(os.path.join(OUTDIR, f"{name}_cleaned.csv"), index=False)
        per_target[name] = cleaned
    # combined: outer-merge all targets on SMILES (compound sets are mostly disjoint across projects)
    combined = None
    for name, df in per_target.items():
        combined = df if combined is None else combined.merge(df, on="SMILES", how="outer")
    combined.to_csv(os.path.join(OUTDIR, "handa_combined.csv"), index=False)
    print(f"wrote data/handa_combined.csv  shape={combined.shape}")


if __name__ == "__main__":
    main()
