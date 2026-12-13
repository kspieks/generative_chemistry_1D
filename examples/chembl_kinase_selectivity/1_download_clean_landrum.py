"""Step 1 (Landrum targets): download curated VEGFR2 + FLT3 IC50 datasets, aggregate
replicate measurements to one pChEMBL per compound, standardize with the repo's
clean_smiles, and report the pChEMBL distribution for cutoff selection.

Data: Landrum & Riniker "max curation" IC50 sets (ChEMBL32), from
https://github.com/rinikerlab/overlapping_assays (doi:10.26434/chemrxiv-2024-2smhk).

FGFR1 / CSF1R are handled separately (raw ChEMBL via chembl_downloader) once unblocked.
"""
import io
import os
import sys
import gzip
import urllib.request

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
from gen_chem_1D.data.data_cleaning import clean_smiles

BASE = 'https://raw.githubusercontent.com/rinikerlab/overlapping_assays/main/datasets/source_data'
TARGETS = {
    'vegfr2': 'target_CHEMBL279-1.IC50.csv.gz',   # 1751 rows, median 7.04
    # NOTE: the Landrum repo's file contents are swapped vs its YAML num_points for FLT3.
    # The file named "-1" actually holds the larger set (516 rows, median 7.21); "-2"
    # holds 203 rows. We use the larger set (by content) for the FLT3 model.
    'flt3':   'target_CHEMBL1974-1.IC50.csv.gz',  # 516 rows, median 7.21 (verified by content)
}
OUTDIR = os.path.join(os.path.dirname(__file__), 'data')


def fetch(fname):
    url = f'{BASE}/{fname}'
    print(f'  downloading {url}')
    raw = urllib.request.urlopen(url).read()
    return pd.read_csv(io.BytesIO(gzip.decompress(raw)))


def describe(series, label):
    q = series.quantile([0, 0.25, 0.5, 0.75, 1.0]).round(2).tolist()
    print(f'  {label}: n={len(series)}  min={q[0]} q25={q[1]} median={q[2]} q75={q[3]} max={q[4]}')


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    for name, fname in TARGETS.items():
        print(f'\n=== {name} ({fname}) ===')
        df = fetch(fname)
        print(f'  raw rows: {len(df)}  columns: {list(df.columns)}')
        # one pChEMBL per compound: median across the curated assay rows
        agg = (df.groupby('compound_chembl_id')
                 .agg(SMILES=('canonical_smiles', 'first'),
                      pchembl=('pchembl_value', 'median'),
                      n_meas=('pchembl_value', 'size'))
                 .reset_index())
        print(f'  unique compounds: {len(agg)}')
        describe(agg['pchembl'], 'pChEMBL (pre-clean)')
        # standardize structures with the repo pipeline (desalt, filter, canonical, dedupe)
        cleaned, _discarded = clean_smiles(agg[['SMILES', 'pchembl', 'compound_chembl_id']].copy())
        # re-aggregate in case standardization merged distinct inputs
        cleaned = (cleaned.groupby('SMILES', as_index=False)
                          .agg(pchembl=('pchembl', 'median')))
        describe(cleaned['pchembl'], 'pChEMBL (post-clean)')
        out = os.path.join(OUTDIR, f'{name}_cleaned.csv')
        cleaned.rename(columns={'pchembl': name}).to_csv(out, index=False)
        print(f'  wrote {out}  ({len(cleaned)} compounds)')


if __name__ == '__main__':
    main()
