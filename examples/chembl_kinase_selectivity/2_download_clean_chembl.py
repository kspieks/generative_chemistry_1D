"""Step 2 (anti-targets): pull raw FGFR1 + CSF1R IC50 data from the ChEMBL REST API and clean it
with a simple in-house pipeline. Each filtering step prints its count for the README.

FGFR1 and CSF1R are NOT in Landrum & Riniker's curated "overlapping assays" set, so -- unlike
VEGFR2/FLT3, which reuse Landrum's pre-curated data directly -- there is no curated source to take
advantage of here. This script does its own lighter cleaning; it does NOT reproduce the paper's
method, and the median aggregation and spread filter below are our own heuristics, not the paper's.

Cleaning applied here: IC50 only, pChEMBL present, drop rows with a data_validity_comment,
standard_relation '=' only, median pChEMBL per compound (robust to outlier assays), drop compounds
whose replicate pChEMBL std > 1.0 unit, then repo clean_smiles (desalt/filter/canonical/dedupe).

The REST API returns whatever ChEMBL release is current at run time; this script neither pins nor
records it (this snapshot was pulled under ChEMBL 37 on 2026-12-08, inferred from the pull date).

To actually reproduce Landrum & Riniker's "maximal curation" (doi:10.1021/acs.jcim.4c00049) for a
target not in their set, you would instead curate *which assays* may be combined using ChEMBL assay
metadata, rather than aggregating replicates with a median: keep only document-linked assays with
curation confidence score 9 and unqualified nM values; drop mutant/variant assays unless a
variant_id is set; group assays by target plus a hash of their metadata (assay_type, organism,
tax_id, strain, tissue, cell_type, subcellular_fraction, bao_format, category) and treat same-hash
assays as combinable; drop activity pairs from the same document or that are exactly equal or
exactly 3.0 log units apart (copied-value artifacts); and when one document has several assays on
the target, keep only the largest. We did not implement this.
"""
import json
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
from gen_chem_1D.data.data_cleaning import clean_smiles

HOST = 'https://www.ebi.ac.uk'
TARGETS = {'fgfr1': 'CHEMBL3650', 'csf1r': 'CHEMBL1844'}
ONLY = 'molecule_chembl_id,canonical_smiles,pchembl_value,standard_relation,data_validity_comment,standard_type'
OUTDIR = os.path.join(os.path.dirname(__file__), 'data')
SPREAD_MAX = 1.0  # drop compounds whose replicate pChEMBL std exceeds this


def fetch_all(target_chembl_id):
    url = (f'{HOST}/chembl/api/data/activity.json?target_chembl_id={target_chembl_id}'
           f'&standard_type=IC50&pchembl_value__isnull=false&limit=1000&only={ONLY}')
    rows = []
    while url:
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = json.load(r)
                break
            except Exception as e:
                if attempt == 3:
                    raise
                time.sleep(3)
        rows.extend(data['activities'])
        nxt = data['page_meta']['next']
        url = HOST + nxt if nxt else None
    return pd.DataFrame(rows)


def clean_target(name, tid):
    print(f'\n=== {name} ({tid}) ===')
    df = fetch_all(tid)
    print(f'  raw IC50 activities with pChEMBL: {len(df)}')
    df = df[df['data_validity_comment'].isna()]
    print(f'  after dropping data_validity_comment flags: {len(df)}')
    df = df[df['standard_relation'] == '=']
    print(f"  after keeping standard_relation '=': {len(df)}")
    df = df.dropna(subset=['canonical_smiles', 'pchembl_value'])
    df['pchembl_value'] = df['pchembl_value'].astype(float)
    # aggregate replicates per compound; drop high-spread compounds
    g = df.groupby('molecule_chembl_id').agg(
        SMILES=('canonical_smiles', 'first'),
        pchembl=('pchembl_value', 'median'),
        spread=('pchembl_value', lambda x: x.std(ddof=0) if len(x) > 1 else 0.0),
        n=('pchembl_value', 'size')).reset_index()
    print(f'  unique compounds: {len(g)}  (with replicates: {(g.n > 1).sum()})')
    g = g[g['spread'] <= SPREAD_MAX]
    print(f'  after dropping replicate spread > {SPREAD_MAX}: {len(g)}')
    cleaned, _discarded = clean_smiles(g[['SMILES', 'pchembl']].copy())
    cleaned = cleaned.groupby('SMILES', as_index=False).agg(pchembl=('pchembl', 'median'))
    s = cleaned['pchembl']
    print(f'  FINAL cleaned compounds: {len(cleaned)}')
    print(f'  pChEMBL: min={s.min():.2f} p40={np.percentile(s,40):.2f} median={s.median():.2f} '
          f'p60={np.percentile(s,60):.2f} max={s.max():.2f}')
    out = os.path.join(OUTDIR, f'{name}_cleaned.csv')
    cleaned.rename(columns={'pchembl': name}).to_csv(out, index=False)
    print(f'  wrote {out}')


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    for name, tid in TARGETS.items():
        clean_target(name, tid)


if __name__ == '__main__':
    main()
