"""Step 3: combine the four per-target cleaned kinase CSVs into one file for training.

train_pred_models.py trains one RF per column in `regression_targets` and drops NaN rows
per target (see gen_chem_1D/pred_models/rf_model.py::train_rf). So a single outer-merged
file on canonical SMILES works: each target trains on its own populated rows, and the 239
compounds measured on multiple targets carry several populated columns in one row.

lipo and esol are reused from their existing trained models (rf_lipo.pkl,
rf_logSolubility.pkl); they are NOT retrained here, so they are not in this file.
"""
import os
from functools import reduce

import pandas as pd

HERE = os.path.dirname(__file__)
TARGETS = ['vegfr2', 'flt3', 'fgfr1', 'csf1r']
OUT = os.path.join(HERE, 'data', 'kinase_combined.csv')


def main():
    dfs = []
    for t in TARGETS:
        df = pd.read_csv(os.path.join(HERE, 'data', f'{t}_cleaned.csv'))
        assert list(df.columns) == ['SMILES', t], f'unexpected columns in {t}: {list(df.columns)}'
        dfs.append(df)
    combined = reduce(lambda a, b: a.merge(b, on='SMILES', how='outer'), dfs)
    combined.to_csv(OUT, index=False)
    print(f'wrote {OUT}: {len(combined)} unique SMILES')
    for t in TARGETS:
        print(f'  {t}: {combined[t].notna().sum()} non-null')
    multi = (combined[TARGETS].notna().sum(axis=1) > 1).sum()
    print(f'  compounds with >1 target measured: {multi}')


if __name__ == '__main__':
    main()
