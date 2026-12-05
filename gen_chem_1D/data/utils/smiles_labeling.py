"""
Label (not filter) SMILES with per-molecule properties.

This complements data_cleaning.clean_smiles: rather than removing molecules, it
annotates a DataFrame with properties so distributions can be inspected and
cutoffs chosen before cleaning. For example, plot the num_tokens distribution of
a training set to pick a sensible max_len, or the molecular_weight distribution
to choose heavy-atom / weight cutoffs, and flag molecules with radicals, nonzero
formal charge, or unsupported elements.

Intended for preprocessing / characterizing input data. It is not meaningful on
RNN-generated molecules, whose elements are already constrained by the vocabulary.
"""

import numpy as np
import pandas as pd
from rdkit import Chem

from gen_chem_1D.data.utils.rdkit_descriptors import (
    calculate_molecular_descriptors,
    get_formal_charge,
    label_unsupported_elements,
    num_radical_electrons,
)
from gen_chem_1D.gen_models.reinvent.tokenization import RegexTokenizer

# build the tokenizer once; reused for every num_tokens call
_TOKENIZER = RegexTokenizer()


def num_tokens(smi):
    """
    Number of tokens the RNN vocabulary regex splits this SMILES into. Useful for
    choosing max_len, which caps decoding steps (tokens), not SMILES characters.
    Returns NaN for an unparseable SMILES.
    """
    if Chem.MolFromSmiles(smi) is None:
        return np.nan
    return len(_TOKENIZER.tokenize(smi))


def label_smiles(df):
    """
    Add per-molecule property columns to a copy of df, without filtering.

    Adds the physicochemical descriptors from calculate_molecular_descriptors
    (molecular_weight, num_hbond_acceptors, num_hbond_donors, num_rotatable_bonds,
    logP, TPSA, num_heavy_atoms) plus num_radical_electrons, formal_charge,
    unsupported_elements, and num_tokens.

    Args:
        df: dataframe with a 'SMILES' column.

    Returns:
        A copy of df with the property columns appended. Descriptor columns are
        NaN for unparseable SMILES.
    """
    df = df.copy()
    descriptors = pd.DataFrame(
        df.SMILES.apply(calculate_molecular_descriptors).tolist(), index=df.index
    )
    df = df.join(descriptors)
    df["num_radical_electrons"] = df.SMILES.apply(num_radical_electrons)
    df["formal_charge"] = df.SMILES.apply(get_formal_charge)
    df["unsupported_elements"] = df.SMILES.apply(label_unsupported_elements)
    df["num_tokens"] = df.SMILES.apply(num_tokens)
    return df
