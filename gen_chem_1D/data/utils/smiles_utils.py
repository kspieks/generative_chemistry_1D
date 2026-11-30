"""
Shared utility functions for cleaning and standardizing SMILES.

Each function operates on a single SMILES string and is free of pipeline logic,
so it is safe to import from both the preprocessing and postprocessing workflows.
"""

import numpy as np
from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize


def standardize(smi):
    """
    Standardize a SMILES string: clean up the RDKit molecule, keep the parent
    (largest) fragment, and neutralize charges.

    Preferred over splitting on "." and keeping the longest SMILES string, since
    the parent-fragment choice is based on atom count rather than string length
    (which is inflated by explicit hydrogens, charges, isotopes, and ring digits).

    Reference: https://github.com/greglandrum/RSC_OpenScience_Standardization_202104

    Args:
        smi (str): input SMILES string.

    Returns:
        str: canonical, standardized SMILES, or None if standardization fails.
    """
    try:
        mol = Chem.MolFromSmiles(smi)

        # remove Hs, disconnect metal atoms, normalize, reionize
        clean_mol = rdMolStandardize.Cleanup(mol)

        # if multiple fragments, keep the largest (the "parent" molecule)
        parent_clean_mol = rdMolStandardize.FragmentParent(clean_mol)

        # neutralize ionizable charges (no pKa model, so no pH-dependent reionization)
        uncharger = rdMolStandardize.Uncharger()
        uncharged_parent_clean_mol = uncharger.uncharge(parent_clean_mol)

        """
        # could optionally create standard tautomers
        # no attempt is made at re-ionization at this step or at some pH since RDKit has no pKa calculator
        # instead, the main goal is to represent all molecules in a single standard way
        te = rdMolStandardize.TautomerEnumerator()
        taut_uncharged_parent_clean_mol = te.Canonicalize(uncharged_parent_clean_mol)
        assert taut_uncharged_parent_clean_mol != None
        """

        return Chem.MolToSmiles(uncharged_parent_clean_mol, canonical=True)
    except Exception as e:
        print(f"Error standardizing SMILES {smi}: {e}")
        return None


def remove_multiple_compounds(smi):
    """
    If a SMILES string contains multiple molecules (separated by '.'),
    only keep the largest molecule (i.e., longest SMILES).
    Currently not used since it's superceded by standardize() above.
    """
    smi_list = smi.split(".")
    num_mols = len(smi_list)
    if num_mols == 1:
        return smi_list[0]

    # otherwise keep the largest molecule
    idx = np.argmax([len(s) for s in smi_list])
    return smi_list[idx]


def canonicalize_smiles(smi):
    """Canonicalize the SMILES string."""
    mol = Chem.MolFromSmiles(smi)
    return Chem.MolToSmiles(mol, canonical=True)


def remove_stereochemistry(smi, canonicalize=True):
    """Remove stereochemistry and optionally canonicalize the SMILES."""
    mol = Chem.MolFromSmiles(smi)
    Chem.RemoveStereochemistry(mol)
    return Chem.MolToSmiles(mol, canonical=canonicalize)


def convert_to_standard_isotope(smi):
    """
    Convert all atoms to their standard (most abundant) isotopes.

    Generative models (e.g., REINVENT) occasionally produce non-standard isotopes
    (e.g., [13C], [2H]) even with no such examples in the training set. This resets
    all isotope labels to the standard value, e.g., [13C] to C or [2H] to H.
    http://www.rdkit.org/new_docs/Cookbook.html#isomeric-smiles-without-isotopes
    """
    mol = Chem.MolFromSmiles(smi)
    for atom in mol.GetAtoms():
        if atom.GetIsotope():
            atom.SetIsotope(0)
    return Chem.MolToSmiles(mol, canonical=True)
