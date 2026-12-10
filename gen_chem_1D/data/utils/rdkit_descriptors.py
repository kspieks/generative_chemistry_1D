"""RDKit-based molecular descriptor and property calculations."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from gen_chem_1D.data.data_classes import SUPPORTED_ELEMENTS

_DESCRIPTOR_FNS = {
    "molecular_weight": Descriptors.MolWt,
    "num_hbond_acceptors": Descriptors.NumHAcceptors,
    "num_hbond_donors": Descriptors.NumHDonors,
    "num_rotatable_bonds": Descriptors.NumRotatableBonds,
    "logP": Descriptors.MolLogP,
    "TPSA": Descriptors.TPSA,
}


def calculate_molecular_descriptors(smiles: str) -> dict[str, float]:
    """
    Calculate physicochemical descriptors for a single molecule. The descriptors
    cover the quantities used in drug-likeness screening (Lipinski's Rule of Five
    and Veber's rules): molecular_weight, num_hbond_acceptors, num_hbond_donors,
    num_rotatable_bonds, logP, TPSA, num_heavy_atoms, num_rings, and max_ring_size.

    Args:
        smiles (str): a SMILES string representing the molecule.

    Returns:
        dict mapping descriptor name to value. Returns NaN for every descriptor
        if the SMILES is invalid or cannot be parsed by RDKit.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {
            k: np.nan for k in [*_DESCRIPTOR_FNS, "num_heavy_atoms", "num_rings", "max_ring_size"]
        }

    result = {k: fn(mol) for k, fn in _DESCRIPTOR_FNS.items()}
    result["num_heavy_atoms"] = mol.GetNumHeavyAtoms()
    num_rings, max_ring_size = ring_counts(mol)
    result["num_rings"] = num_rings
    result["max_ring_size"] = max_ring_size
    return result


def ring_counts(mol):
    """
    Return (num_rings, max_ring_size) for a parsed RDKit molecule, where num_rings
    is the number of SSSR rings and max_ring_size is the largest ring's size (0 for
    an acyclic molecule).
    """
    atom_rings = mol.GetRingInfo().AtomRings()
    return len(atom_rings), max((len(ring) for ring in atom_rings), default=0)


def num_radical_electrons(smi):
    """Return the number of radical electrons, or NaN if the SMILES is unparseable."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.nan
    return Descriptors.NumRadicalElectrons(mol)


def get_formal_charge(smi):
    """Return the net formal charge, or NaN if the SMILES is unparseable."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.nan
    return Chem.GetFormalCharge(mol)


def label_unsupported_elements(smi, supported_elements=SUPPORTED_ELEMENTS):
    """
    Return the set of element symbols in the molecule that are not in
    supported_elements, or None if all elements are supported (or the SMILES is
    unparseable, in which case there is nothing to report).
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    unsupported = {
        atom.GetSymbol() for atom in mol.GetAtoms() if atom.GetSymbol() not in supported_elements
    }
    return unsupported or None
