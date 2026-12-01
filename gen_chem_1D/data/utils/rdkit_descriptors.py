"""RDKit-based molecular descriptor and property calculations."""

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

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
    num_rotatable_bonds, logP, TPSA, and num_heavy_atoms.

    Args:
        smiles (str): a SMILES string representing the molecule.

    Returns:
        dict mapping descriptor name to value. Returns NaN for every descriptor
        if the SMILES is invalid or cannot be parsed by RDKit.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {k: np.nan for k in [*_DESCRIPTOR_FNS, "num_heavy_atoms"]}

    result = {k: fn(mol) for k, fn in _DESCRIPTOR_FNS.items()}
    result["num_heavy_atoms"] = mol.GetNumHeavyAtoms()
    return result
