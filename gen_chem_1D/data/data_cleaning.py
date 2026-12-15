"""Functions to clean and filter SMILES during data preprocessing."""

import pandas as pd
from rdkit import Chem
from rdkit.Chem import inchi

from gen_chem_1D.data.data_classes import MAX_HEAVY_ATOMS, MIN_HEAVY_ATOMS, SUPPORTED_ELEMENTS
from gen_chem_1D.data.utils.rdkit_descriptors import (
    label_unsupported_elements,
    num_radical_electrons,
    ring_counts,
)
from gen_chem_1D.data.utils.smiles_utils import (
    canonicalize_smiles,
    remove_stereochemistry,
    standardize,
)


def filter_smiles(
    smi,
    min_heavy_atoms=MIN_HEAVY_ATOMS,
    max_heavy_atoms=MAX_HEAVY_ATOMS,
    supported_elements=SUPPORTED_ELEMENTS,
    max_rings=None,
    max_ring_size=None,
):
    """
    Check a SMILES against the heavy-atom-count and supported-element filters.

    Args:
        smi (str): SMILES string (must be parseable by RDKit).
        min_heavy_atoms (int): minimum number of heavy atoms.
        max_heavy_atoms (int): maximum number of heavy atoms.
        supported_elements (set): set of supported element symbols.
        max_rings (int | None): if set, reject molecules with more than this many rings.
        max_ring_size (int | None): if set, reject molecules containing a ring larger than this.

    Returns:
        None if the SMILES passes every filter, otherwise a short string naming
        the first failure: 'too_few_heavy_atoms', 'too_many_heavy_atoms',
        'has_radical_electrons', 'unsupported_element:<symbols>', 'too_many_rings',
        or 'ring_too_large'.
    """
    mol = Chem.MolFromSmiles(smi)
    num_heavy_atoms = mol.GetNumHeavyAtoms()
    if num_heavy_atoms < min_heavy_atoms:
        return "too_few_heavy_atoms"
    if num_heavy_atoms > max_heavy_atoms:
        return "too_many_heavy_atoms"

    # reject radical species; standardization may introduce radicals
    if num_radical_electrons(smi) > 0:
        return "has_radical_electrons"

    # reuse the single element-check implementation in rdkit_descriptors
    unsupported = label_unsupported_elements(smi, supported_elements)
    if unsupported is not None:
        return f"unsupported_element:{','.join(sorted(unsupported))}"

    # optional ring filters (off unless a limit is provided; project-specific)
    if max_rings is not None or max_ring_size is not None:
        n_rings, largest_ring = ring_counts(mol)
        if max_rings is not None and n_rings > max_rings:
            return "too_many_rings"
        if max_ring_size is not None and largest_ring > max_ring_size:
            return "ring_too_large"

    return None


def clean_smiles(
    df,
    min_heavy_atoms=MIN_HEAVY_ATOMS,
    max_heavy_atoms=MAX_HEAVY_ATOMS,
    supported_elements=SUPPORTED_ELEMENTS,
    remove_stereo=True,
    canonicalize=True,
    max_rings=None,
    max_ring_size=None,
):
    """
    Clean the SMILES in a dataframe and report what was discarded.

    Steps:
        - drop rows with a missing SMILES
        - drop SMILES that cannot be parsed by RDKit
        - standardize each SMILES (keep the parent fragment and neutralize charges)
        - filter by heavy-atom count and supported elements
        - optionally remove stereochemistry and canonicalize
        - deduplicate by InChI key

    Args:
        df: dataframe with a 'SMILES' column.
        min_heavy_atoms (int): minimum number of heavy atoms.
        max_heavy_atoms (int): maximum number of heavy atoms.
        supported_elements (set): set of supported element symbols.
        remove_stereo (bool): whether to strip stereochemistry.
        canonicalize (bool): whether to canonicalize the SMILES.
        max_rings (int | None): if set, drop molecules with more than this many rings.
        max_ring_size (int | None): if set, drop molecules with a ring larger than this.

    Returns:
        (kept_df, discarded_df). discarded_df holds every removed row with its
        original columns plus a 'discard_reason' column, so exclusions stay
        traceable (e.g., to show a chemist why a molecule was dropped).

        Optional audit: discarded_df captures every dropped row and why. For surviving
        rows, the returned kept_df keeps the input index in memory, so a net
        before->after is available by joining the pre-clean SMILES on that index
        immediately after cleaning. However, that index is not persisted by
        to_csv(index=False); to link before/after across saved files, carry an
        explicit id column on the input instead (kept_df preserves extra columns). 
        For a full per-transformation audit (before/after at each
        standardization step), consider CleanMol:
        https://github.com/nurtilekgalimov/cleanmol (overview:
        https://www.linkedin.com/posts/nurtilek-galimov-258ab5107_cheminformatics-drugdiscovery-machinelearning-share-7448748923533336576-XAsS/).
    """
    print("Cleaning dataset...")
    print(f"Dataframe has {len(df)} rows")

    if "SMILES" not in df.columns:
        raise ValueError("Column containing SMILES strings must be labeled as 'SMILES'.")

    df = df.copy()
    discarded = []

    def _record_discarded(rows, reason):
        if len(rows):
            rows = rows.copy()
            rows["discard_reason"] = reason
            discarded.append(rows)

    # 1. missing SMILES
    missing = df[df.SMILES.isna()]
    _record_discarded(missing, "missing_smiles")
    print(f"Removing {len(missing)} rows that are missing a SMILES string")
    df = df[~df.SMILES.isna()]

    # 2. unparseable SMILES that cannot be rendered by RDKit
    invalid_mask = df.SMILES.apply(lambda smi: Chem.MolFromSmiles(smi) is None)
    _record_discarded(df[invalid_mask], "unparseable")
    print(f"Removing {int(invalid_mask.sum())} invalid SMILES that could not be rendered by RDKit")
    df = df[~invalid_mask]

    # 3. standardize (keep the parent fragment and neutralize charges)
    print("Standardizing SMILES (keeping the parent fragment and neutralizing charges)...")
    standardized = df.SMILES.apply(standardize)
    std_fail_mask = standardized.isna()
    _record_discarded(df[std_fail_mask], "standardization_failed")
    if std_fail_mask.any():
        print(f"Removing {int(std_fail_mask.sum())} SMILES that failed standardization")
    df = df[~std_fail_mask].copy()
    df["SMILES"] = standardized[~std_fail_mask]

    # 4. heavy-atom-count and supported-element filters
    reasons = df.SMILES.apply(
        lambda smi: filter_smiles(
            smi, min_heavy_atoms, max_heavy_atoms, supported_elements, max_rings, max_ring_size
        )
    )
    filter_fail_mask = reasons.notna()
    if filter_fail_mask.any():
        failed = df[filter_fail_mask].copy()
        failed["discard_reason"] = reasons[filter_fail_mask]
        discarded.append(failed)
    print(
        f"Removing {int(filter_fail_mask.sum())} SMILES that did not pass the "
        "heavy-atom-count or supported-element filters"
    )
    df = df[~filter_fail_mask].copy()

    # 5. optionally remove stereochemistry and canonicalize
    if remove_stereo:
        print("Removing stereochemistry from all SMILES")
        df["SMILES"] = df.SMILES.apply(remove_stereochemistry, canonicalize=canonicalize)
    elif canonicalize:
        df["SMILES"] = df.SMILES.apply(canonicalize_smiles)

    # 6. deduplicate by InChI key
    df["inchi_key"] = df.SMILES.apply(lambda smi: inchi.MolToInchiKey(Chem.MolFromSmiles(smi)))
    dup_mask = df.duplicated(subset=["inchi_key"])
    _record_discarded(df[dup_mask], "duplicate_inchi_key")
    print(f"Removing {int(dup_mask.sum())} compounds with a duplicate InChI key")
    df = df[~dup_mask].copy()

    print(f"Final cleaned file has {len(df)} rows\n")

    if discarded:
        discarded_df = pd.concat(discarded, ignore_index=True)
    else:
        discarded_df = pd.DataFrame(columns=[*df.columns, "discard_reason"])

    return df, discarded_df
