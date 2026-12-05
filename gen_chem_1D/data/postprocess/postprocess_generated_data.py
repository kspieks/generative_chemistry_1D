import argparse
from pprint import pprint

import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem, RDLogger
from rdkit.Chem import EnumerateStereoisomers, inchi

from gen_chem_1D.data.data_classes import Postprocess
from gen_chem_1D.data.postprocess.clustering import calc_UMAP_clustering
from gen_chem_1D.data.postprocess.similarity import get_top_N_most_similar
from gen_chem_1D.data.postprocess.structural_alerts import StructuralAlertAnnotator
from gen_chem_1D.data.utils.rdkit_descriptors import calculate_molecular_descriptors
from gen_chem_1D.data.utils.smiles_utils import (
    convert_to_standard_isotope,
    remove_stereochemistry,
    standardize,
)
from gen_chem_1D.utils.parsing import read_yaml_file

lg = RDLogger.logger()
lg.setLevel(RDLogger.ERROR)


def add_G_number(df):
    """Assigns a compound ID to the generated molecules with the format of G-xxxxxxx."""
    df.insert(2, "Compound_ID", [f"G-{i:07}" for i in range(len(df))])
    return df


def postprocess_data(postprocess_data_args):
    """
    Postprocess the generated SMILES.

    Steps:
        - concatenate results from multiple generation rounds and deduplicate by InChI key
        - optionally convert non-standard isotopes to standard isotopes
        - optionally standardize (keep the parent fragment and neutralize charges)
        - optionally enumerate all stereoisomers
        - remove any generated molecules already present in the training set
        - optionally calculate RDKit physicochemical descriptors in parallel
        - optionally add G-number compound IDs
        - optionally perform UMAP projection and KMeans clustering
        - optionally compute similarity to the nearest training-set molecules
        - optionally label structural alerts

    Args:
        postprocess_data_args: dataclass storing arguments for postprocessing the generated SMILES.
    """
    # if multiple rounds of generation were performed, concatenate all files
    dfs = []
    for file_path in postprocess_data_args.input_files:
        _df = pd.read_csv(file_path)
        dfs.append(_df)
    df = pd.concat(dfs)

    # remove any duplicates
    df = df.drop_duplicates(subset="inchi_key")

    if postprocess_data_args.convert_to_standard_isotope:
        print("Converting any atoms to their standard isotopes...\n")
        df["SMILES"] = df["SMILES"].apply(convert_to_standard_isotope)

    if postprocess_data_args.neutralize:
        print("Neutralizing SMILES...\n")
        df["SMILES_original"] = df["SMILES"].copy()
        df["SMILES"] = df["SMILES"].apply(standardize)
        # recalculate InChI keys and remove any duplicates after standardizing
        df["inchi_key"] = df.SMILES.apply(lambda smi: inchi.MolToInchiKey(Chem.MolFromSmiles(smi)))
        df = df.drop_duplicates(subset="inchi_key")

    if postprocess_data_args.enumerate_stereochemistry:
        print("Enumerating all stereoisomers...\n")
        # must remove stereochemistry before RDKit can enumerate the stereocenters
        df_non_chiral = df[["SMILES"]].copy(deep=True)
        df_non_chiral["SMILES"] = df_non_chiral["SMILES"].apply(
            remove_stereochemistry, canonicalize=True
        )
        df_non_chiral = df_non_chiral.drop_duplicates(subset=["SMILES"]).reset_index(drop=True)

        # takes about 20 seconds when starting from about 20,000 non chiral smiles
        chiral_smiles = []
        for non_chiral_smi in df_non_chiral.SMILES.values:
            mol = Chem.MolFromSmiles(non_chiral_smi)
            ennumerated = EnumerateStereoisomers.EnumerateStereoisomers(mol)
            for m in list(ennumerated):
                chiral_smiles.append(Chem.MolToSmiles(m, canonical=True))

        # enumeration creates a new DataFrame, so predicted property columns are not
        # propagated to the enumerated stereoisomers and must be re-predicted
        df = pd.DataFrame(chiral_smiles, columns=["SMILES"])
        df["inchi_key"] = df.SMILES.apply(lambda smi: inchi.MolToInchiKey(Chem.MolFromSmiles(smi)))
        df = df.drop_duplicates(subset="inchi_key")

    # load training data only if a step below needs it
    df_train = None
    if postprocess_data_args.remove_training_overlap or postprocess_data_args.calc_top_N_most_similar:
        df_train = pd.read_csv(postprocess_data_args.training_data, header=None)
        df_train.columns = ["SMILES"]
        df_train["inchi_key"] = df_train.SMILES.apply(
            lambda smi: inchi.MolToInchiKey(Chem.MolFromSmiles(smi))
        )

    # remove any generated smiles that are already present in the training set
    if postprocess_data_args.remove_training_overlap:
        num_overlap = len(df[df.inchi_key.isin(df_train.inchi_key.values)])
        print(f"Removing {num_overlap} generated SMILES that are already present in the training set")
        df = df[~df.inchi_key.isin(df_train.inchi_key.values)]

    # calculate basic rdkit physicochemical descriptors
    if postprocess_data_args.calc_descriptors:
        print("Calculating RDKit physicochemical descriptors...")
        results = Parallel(n_jobs=postprocess_data_args.num_cpus, batch_size="auto")(
            delayed(calculate_molecular_descriptors)(smi) for smi in df["SMILES"].tolist()
        )
        df = pd.concat([df.reset_index(drop=True), pd.DataFrame(results)], axis=1)

    if postprocess_data_args.add_Gnum:
        print("Adding G-numbers...")
        df = add_G_number(df)

    if postprocess_data_args.add_UMAP_clustering:
        print("Performing UMAP projection and KMeans clustering...")
        df = calc_UMAP_clustering(df)

    if postprocess_data_args.calc_top_N_most_similar:
        print("Calculating similarity w.r.t. closest training molecules...")
        df = get_top_N_most_similar(
            df,
            df_train,
            top_N=postprocess_data_args.top_N,
            ncpus=postprocess_data_args.num_cpus,
        )

    # label any structural alerts
    if postprocess_data_args.label_structural_alerts:
        print("Labelling structural alerts...")
        annotator = StructuralAlertAnnotator(postprocess_data_args.alert_collection_path)
        annotator.add_rule_sets(postprocess_data_args.alert_rule_sets)
        df = annotator.label(df, n_cores=postprocess_data_args.num_cpus)

    df.to_csv(postprocess_data_args.output_file, index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Script to process the final set of generated SMILES"
    )
    parser.add_argument(
        "--yaml_file",
        required=True,
        help="Path to yaml file containing arguments for postprocessing.",
    )
    args = parser.parse_args()

    # read yaml file
    print("Using arguments...")
    yaml_dict = read_yaml_file(args.yaml_file)
    pprint(yaml_dict)
    print("\n\n")

    # clean the generated data
    postprocess_data_args = Postprocess(**yaml_dict["postprocess_data"])
    postprocess_data(postprocess_data_args)


if __name__ == "__main__":
    main()
