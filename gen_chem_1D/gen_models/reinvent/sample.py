#!/usr/bin/env python

import argparse
import random
from pprint import pprint

import pandas as pd
import torch
from rdkit import RDLogger

from gen_chem_1D.data.data_classes import GenerativeSample
from gen_chem_1D.data.utils.scaffold_utils import generate_optimal_scaffold_smiles
from gen_chem_1D.gen_models.reinvent.model import RNN, ScaffoldConstrainedRNN
from gen_chem_1D.gen_models.reinvent.tokenization import Vocabulary
from gen_chem_1D.gen_models.reinvent.utils import (
    get_device,
    get_valid_unique_smiles_idx,
    seq_to_smiles,
)
from gen_chem_1D.pred_models.rf_model import predict_rf
from gen_chem_1D.utils.parsing import read_yaml_file


def sample(gen_sample_args):
    """
    Samples from a generative model.

    Generates SMILES by repeatedly sampling batches until num_smiles valid and
    globally unique molecules have been collected, deduplicating by InChI key
    both within and across batches, and reports generation-efficiency statistics.

    Args:
        gen_sample_args: dataclass storing arguments for sampling from a generative model.
    """
    # silence rdkit warnings
    RDLogger.DisableLog("rdApp.*")

    # load vocabulary and initialize generator
    voc = Vocabulary(init_from_file=gen_sample_args.vocab_file)
    if gen_sample_args.scaffold_constraint:
        Agent = ScaffoldConstrainedRNN(
            voc=voc,
            embedding_size=gen_sample_args.embedding_size,
            hidden_size=gen_sample_args.hidden_size,
            dropout_input=gen_sample_args.dropout_input,
            dropout_hidden=gen_sample_args.dropout_hidden,
            temperature=gen_sample_args.temperature,
        )
        # optionally optimize the scaffold representation for autoregressive generation
        if gen_sample_args.determine_optimal_scaffold:
            print(f"Optimizing scaffold representation: {gen_sample_args.scaffold_constraint}")
            optimal_smiles, all_candidates = generate_optimal_scaffold_smiles(
                gen_sample_args.scaffold_constraint,
                max_attempts=5000,
                patience=1000,
                canonical=True,
            )
            print(f"Evaluated {len(all_candidates)} total unique representations")
            print(f"Identified {len(optimal_smiles)} optimal scaffold representation(s)")
        else:
            optimal_smiles = [gen_sample_args.scaffold_constraint]
            print(f"Using provided scaffold: {gen_sample_args.scaffold_constraint}")
    else:
        Agent = RNN(
            voc=voc,
            embedding_size=gen_sample_args.embedding_size,
            hidden_size=gen_sample_args.hidden_size,
            dropout_input=gen_sample_args.dropout_input,
            dropout_hidden=gen_sample_args.dropout_hidden,
            temperature=gen_sample_args.temperature,
        )

    # put model on device and set to evaluation mode
    print(f"Using device: {get_device()}")
    Agent.rnn.load_state_dict(
        torch.load(gen_sample_args.checkpoint_path, map_location=get_device())
    )
    Agent.rnn.eval()

    # track results and generation-efficiency counters
    final_smiles = []
    final_inchi_keys = []
    scaffold_constraints_used = []
    seen_inchi = set()  # unique InChI keys collected across all previous batches

    step = 0  # number of batches sampled
    total_generated = 0  # total sequences sampled (valid and invalid)
    total_valid = 0  # total valid SMILES
    total_dup_within_batch = 0  # valid SMILES duplicated within their own batch
    total_dup_across_batches = 0  # valid-unique SMILES already seen in an earlier batch

    print(f"\n{'=' * 70}")
    print(f"Starting generation: target = {gen_sample_args.num_smiles} valid unique SMILES")
    print(f"Each batch will sample {gen_sample_args.batch_size} generated sequences")
    print(f"{'=' * 70}\n")

    # don't need gradients for sampling
    with torch.no_grad():
        while len(final_smiles) < gen_sample_args.num_smiles:
            step += 1
            print(f"Batch {step}:")

            # sample from Agent and convert the generated sequence to smiles
            if gen_sample_args.scaffold_constraint:
                scaffold = random.choice(optimal_smiles)
                seqs, _agent_likelihood, _entropy = Agent.sample(
                    batch_size=gen_sample_args.batch_size,
                    max_length=gen_sample_args.max_len,
                    pattern=scaffold,
                )
            else:
                seqs, _agent_likelihood, _entropy = Agent.sample(
                    batch_size=gen_sample_args.batch_size, max_length=gen_sample_args.max_len
                )

            # convert the generated sequences to a list of smiles
            gen_smiles = seq_to_smiles(seqs, voc)

            # filter out any invalid and (within-batch) duplicate smiles
            v_smiles, v_inchi_key, vu_smiles, vu_inchi_key, vu_indices, ndup = (
                get_valid_unique_smiles_idx(gen_smiles)
            )

            # deduplicate the batch-unique smiles against everything seen so far
            new_global_smiles = []
            new_global_inchi = []
            batch_dup_across = 0
            for smi, inchi_key in zip(vu_smiles, vu_inchi_key):
                if inchi_key in seen_inchi:
                    batch_dup_across += 1
                    total_dup_across_batches += 1
                else:
                    seen_inchi.add(inchi_key)
                    new_global_smiles.append(smi)
                    new_global_inchi.append(inchi_key)

            # update cumulative results
            final_smiles.extend(new_global_smiles)
            final_inchi_keys.extend(new_global_inchi)
            if gen_sample_args.scaffold_constraint:
                scaffold_constraints_used.extend([scaffold] * len(new_global_smiles))

            # update totals
            total_generated += gen_sample_args.batch_size
            total_valid += len(v_smiles)
            total_dup_within_batch += ndup

            # batch statistics
            n_valid = len(v_smiles)
            n_invalid = gen_sample_args.batch_size - n_valid
            n_batch_unique = len(vu_smiles)
            n_new_unique = len(new_global_smiles)

            print("Batch statistics:")
            print(
                f"Generated {n_valid:3d} valid SMILES "
                f"i.e., {n_valid / gen_sample_args.batch_size * 100:.2f}%"
            )
            print(
                f"Generated {n_invalid:3d} invalid SMILES "
                f"i.e., {n_invalid / gen_sample_args.batch_size * 100:.2f}%"
            )
            if n_valid:
                print(f"Duplicates within batch (valid-only): {ndup} ({ndup / n_valid * 100:.2f}%)")
                print(
                    f"Duplicates from previous batches (valid-only): "
                    f"{batch_dup_across} ({batch_dup_across / n_valid * 100:.2f}%)"
                )
                print(
                    f"Generated {n_batch_unique:3d} unique SMILES "
                    f"i.e., {n_batch_unique / n_valid * 100:.2f}% of the valid SMILES "
                    f"and {n_batch_unique / gen_sample_args.batch_size * 100:.2f}% of the batch"
                )
            else:
                print("No valid SMILES in this batch")
            print(f"Generated {n_new_unique:3d} new SMILES not present in previous batches")
            print(f"Total unique (global): {len(final_smiles)} / {gen_sample_args.num_smiles}\n\n")

    print(f"{'=' * 70}")
    print("Generation complete")
    print(f"Total batches (steps):        {step}")
    print(f"Total sequences generated:    {total_generated}")
    print(
        f"Total valid SMILES:           {total_valid} ({total_valid / total_generated * 100:.2f}%)"
    )
    print(
        f"Total invalid SMILES:         {total_generated - total_valid} "
        f"({(total_generated - total_valid) / total_generated * 100:.2f}%)"
    )
    print(
        f"Total duplicated (within batch):  {total_dup_within_batch} "
        f"({total_dup_within_batch / total_generated * 100:.2f}%)"
    )
    print(
        f"Total duplicated (across batches): {total_dup_across_batches} "
        f"({total_dup_across_batches / total_generated * 100:.2f}%)"
    )
    print(
        f"Total unique SMILES:          {len(final_smiles)} "
        f"({len(final_smiles) / total_generated * 100:.2f}%)"
    )
    print(f"Avg valid per batch:          {total_valid / step:.2f}")
    print(f"Avg new unique per batch:     {len(final_smiles) / step:.2f}")
    # valid efficiency measures chemical grammar; unique efficiency measures diversity
    print(f"Valid efficiency:             {total_valid / total_generated:.4f}")
    print(f"Unique efficiency:            {len(final_smiles) / total_generated:.4f}")

    # collect results
    df = pd.DataFrame({"SMILES": final_smiles, "inchi_key": final_inchi_keys})
    if gen_sample_args.scaffold_constraint:
        df["scaffold_constraint"] = scaffold_constraints_used

    # get scores for the generated smiles
    for pred_target, sub_dict in gen_sample_args.pred_models.items():
        if sub_dict["model"] == "random_forest":
            print(f"Obtaining predictions for {pred_target}")
            preds = predict_rf(final_smiles, sub_dict["path"])
            df[f"rf_{pred_target}"] = preds
            print(f"Mean +- std: {preds.mean():.3f} +- {preds.std():.3f}\n")

    df.to_csv(gen_sample_args.output_file, index=False)


def main():
    parser = argparse.ArgumentParser(description="Script to sample from a generative model.")
    parser.add_argument(
        "--yaml_file",
        required=True,
        help="Path to yaml file containing arguments for sampling from a generative prior.",
    )
    args = parser.parse_args()

    # read yaml file
    print("Using arguments...")
    yaml_dict = read_yaml_file(args.yaml_file)
    pprint(yaml_dict)
    print("\n\n")

    # sample from the generative model
    gen_sample_args = GenerativeSample(**yaml_dict["gen_model"]["sample"])
    sample(gen_sample_args)


if __name__ == "__main__":
    main()
