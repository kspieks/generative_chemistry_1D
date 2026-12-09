# SureChEMBL priors (checkpoints not committed)

Two additional priors from the same source as the ChEMBL prior in `../chembl/`
(Langevin et al. 2020, *Scaffold-Constrained Molecular Generation*;
[data/DistributionLearningBenchmark](https://github.com/maxime-langevin/scaffold-constrained-generation/tree/master/data/DistributionLearningBenchmark)):

- `Prior_trained_on_surechembl.ckpt` — trained on SureChEMBL (patent chemistry).
- `Prior_sureChEMBL_randomized_test_scaffold.ckpt` — SureChEMBL with randomized
  SMILES and held-out test scaffolds (built for that paper's scaffold benchmark).

These are kept here so you can bias each prior and compare which one's agent
generates the best molecules, alongside `../chembl/Prior_ChEMBL_randomized.ckpt`.

## Why the checkpoints are not committed
Each `.ckpt` is ~16.7 MB. They are gitignored (see `.gitignore`) to keep the
repository lean. Only this README, the vocabulary, the `.gitignore`, and the
download script are committed.

## Vocabulary
All three DistributionLearningBenchmark priors share one vocabulary, so
`vocab_Br_Cl.txt` here is identical to `../chembl/vocab_Br_Cl.txt`. The checkpoints 
load with this repo's RNN using the default architecture (`embedding_size=128`, `hidden_size=512`).

## Reproduce on another device
From a fresh clone of this repository:

```bash
cd pretrained_models/reinvent/surechembl
bash download_checkpoints.sh
```

`vocab_Br_Cl.txt` is already present (committed). The script fetches the two
checkpoints, which are byte-identical to the source repository's files. Point a
sampling/biasing `input.yml` at `Prior_trained_on_surechembl.ckpt` or
`Prior_sureChEMBL_randomized_test_scaffold.ckpt` with `vocab_file` set to this
directory's `vocab_Br_Cl.txt`.
