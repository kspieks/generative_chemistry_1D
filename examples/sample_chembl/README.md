# Sample from the pretrained ChEMBL prior (CLI)

Draw an **unbiased** sample of molecules from the pretrained ChEMBL prior to see
what it generates out of the box. This complements
`examples/chembl_kinase_selectivity`, which *biases* this same prior toward a
multi-objective kinase-selectivity profile.

```bash
bash sample_chembl.sh          # writes generated_smiles.csv
```

`input.yml` points at the committed prior and its Br/Cl-aware vocabulary in
`pretrained_models/reinvent/chembl/` (see that directory's README for why the
vocabulary encodes Br/Cl directly rather than the original REINVENT R/L tokens).
`num_smiles` is the minimum number of valid, unique molecules to collect; `max_len` caps
the number of decoding steps (tokens) (not the SMILES string length).
