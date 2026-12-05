#!/usr/bin/env bash
# Sample molecules from the unbiased pretrained ChEMBL prior.
# Run from this directory: bash sample_chembl.sh

#enable "strict mode" and force the script to fail fast and loudly instead of silently ignoring errors
# -e (exit on error). Stops the script immediately if any command returns a non-zero exit status (indicating an error). By default, Bash ignores errors and continues running subsequent lines.
# -u (unset variables). Treats any reference to an undefined or uninitialized variable as an error, immediately stopping the script. By default, Bash silently replaces unset variables with empty strings.
# -o pipefail (pipe failure). Causes a pipeline of commands (e.g., cmd1 | cmd2) to fail if any command in the chain fails. By default, a pipeline only reports the exit status of the very last command, masking earlier failures.
set -euo pipefail

REPO_ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)

uv run python "$REPO_ROOT/gen_chem_1D/gen_models/reinvent/sample.py" --yaml_file input.yml

# postprocess the generated sample to label each molecule with RDKit descriptors
uv run python "$REPO_ROOT/gen_chem_1D/data/postprocess/postprocess_generated_data.py" --yaml_file input.yml
