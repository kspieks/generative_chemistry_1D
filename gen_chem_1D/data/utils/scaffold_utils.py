"""
Utilities for choosing a good SMILES representation of a scaffold for
constrained molecular generation.

A scaffold carries one or more ``*`` attachment points. Because an autoregressive
model (the REINVENT RNN) generates tokens left to right, the position of each
``*`` sets how much of the fixed scaffold the model has seen before it must emit
a decoration there. Placing attachment points as late as possible in the token
sequence maximizes that context, so we enumerate randomized SMILES of the same
scaffold and keep the representation(s) whose ``*`` tokens sit closest to the end.
"""

from rdkit import Chem

from gen_chem_1D.gen_models.reinvent.tokenization import RegexTokenizer

# build the tokenizer once; it only compiles a regex and is reused for every score
_TOKENIZER = RegexTokenizer()


def score_smiles_scaffold(scaffold_smiles):
    """
    Score a scaffold SMILES by how late its ``*`` attachment points appear in the
    model's token sequence. The score is the summed token-distance from each ``*``
    to the end of the sequence:

        score = sum(num_tokens - 1 - token_index) over every ``*`` token

    Lower is better: a smaller score means attachment points appear later, leaving
    more scaffold context before the model must generate a decoration. Distance is
    measured in tokens (what the RNN consumes) using the same RegexTokenizer the
    model uses, not in characters.

    Args:
        scaffold_smiles (str): scaffold SMILES with one or more ``*`` attachment
            points, e.g., C1(=O)N(CCN1*)*.

    Returns:
        int: attachment score; lower values indicate better positioning.
    """
    tokens = _TOKENIZER.tokenize(scaffold_smiles)
    star_indices = [i for i, token in enumerate(tokens) if token == "*"]
    if not star_indices:
        raise ValueError(
            f"The scaffold {scaffold_smiles} must contain at least one '*' attachment point"
        )

    num_tokens = len(tokens)
    return sum(num_tokens - 1 - i for i in star_indices)


def generate_optimal_scaffold_smiles(
    scaffold_smiles,
    max_attempts=5000,
    patience=1000,
    canonical=True,
):
    """
    Given a scaffold with one or more ``*`` attachment points, find the SMILES
    representation(s) best suited to constrained autoregressive generation.

    The process:
        1. Enumerate randomized SMILES representations of the scaffold.
        2. Score each unique representation with ``score_smiles_scaffold``.
        3. Stop early if no new unique SMILES appear after ``patience`` attempts.
        4. Return every representation with the minimum (best) score.

    Args:
        scaffold_smiles (str): scaffold SMILES with ``*`` generation point(s).
        max_attempts (int): maximum number of random SMILES generations.
        patience (int): stop if no new SMILES appear after this many attempts.
        canonical (bool): passed through to RDKit's randomized SMILES generation.

    Returns:
        optimal_smiles (list[str]): all unique SMILES with the minimum score.
        all_candidates (dict[str, int]): every unique SMILES seen and its score.
    """
    mol = Chem.MolFromSmiles(scaffold_smiles)
    if mol is None:
        raise ValueError(
            f"Scaffold SMILES was invalid and failed to generate an RDKit molecule: {scaffold_smiles}"
        )

    all_candidates = {}
    no_new_counter = 0
    for _ in range(max_attempts):
        random_smiles = Chem.MolToSmiles(mol, doRandom=True, canonical=canonical)
        if random_smiles in all_candidates:
            no_new_counter += 1
        else:
            all_candidates[random_smiles] = score_smiles_scaffold(random_smiles)
            no_new_counter = 0
        if no_new_counter >= patience:
            break

    min_score = min(all_candidates.values())
    optimal_smiles = [s for s, score in all_candidates.items() if score == min_score]

    return optimal_smiles, all_candidates
