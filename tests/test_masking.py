"""Tests for RNN.likelihood(mask_after_eos=...) — post-EOS masking.

Run: `python tests/test_masking.py` or `pytest tests/test_masking.py`.
"""

import torch

from gen_chem_1D.gen_models.reinvent.model import RNN
from gen_chem_1D.gen_models.reinvent.tokenization import Vocabulary


def _rnn():
    voc = Vocabulary()
    voc.add_characters(["C", "N", "O"])  # -> chars ['C','N','O','EOS','GO']; EOS=3, GO=4
    torch.manual_seed(0)
    rnn = RNN(voc=voc, embedding_size=8, hidden_size=8, dropout_input=0.0, dropout_hidden=0.0)
    rnn.rnn.eval()
    return voc, rnn


# row0: C N EOS          -> first EOS at last position, no post-EOS tokens
# row1: C EOS N          -> first EOS at index 1, one post-EOS token to exclude
# row2: C N O            -> no EOS, all positions kept
BATCH = torch.tensor([[0, 1, 3], [0, 3, 1], [0, 1, 2]], dtype=torch.long)


def test_mask_is_noop_when_no_post_eos_tokens():
    """Rows whose first EOS is the last token (or which have no EOS) are unchanged by the mask."""
    _, rnn = _rnn()
    masked, _ = rnn.likelihood(BATCH, mask_after_eos=True)
    unmasked, _ = rnn.likelihood(BATCH, mask_after_eos=False)
    # row0 (EOS last) and row2 (no EOS) keep every position -> identical both ways
    assert torch.allclose(masked[0], unmasked[0], atol=1e-6)
    assert torch.allclose(masked[2], unmasked[2], atol=1e-6)


def test_mask_excludes_post_eos_and_matches_truncation():
    """A row with a post-EOS token: masked LL drops it, and equals the LL of the truncated row."""
    _, rnn = _rnn()
    masked, _ = rnn.likelihood(BATCH, mask_after_eos=True)
    unmasked, _ = rnn.likelihood(BATCH, mask_after_eos=False)
    # the post-EOS token in row1 contributes to the unmasked LL, so the two differ
    assert not torch.allclose(masked[1], unmasked[1], atol=1e-6)
    # masked LL of row1 == unmasked LL of row1 truncated to [C, EOS] (rows are independent)
    trunc = torch.tensor([[0, 3]], dtype=torch.long)
    lk_trunc, _ = rnn.likelihood(trunc, mask_after_eos=False)
    assert torch.allclose(masked[1], lk_trunc[0], atol=1e-6)


def test_default_is_masked():
    """Default (no kwarg) equals mask_after_eos=True — masking is the repo default."""
    _, rnn = _rnn()
    a, _ = rnn.likelihood(BATCH)
    b, _ = rnn.likelihood(BATCH, mask_after_eos=True)
    assert torch.allclose(a, b, atol=1e-7)
    # and it is NOT the unmasked behavior (row1 has a post-EOS token that unmasking would score)
    c, _ = rnn.likelihood(BATCH, mask_after_eos=False)
    assert not torch.allclose(a[1], c[1], atol=1e-6)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nall {len(fns)} tests passed")
