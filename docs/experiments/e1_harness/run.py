"""E1 runner: train one (condition, seed) and evaluate at steps 20/50/100.

Faithful copy of train_agent's loop (reusing the repo helpers) so that
condition A_bn_std1_invfrac reproduces the committed train_agent, with
snapshots taken at the requested steps. Metric is condition-independent:
fraction of sampled unique valid molecules with predicted lipo in [1,3]
and RDKit MW in [450,550].
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

# repo root is four levels up: docs/experiments/e1_harness/run.py -> repo
REPO = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, REPO)

import variants

import gen_chem_1D.pred_models.scoring_functions as SF
from gen_chem_1D.data.data_classes import GenerativeBias
from gen_chem_1D.gen_models.reinvent.data import Experience
from gen_chem_1D.gen_models.reinvent.model import RNN
from gen_chem_1D.gen_models.reinvent.tokenization import Vocabulary
from gen_chem_1D.gen_models.reinvent.utils import (
    Variable,
    get_ss_score,
    get_unique_indices,
    get_valid_unique_smiles_idx,
    seq_to_smiles,
)
from gen_chem_1D.pred_models.features.create_features import create_features
from gen_chem_1D.pred_models.rf_model import load_rf_model
from gen_chem_1D.utils.parsing import read_yaml_file

MIN_BATCH_SIZE = 5
SNAP_STEPS = [20, 50, 100]
LIPO_LOW, LIPO_HIGH = 1.0, 3.0
MW_LOW, MW_HIGH = 450.0, 550.0


def seed_all(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_substructure(args):
    ss_frac, ss_patts = [], []
    if args.substructure_matching:
        for key, sub_dict in args.substructure_matching.items():
            if key == 'smiles':
                ss_frac.extend([float(v) for v in sub_dict.values()])
                ss_patts.extend([Chem.MolFromSmiles(s) for s in sub_dict.keys()])
            elif key == 'smarts':
                ss_frac.extend([float(v) for v in sub_dict.values()])
                ss_patts.extend([Chem.MolFromSmarts(s) for s in sub_dict.keys()])
    return np.array(ss_frac), ss_patts


def train(args, workdir, max_steps):
    os.chdir(workdir)
    voc = Vocabulary(init_from_file=args.vocab_file)
    Prior = RNN(voc=voc, embedding_size=args.embedding_size, hidden_size=args.hidden_size,
                dropout_input=args.dropout_input, dropout_hidden=args.dropout_hidden,
                temperature=args.temperature)
    Agent = RNN(voc=voc, embedding_size=args.embedding_size, hidden_size=args.hidden_size,
                dropout_input=args.dropout_input, dropout_hidden=args.dropout_hidden,
                temperature=args.temperature)
    Prior.rnn.load_state_dict(torch.load(args.prior_checkpoint_path, map_location='cpu'))
    Agent.rnn.load_state_dict(torch.load(args.agent_checkpoint_path, map_location='cpu'))
    Prior.rnn.eval(); Agent.rnn.eval()
    for p in Prior.rnn.parameters():
        p.requires_grad = False

    optimizer = torch.optim.Adam(Agent.rnn.parameters(), lr=args.init_lr)
    scoring_function = SF.Scorer(scoring_functions=args.scoring_functions)
    ss_frac, ss_patts = build_substructure(args)
    experience = Experience(voc)

    snapshots = {}
    skipped = 0
    for step in range(max_steps):
        if step < 20:
            for g in optimizer.param_groups:
                g['lr'] = (step + 1) * args.init_lr / 20.0
        else:
            for g in optimizer.param_groups:
                g['lr'] *= 0.98

        seqs, _, _ = Agent.sample(batch_size=args.batch_size, max_length=args.max_len)
        Agent.rnn.train()
        # mask_after_eos=False: reproduce this frozen experiment (run before post-EOS masking default)
        agent_likelihood, entropy = Agent.likelihood(Variable(seqs), mask_after_eos=False)
        Agent.rnn.eval()

        unique_idxs = get_unique_indices(seqs)
        seqs = seqs[unique_idxs]
        agent_likelihood = agent_likelihood[unique_idxs]
        entropy = entropy[unique_idxs]

        gen_smiles = seq_to_smiles(seqs, voc)
        v_smiles, v_inchi_key, vu_smiles, vu_inchi_key, vu_indices, ndup = get_valid_unique_smiles_idx(gen_smiles)
        seqs = seqs[vu_indices]
        agent_likelihood = agent_likelihood[vu_indices]
        entropy = entropy[vu_indices]

        if len(vu_smiles) < MIN_BATCH_SIZE:
            skipped += 1
            if (step + 1) in SNAP_STEPS:
                snapshots[step + 1] = {k: v.clone() for k, v in Agent.rnn.state_dict().items()}
            continue

        prior_likelihood, _ = Prior.likelihood(Variable(seqs), mask_after_eos=False)
        score, frac = scoring_function(vu_smiles)

        if args.substructure_matching:
            score_sub = get_ss_score(vu_smiles, ss_patts)
            score = score * (1 + np.sum(ss_frac * score_sub, axis=1))

        augmented_likelihood = prior_likelihood + args.reward_multiplier * torch.from_numpy(score).to(prior_likelihood)
        loss = torch.pow((augmented_likelihood - agent_likelihood), 2)
        loss = loss.mean()
        loss_p = - (1 / agent_likelihood).mean()
        loss += 5 * 1e3 * loss_p

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (step + 1) in SNAP_STEPS:
            snapshots[step + 1] = {k: v.clone() for k, v in Agent.rnn.state_dict().items()}

    return voc, snapshots, skipped


def evaluate(voc, state_dict, args, rf_model, eval_seed=12345, want=500, max_batches=6):
    torch.manual_seed(eval_seed)
    Agent = RNN(voc=voc, embedding_size=args.embedding_size, hidden_size=args.hidden_size,
                dropout_input=args.dropout_input, dropout_hidden=args.dropout_hidden,
                temperature=args.temperature)
    Agent.rnn.load_state_dict(state_dict)
    Agent.rnn.eval()
    smiles, keys = [], set()
    with torch.no_grad():
        for _ in range(max_batches):
            seqs, _, _ = Agent.sample(batch_size=1000, max_length=args.max_len)
            seqs = seqs[get_unique_indices(seqs)]
            gs = seq_to_smiles(seqs, voc)
            _, _, vu, vu_keys, _, _ = get_valid_unique_smiles_idx(gs)
            for s, k in zip(vu, vu_keys):
                if k not in keys:
                    keys.add(k); smiles.append(s)
            if len(smiles) >= want:
                break
    smiles = smiles[:want]
    if not smiles:
        return dict(n=0, meet_all=float('nan'), lipo_ok=float('nan'), mw_ok=float('nan'))
    import pandas as pd
    X = create_features(pd.DataFrame(smiles, columns=['SMILES']))
    lipo = rf_model.predict(X)
    mw = np.array([Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in smiles])
    lipo_ok = (lipo >= LIPO_LOW) & (lipo <= LIPO_HIGH)
    mw_ok = (mw >= MW_LOW) & (mw <= MW_HIGH)
    both = lipo_ok & mw_ok
    return dict(n=len(smiles), meet_all=float(both.mean()),
                lipo_ok=float(lipo_ok.mean()), mw_ok=float(mw_ok.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--yaml', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_steps', type=int, default=100)
    a = ap.parse_args()

    RDLogger.DisableLog('rdApp.*')
    torch.set_num_threads(2)

    SF.MultiScore.__call__ = variants.make_call(**variants.CONDITIONS[a.cond])

    seed_all(a.seed)
    ydict = read_yaml_file(a.yaml)
    args = GenerativeBias(**ydict['gen_model']['bias'])

    voc, snapshots, skipped = train(args, a.workdir, a.max_steps)

    rf_path = os.path.join(a.workdir, 'pred_models', 'rf_lipo.pkl')
    rf_model = load_rf_model(rf_path)

    rows = []
    for st in SNAP_STEPS:
        if st in snapshots:
            m = evaluate(voc, snapshots[st], args, rf_model)
            rows.append((a.cond, a.seed, st, skipped, m['n'], m['meet_all'], m['lipo_ok'], m['mw_ok']))

    with open(a.out, 'a') as f:
        for r in rows:
            f.write('\t'.join(str(x) for x in r) + '\n')


if __name__ == '__main__':
    main()
