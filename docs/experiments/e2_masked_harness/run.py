"""E2 MASKED re-run: one (arm, seed, floor) REINVENT bias run on the ChEMBL kinase selectivity task.

Identical to e2_harness except the agent/prior RL likelihoods use mask_after_eos=True (post-EOS
tokens excluded). Measures whether post-EOS masking changes the E2 batch-norm-vs-fixed result.

Uses the repo's committed scoring switch (scoring_mode/weights_mode/std_k) directly -- no
monkeypatch. Substructure penalty is additive with a configurable floor (the committed fix).
Snapshots at steps 20/50/100, each evaluated on 1000 unique-valid molecules, and records the
number of generations needed to collect those 1000 (sampling efficiency).
"""
import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors, inchi

# repo root is four levels up: docs/experiments/e2_harness/run.py -> repo
REPO = str(Path(__file__).resolve().parents[3])
EX = f'{REPO}/examples/chembl_kinase_selectivity'
sys.path.insert(0, REPO)

import gen_chem_1D.pred_models.scoring_functions as SF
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

PRIOR_DIR = f'{REPO}/pretrained_models/reinvent/chembl'
PRIOR_CKPT = f'{PRIOR_DIR}/Prior_ChEMBL_randomized.ckpt'
VOCAB = f'{PRIOR_DIR}/vocab_Br_Cl.txt'
PM = f'{EX}/pred_models'
MIN_BATCH = 5
SNAP_STEPS = [20, 50, 100]
EVAL_SEED = 12345
WANT = 1000

# arm -> scoring aggregation config (passed straight to the repo Scorer)
CONDS = {
    'A_bn_std1_invfrac':   dict(scoring_mode='batch_norm',    weights_mode='inverse_fraction', std_k=1.0),
    'A_bn_std1.5_invfrac': dict(scoring_mode='batch_norm',    weights_mode='inverse_fraction', std_k=1.5),
    'A_bn_std2_invfrac':   dict(scoring_mode='batch_norm',    weights_mode='inverse_fraction', std_k=2.0),
    'A_bn_std1_equal':     dict(scoring_mode='batch_norm',    weights_mode='equal',            std_k=1.0),
    'B_fixed_equal':       dict(scoring_mode='fixed',         weights_mode='equal'),
    'C_fixed_invfrac':     dict(scoring_mode='fixed',         weights_mode='inverse_fraction'),
    'T_fixed_sigmoid':     dict(scoring_mode='fixed_sigmoid', weights_mode='equal'),
}

SCORING = {
    'rf_vegfr2': {'model_path': f'{PM}/rf_vegfr2.pkl', 'scale': [7.0, 4.26, 9.70]},
    'rf_flt3':   {'model_path': f'{PM}/rf_flt3.pkl',   'scale': [6.5, 10.0, 4.0]},
    'rf_fgfr1':  {'model_path': f'{PM}/rf_fgfr1.pkl',  'scale': [6.5, 10.0, 4.05]},
    'rf_csf1r':  {'model_path': f'{PM}/rf_csf1r.pkl',  'scale': [6.5, 9.70, 4.24]},
    'rf_lipo':   {'model_path': f'{PM}/rf_lipo.pkl',   'scale': [1, 3, 0, 4]},
    'rf_logSolubility': {'model_path': f'{PM}/rf_logSolubility.pkl', 'scale': [-7, -4, -8, 0]},
    'mw': [450, 550, 300, 700],
}
# 8 substructure alerts (penalty -0.2 each). 5 original + 3 literature-common reactive groups.
ALERTS = {
    'N[NH2]': -0.2,                                        # hydrazine (Brenk 2008)
    '[N+](=O)[O-]': -0.2,                                  # nitro (Kazius 2005)
    'C=!@CC=[O,S]': -0.2,                                  # Michael acceptor (Brenk 2008)
    'n2(-[#6]:1:[!#1]:[#6]:[#6]:[#6]:[#6]:1)c(cc(c2-[#6;X4])-[#1])-[#6;X4]': -0.2,  # pyrrole PAINS (Baell 2010)
    'C(=C)1SC(=S)NC(=O)1': -0.2,                           # rhodanine PAINS (Baell 2010)
    'C1[O,S,N]C1': -0.2,                                   # epoxide/aziridine (Brenk 2008, Glaxo)
    'N=C=[S,O]': -0.2,                                     # isocyanate/isothiocyanate (Brenk 2008, Glaxo)
    'O=C1[#6]~[#6]C(=O)[#6]~[#6]1': -0.2,                  # quinone (Glaxo hard filter)
}
POTENT_VEGFR2 = 7.0
INACTIVE_ANTI = 6.5
LIPO = (1.0, 3.0); LOGS = (-7.0, -4.0); MW = (450.0, 550.0)
FPGEN = AllChem.GetMorganGenerator(radius=3, fpSize=2048)


def seed_all(s):
    os.environ['PYTHONHASHSEED'] = str(s); random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_ss():
    return np.array([ALERTS[s] for s in ALERTS]), [Chem.MolFromSmarts(s) for s in ALERTS]


def make_rnn():
    voc = Vocabulary(init_from_file=VOCAB)
    return voc, RNN(voc=voc, embedding_size=128, hidden_size=512, dropout_input=0, dropout_hidden=0, temperature=1.0)


def train(cond, max_steps, init_lr, warmup, reward_mult, floor, batch_size=64, max_len=140):
    voc, Prior = make_rnn(); _, Agent = make_rnn()
    sd = torch.load(PRIOR_CKPT, map_location='cpu')
    Prior.rnn.load_state_dict(sd); Agent.rnn.load_state_dict(sd)
    Prior.rnn.eval(); Agent.rnn.eval()
    for p in Prior.rnn.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(Agent.rnn.parameters(), lr=init_lr)
    scorer = SF.Scorer(scoring_functions=SCORING, **CONDS[cond])  # committed config switch
    ss_frac, ss_patts = build_ss()
    snaps, skipped = {}, 0
    for step in range(max_steps):
        if step < warmup:
            for g in opt.param_groups: g['lr'] = (step + 1) * init_lr / warmup
        else:
            for g in opt.param_groups: g['lr'] *= 0.98
        seqs, _, _ = Agent.sample(batch_size=batch_size, max_length=max_len)
        Agent.rnn.train(); agent_ll, _ = Agent.likelihood(Variable(seqs), mask_after_eos=True); Agent.rnn.eval()
        ui = get_unique_indices(seqs); seqs = seqs[ui]; agent_ll = agent_ll[ui]
        gen = seq_to_smiles(seqs, voc)
        _, _, vu, vu_keys, vu_idx, _ = get_valid_unique_smiles_idx(gen)
        seqs = seqs[vu_idx]; agent_ll = agent_ll[vu_idx]
        if len(vu) < MIN_BATCH:
            skipped += 1
            if (step + 1) in SNAP_STEPS:
                snaps[step + 1] = {k: v.clone() for k, v in Agent.rnn.state_dict().items()}
            continue
        prior_ll, _ = Prior.likelihood(Variable(seqs), mask_after_eos=True)
        score, _ = scorer(vu)
        ss = get_ss_score(vu, ss_patts)
        # additive, clamped to [floor, 1] (matches the committed train_agent fix)
        score = np.clip(score + np.sum(ss_frac * ss, axis=1), floor, 1.0)
        aug = prior_ll + reward_mult * torch.from_numpy(score).to(prior_ll)
        loss = torch.pow((aug - agent_ll), 2).mean()
        loss += 5 * 1e3 * (-(1 / agent_ll).mean())
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) in SNAP_STEPS:
            snaps[step + 1] = {k: v.clone() for k, v in Agent.rnn.state_dict().items()}
    return voc, snaps, skipped


def fp(smi):
    m = Chem.MolFromSmiles(smi)
    return FPGEN.GetFingerprint(m) if m else None


def murcko(mol):
    rw = Chem.RWMol(mol); changed = True
    while changed:
        changed = False
        for a in rw.GetAtoms():
            if a.GetDegree() == 1 and not a.IsInRing():
                rw.RemoveAtom(a.GetIdx()); changed = True; break
    try:
        return Chem.MolToSmiles(rw.GetMol())
    except Exception:
        return ''


def load_refs():
    train_keys, veg_fps = set(), []
    for t in ['vegfr2', 'flt3', 'fgfr1', 'csf1r']:
        df = pd.read_csv(f'{EX}/data/{t}_cleaned.csv')
        for s in df.SMILES:
            m = Chem.MolFromSmiles(s)
            if m: train_keys.add(inchi.MolToInchiKey(m))
        if t == 'vegfr2':
            veg_fps = [fp(s) for s in df.SMILES if fp(s) is not None]
    return train_keys, veg_fps


def evaluate(voc, state_dict, rf, train_keys, veg_fps, max_len=140):
    torch.manual_seed(EVAL_SEED)
    _, Agent = make_rnn(); Agent.rnn.load_state_dict(state_dict); Agent.rnn.eval()
    smiles, keys, gens = [], set(), 0
    with torch.no_grad():
        for _ in range(8):
            seqs, _, _ = Agent.sample(batch_size=1000, max_length=max_len)
            seqs = seqs[get_unique_indices(seqs)]
            gen = seq_to_smiles(seqs, voc); gens += len(gen)
            _, _, vu, vu_keys, _, _ = get_valid_unique_smiles_idx(gen)
            for s, k in zip(vu, vu_keys):
                if k not in keys: keys.add(k); smiles.append(s)
            if len(smiles) >= WANT: break
    smiles = smiles[:WANT]; n = len(smiles)
    if n == 0:
        return dict(n=0, gens=gens)
    X = create_features(pd.DataFrame(smiles, columns=['SMILES']))
    p = {t: rf[t].predict(X) for t in ['rf_vegfr2', 'rf_flt3', 'rf_fgfr1', 'rf_csf1r']}
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    lipo = rf['rf_lipo'].predict(X); logs = rf['rf_logSolubility'].predict(X)
    veg = p['rf_vegfr2'] >= POTENT_VEGFR2
    anti = (p['rf_flt3'] <= INACTIVE_ANTI) & (p['rf_fgfr1'] <= INACTIVE_ANTI) & (p['rf_csf1r'] <= INACTIVE_ANTI)
    sel = veg & anti
    prop = (lipo >= LIPO[0]) & (lipo <= LIPO[1]) & (logs >= LOGS[0]) & (logs <= LOGS[1]) & (mw >= MW[0]) & (mw <= MW[1])
    meet = sel & prop
    gfps = [fp(s) for s in smiles]
    sims = []
    for i in range(n):
        if gfps[i] is None: continue
        if i + 1 < n:
            sims.extend(DataStructs.BulkTanimotoSimilarity(gfps[i], gfps[i + 1:]))
    int_div = 1 - (np.mean(sims) if sims else 0.0)
    scaf_div = len({murcko(m) for m in mols}) / n
    novelty = np.mean([inchi.MolToInchiKey(m) not in train_keys for m in mols])
    nn = [max(DataStructs.BulkTanimotoSimilarity(g, veg_fps)) for g in gfps if g is not None]
    return dict(n=n, gens=gens, sel_rate=float(sel.mean()), meet_all=float(meet.mean()),
                sel_count=float(sel.sum()), meet_count=float(meet.sum()), veg_rate=float(veg.mean()),
                anti_rate=float(anti.mean()), prop_rate=float(prop.mean()), int_div=float(int_div),
                scaf_div=float(scaf_div), novelty=float(novelty), nn_sim=float(np.mean(nn)) if nn else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cond', required=True, choices=list(CONDS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--tag', default='')
    ap.add_argument('--floor', type=float, default=0.0)
    ap.add_argument('--init_lr', type=float, default=5e-4)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--reward_mult', type=float, default=80.0)
    ap.add_argument('--max_steps', type=int, default=100)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    RDLogger.DisableLog('rdApp.*'); torch.set_num_threads(2)
    seed_all(a.seed)
    voc, snaps, skipped = train(a.cond, a.max_steps, a.init_lr, a.warmup, a.reward_mult, a.floor)
    rf = {k: load_rf_model(SCORING[k]['model_path']) for k in SCORING if k != 'mw'}
    train_keys, veg_fps = load_refs()
    label = a.tag or a.cond
    cols = ['n', 'gens', 'sel_rate', 'meet_all', 'sel_count', 'meet_count', 'veg_rate',
            'anti_rate', 'prop_rate', 'int_div', 'scaf_div', 'novelty', 'nn_sim']
    with open(a.out, 'a') as f:
        for st in SNAP_STEPS:
            if st not in snaps: continue
            m = evaluate(voc, snaps[st], rf, train_keys, veg_fps)
            row = [label, a.seed, st, skipped, round(a.floor, 2)] + [m.get(c, '') for c in cols]
            f.write('\t'.join(str(x) for x in row) + '\n')


if __name__ == '__main__':
    main()
