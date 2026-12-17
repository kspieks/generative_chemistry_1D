"""E3 MASKED re-run: one (arm, seed, floor) REINVENT bias run on the Handa kinase-selectivity task.

Identical to e3_harness except the agent/prior RL likelihoods use mask_after_eos=True (post-EOS
tokens excluded). Measures whether post-EOS masking changes the E3 batch-norm-vs-fixed result.

Task (6 objectives): potent on CDK2 (pXC50 >= 7), inactive on GSK3 and EGFR (<= 6), within
lipophilicity [1,3], logS [-7,-4], and MW [450,550] windows. Absolute activity cutoffs (Handa et
al. 2023 tiers). Uses the committed scoring switch (scoring_mode/weights_mode/std_k) and the
additive substructure floor. Snapshots at steps 20/50/100, each evaluated on 1000 unique-valid
molecules; records generations needed (sampling efficiency).

--include_gpcr adds DRD2 and ADRB2 as extra anti-targets (smoke test): the two GPCRs are expected
to be trivially satisfied (high anti-rate), confirming they only dilute the primary kinase task.

nn_sim uses the repo's chiral Morgan fingerprint (gen_chem_1D/data/postprocess/similarity.py),
unlike E2's inline non-chiral fingerprint.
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
from rdkit.Chem import DataStructs, Descriptors, inchi

# repo root is four levels up: docs/experiments/e3_harness/run.py -> repo
REPO = str(Path(__file__).resolve().parents[3])
EX = f"{REPO}/examples/handa_kinase_selectivity"
sys.path.insert(0, REPO)

import gen_chem_1D.pred_models.scoring_functions as SF
from gen_chem_1D.data.postprocess.similarity import get_morgan_bit_fp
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

PRIOR_DIR = f"{REPO}/pretrained_models/reinvent/chembl"
PRIOR_CKPT = f"{PRIOR_DIR}/Prior_ChEMBL_randomized.ckpt"
VOCAB = f"{PRIOR_DIR}/vocab_Br_Cl.txt"
PM = f"{EX}/pred_models"
MIN_BATCH = 5
SNAP_STEPS = [20, 50, 100]
EVAL_SEED = 12345
WANT = 1000

POTENT_THR = 7.0      # CDK2 potent
INACTIVE_THR = 6.0    # anti-targets inactive
LIPO = (1.0, 3.0); LOGS = (-7.0, -4.0); MW = (450.0, 550.0)

# arm -> scoring aggregation config (passed straight to the repo Scorer); identical to E2
CONDS = {
    "A_bn_std1_invfrac":   dict(scoring_mode="batch_norm",    weights_mode="inverse_fraction", std_k=1.0),
    "A_bn_std1.5_invfrac": dict(scoring_mode="batch_norm",    weights_mode="inverse_fraction", std_k=1.5),
    "A_bn_std2_invfrac":   dict(scoring_mode="batch_norm",    weights_mode="inverse_fraction", std_k=2.0),
    "A_bn_std1_equal":     dict(scoring_mode="batch_norm",    weights_mode="equal",            std_k=1.0),
    "B_fixed_equal":       dict(scoring_mode="fixed",         weights_mode="equal"),
    "C_fixed_invfrac":     dict(scoring_mode="fixed",         weights_mode="inverse_fraction"),
    "T_fixed_sigmoid":     dict(scoring_mode="fixed_sigmoid", weights_mode="equal"),
}

# scale = [acceptable, worst, best]; filled from each cleaned dataset's pXC50 range.
# potent (maximize): best is high. anti-target (minimize): best is low, worst is high.
SCORING_BASE = {
    "rf_cdk2": {"model_path": f"{PM}/rf_cdk2.pkl", "scale": [7.0, 2.91, 10.00]},
    "rf_gsk3": {"model_path": f"{PM}/rf_gsk3.pkl", "scale": [6.0, 10.89, 1.30]},
    "rf_egfr": {"model_path": f"{PM}/rf_egfr.pkl", "scale": [6.0, 11.52, 1.60]},
    "rf_lipo": {"model_path": f"{PM}/rf_lipo.pkl", "scale": [1, 3, 0, 4]},
    "rf_logSolubility": {"model_path": f"{PM}/rf_logSolubility.pkl", "scale": [-7, -4, -8, 0]},
    "mw": [450, 550, 300, 700],
}
GPCR_EXTRA = {
    "rf_drd2":  {"model_path": f"{PM}/rf_drd2.pkl",  "scale": [6.0, 11.52, 2.85]},
    "rf_adrb2": {"model_path": f"{PM}/rf_adrb2.pkl", "scale": [6.0, 11.89, 2.94]},
}
# 8 substructure alerts (penalty -0.2 each) -- identical set to E2.
ALERTS = {
    "N[NH2]": -0.2,
    "[N+](=O)[O-]": -0.2,
    "C=!@CC=[O,S]": -0.2,
    "n2(-[#6]:1:[!#1]:[#6]:[#6]:[#6]:[#6]:1)c(cc(c2-[#6;X4])-[#1])-[#6;X4]": -0.2,
    "C(=C)1SC(=S)NC(=O)1": -0.2,
    "C1[O,S,N]C1": -0.2,
    "N=C=[S,O]": -0.2,
    "O=C1[#6]~[#6]C(=O)[#6]~[#6]1": -0.2,
}


def seed_all(s):
    os.environ["PYTHONHASHSEED"] = str(s); random.seed(s); np.random.seed(s); torch.manual_seed(s)


def build_ss():
    return np.array([ALERTS[s] for s in ALERTS]), [Chem.MolFromSmarts(s) for s in ALERTS]


def make_rnn():
    voc = Vocabulary(init_from_file=VOCAB)
    return voc, RNN(voc=voc, embedding_size=128, hidden_size=512, dropout_input=0, dropout_hidden=0, temperature=1.0)


def train(cond, scoring, max_steps, init_lr, warmup, reward_mult, floor, batch_size=64, max_len=140):
    voc, Prior = make_rnn(); _, Agent = make_rnn()
    sd = torch.load(PRIOR_CKPT, map_location="cpu")
    Prior.rnn.load_state_dict(sd); Agent.rnn.load_state_dict(sd)
    Prior.rnn.eval(); Agent.rnn.eval()
    for p in Prior.rnn.parameters():
        p.requires_grad = False
    opt = torch.optim.Adam(Agent.rnn.parameters(), lr=init_lr)
    scorer = SF.Scorer(scoring_functions=scoring, **CONDS[cond])
    ss_frac, ss_patts = build_ss()
    snaps, skipped = {}, 0
    for step in range(max_steps):
        if step < warmup:
            for g in opt.param_groups: g["lr"] = (step + 1) * init_lr / warmup
        else:
            for g in opt.param_groups: g["lr"] *= 0.98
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
        score = np.clip(score + np.sum(ss_frac * ss, axis=1), floor, 1.0)
        aug = prior_ll + reward_mult * torch.from_numpy(score).to(prior_ll)
        loss = torch.pow((aug - agent_ll), 2).mean()
        loss += 5 * 1e3 * (-(1 / agent_ll).mean())
        opt.zero_grad(); loss.backward(); opt.step()
        if (step + 1) in SNAP_STEPS:
            snaps[step + 1] = {k: v.clone() for k, v in Agent.rnn.state_dict().items()}
    return voc, snaps, skipped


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
        return ""


def load_refs(anti):
    """train_keys = InChIKeys of all Handa compounds used here; pot_fps = CDK2 actives (>=7) fps."""
    train_keys, pot_fps = set(), []
    names = ["cdk2", "gsk3", "egfr"] + [a.replace("rf_", "") for a in anti if a in ("rf_drd2", "rf_adrb2")]
    for name in names:
        df = pd.read_csv(f"{EX}/data/{name}_cleaned.csv")
        for s in df.SMILES:
            m = Chem.MolFromSmiles(s)
            if m:
                train_keys.add(inchi.MolToInchiKey(m))
        if name == "cdk2":
            act = df[df["cdk2"] >= POTENT_THR].SMILES
            pot_fps = [get_morgan_bit_fp(s) for s in act if Chem.MolFromSmiles(s)]
    return train_keys, pot_fps


def evaluate(voc, state_dict, rf, scoring, anti, train_keys, pot_fps, max_len=140):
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
    X = create_features(pd.DataFrame(smiles, columns=["SMILES"]))
    rf_targets = [k for k in scoring if k.startswith("rf_")]
    p = {t: rf[t].predict(X) for t in rf_targets}
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    mw = np.array([Descriptors.MolWt(m) for m in mols])
    potent = p["rf_cdk2"] >= POTENT_THR
    anti_ok = np.ones(n, dtype=bool)
    for a in anti:
        anti_ok &= p[a] <= INACTIVE_THR
    sel = potent & anti_ok
    prop = ((p["rf_lipo"] >= LIPO[0]) & (p["rf_lipo"] <= LIPO[1]) &
            (p["rf_logSolubility"] >= LOGS[0]) & (p["rf_logSolubility"] <= LOGS[1]) &
            (mw >= MW[0]) & (mw <= MW[1]))
    meet = sel & prop
    gfps = [get_morgan_bit_fp(s) for s in smiles]
    sims = []
    for i in range(n):
        if i + 1 < n:
            sims.extend(DataStructs.BulkTanimotoSimilarity(gfps[i], gfps[i + 1:]))
    int_div = 1 - (np.mean(sims) if sims else 0.0)
    scaf_div = len({murcko(m) for m in mols}) / n
    novelty = np.mean([inchi.MolToInchiKey(m) not in train_keys for m in mols])
    nn = [max(DataStructs.BulkTanimotoSimilarity(g, pot_fps)) for g in gfps] if pot_fps else [0.0]
    return dict(n=n, gens=gens, sel_rate=float(sel.mean()), meet_all=float(meet.mean()),
                sel_count=float(sel.sum()), meet_count=float(meet.sum()),
                pot_rate=float(potent.mean()), anti_rate=float(anti_ok.mean()), prop_rate=float(prop.mean()),
                int_div=float(int_div), scaf_div=float(scaf_div), novelty=float(novelty),
                nn_sim=float(np.mean(nn)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", required=True, choices=list(CONDS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="")
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--init_lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--reward_mult", type=float, default=80.0)
    ap.add_argument("--max_steps", type=int, default=100)
    ap.add_argument("--include_gpcr", action="store_true", help="add DRD2+ADRB2 anti-targets (smoke test)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    RDLogger.DisableLog("rdApp.*"); torch.set_num_threads(2)

    scoring = dict(SCORING_BASE)
    anti = ["rf_gsk3", "rf_egfr"]
    if a.include_gpcr:
        scoring.update(GPCR_EXTRA)
        anti = anti + ["rf_drd2", "rf_adrb2"]

    seed_all(a.seed)
    voc, snaps, skipped = train(a.cond, scoring, a.max_steps, a.init_lr, a.warmup, a.reward_mult, a.floor)
    rf = {k: load_rf_model(scoring[k]["model_path"]) for k in scoring if k != "mw"}
    train_keys, pot_fps = load_refs(anti)
    label = a.tag or a.cond
    cols = ["n", "gens", "sel_rate", "meet_all", "sel_count", "meet_count", "pot_rate",
            "anti_rate", "prop_rate", "int_div", "scaf_div", "novelty", "nn_sim"]
    with open(a.out, "a") as f:
        for st in SNAP_STEPS:
            if st not in snaps: continue
            m = evaluate(voc, snaps[st], rf, scoring, anti, train_keys, pot_fps)
            row = [label, a.seed, st, skipped, round(a.floor, 2)] + [m.get(c, "") for c in cols]
            f.write("\t".join(str(x) for x in row) + "\n")


if __name__ == "__main__":
    main()
