#!/usr/bin/env python
import os

import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors

from gen_chem_1D.pred_models.features.create_features import create_features
from gen_chem_1D.pred_models.rf_model import load_rf_model


CALC_PROPS = ['mw', 'tpsa', 'logp', 'hbd', 'hba', 'rotb', 'fracsp3', 'coo_counts', 'num_aromatic_rings']


class ConvertScore():
    """Class for converting a predicted or calculated value to a score bounded by 0 to 1"""
    def __init__(self, scale_params=[]):
        if len(scale_params) not in (1, 3, 4):
            raise ValueError(
                f'Expected 1, 3, or 4 scale values, but got {len(scale_params)}: {scale_params}. '
                '1 = [acceptable] (already in 0 to 1); '
                '3 = [acceptable, worst, best]; '
                '4 = [acceptable low, acceptable high, min, max].'
            )
        self.scale_params = scale_params

        # already in range 0, 1
        if len(self.scale_params) == 1:
            self.acc = self.scale_params[0]

        # acceptable value, worst, best
        elif len(self.scale_params) == 3:
            self.b = self.scale_params[2]
            self.w = self.scale_params[1]
            self.acc = (self.scale_params[0] - self.w)/ (self.b - self.w)
        
        # acceptable low, acceptable high, min value, max value
        elif len(self.scale_params) == 4:
            self.b = (self.scale_params[0] + self.scale_params[1]) / 2
            self.w = max(abs(self.scale_params[2] - self.b), abs(self.scale_params[3] - self.b))
            self.acc = 1.0 - abs(self.b - self.scale_params[0]) / self.w

    def convert_values_to_scores(self, values):
        # already in range 0, 1
        if len(self.scale_params) == 1:
            return values
    
        # acceptable value, worst, best
        elif len(self.scale_params) == 3:
            return (values - self.w) / (self.b - self.w)
        
        # acceptable low, acceptable high, min value, max value
        elif len(self.scale_params) == 4:
            return 1.0 - np.abs(self.b - values) / self.w
        
    def __call__(self, smiles_list):
        """Make predictions for a given list of SMILES"""
        values = self.predict(smiles_list)

        return self.convert_values_to_scores(values)

    def predict(self, smiles_list):
        pass


class CalcProp(ConvertScore):
    """Scores structures based on calculated properties from RDKit."""
    def __init__(self, name, scale):
        super().__init__(scale_params=scale)
        
        name = name.lower()
        if name == 'mw':
            self.func = Descriptors.MolWt
        elif name == 'tpsa':
            self.func = Descriptors.TPSA
        elif name == 'logp':
            self.func = Descriptors.MolLogP
        elif name == 'hbd':
            self.func = Descriptors.NumHDonors
        elif name == 'hba':
            self.func = Descriptors.NumHAcceptors
        elif name == 'rotb':
            self.func = Descriptors.NumRotatableBonds
        elif name == 'fracsp3':
            self.func = Descriptors.FractionCSP3
        elif name == 'coo_counts':
            self.func = Chem.Fragments.fr_COO
        elif name == 'num_aromatic_rings':
            def is_ring_aromatic(mol, bond_ring):
                """
                Helper function for identifying if a bond is aromatic.

                Args:
                    mol: RDKit molecule.
                    bond_ring: RDKit bond from a ring.

                Returns:
                    True if the bond is in an aromatic ring. False otherwise.
                """
                for idx in bond_ring:
                    if not mol.GetBondWithIdx(idx).GetIsAromatic():
                        return False
                return True

            def get_num_aromatic_rings(mol):
                num_aromatic_rings = 0
                for ring_bonds in mol.GetRingInfo().BondRings():
                    num_aromatic_rings += is_ring_aromatic(mol, ring_bonds)
                return num_aromatic_rings
            
            self.func = get_num_aromatic_rings

    def predict(self, smiles_list):
        out = np.zeros(len(smiles_list))
        for i, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            out[i] = self.func(mol)

        return out


class RFPredictor(ConvertScore):
    def __init__(self, model_path, scale=[0.5, 0., 1.]):
        super().__init__(scale_params=scale)
        self.model_path = model_path
        # load the model once here, as in Olivecrona's activity_model and Reinvent 3.2's
        # PredictivePropertyComponent, so scoring every step of agent training does not
        # re-read the pickle from disk
        self.model = load_rf_model(model_path)

    def predict(self, smiles_list):
        df = pd.DataFrame(smiles_list, columns=['SMILES'])
        X = create_features(df)
        return self.model.predict(X)


class MultiScore():
    """Combines several objective scorers into one reward per molecule.

    Each scorer (a CalcProp RDKit property or an RFPredictor prediction) maps a
    molecule to a raw value and then to a [0, 1] score using a ConvertScore scale.
    See pred_models/README.md for the scale forms, the batch normalization, and the
    weighting. In brief, __call__ does, for a batch of SMILES:

      1. Stack the per-objective scores and clip to [0, 1].
      2. frac[j] = fraction of the batch whose objective j score exceeds its
         acceptable value (used only for the weights and for reporting).
      3. weights proportional to 1 / frac, so the objective that is hardest in
         this batch gets the most weight (frac floored at 0.001).
      4. Batch-normalize each objective to [mean - std, mean + std] -> [0, 1],
         so the scores are relative to the current batch, not absolute.
      5. Weighted sum across objectives.
      6. Min-max rescale the summed score across the batch to [0, 1].

    Steps 4 and 6 make the reward non-stationary: a molecule's reward depends on
    the other molecules in the batch. Substructure penalties are applied later, in
    train_agent, not here.
    """
    def __init__(self, scoring_functions):
        scorers=[]
        names = []
        for sf, params in scoring_functions.items():
            if sf.lower() in CALC_PROPS:
                scorers.append(CalcProp(name=sf, scale=params))
            elif sf.split('_')[0] == 'rf':
                scorers.append(RFPredictor(**params))
            else:
                raise ValueError(
                    f"Unsupported scoring function '{sf}'. Supported: {CALC_PROPS} "
                    "and names starting with 'rf_'."
                )
            names.append(sf)

        self.scorers = scorers
        self.names = names
        self.acclist = [sc.acc for sc in self.scorers]

    def __call__(self, smiles_list):
        """Get total score for each SMILES and fraction of SMILES above acceptable threshold"""
        scores = np.vstack([s(smiles_list) for s in self.scorers]).T

        # clip: negative values are set to 0; >1 set to 1
        scores = np.clip(scores, 0, 1)

        # frac of smiles above acceptable threshold
        frac = np.sum(scores > self.acclist, axis=0) / len(scores)

        # weighted by inverse of frac
        frac2 = np.array([f if f>0 else 0.001 for f in frac])
        weights = 1 / frac2 / np.sum(1 / frac2)

        # norm each objective individually, st 0,1 are at 1 std from mean
        std_tmp = np.std(scores, axis=0)
        mean_tmp = np.mean(scores, axis=0)
        mint = mean_tmp - std_tmp
        maxt = mean_tmp + std_tmp
        scores = (scores - mint) / (maxt - mint)
        scores = np.clip(scores, 0, 1)

        # scalarize scores for each compound
        scalar_scores = np.sum(scores * weights, axis=1)

        # rescale scores st the min value is 0, max value is 1
        scalar_scores = (scalar_scores - np.min(scalar_scores)) / (np.max(scalar_scores) - np.min(scalar_scores))

        #return np.sum(scores*weights, axis=1), frac
        # float32 like the network and like the scorers of the REINVENT packages
        return scalar_scores.astype(np.float32), frac


class Scorer():
    def __init__(self, scoring_functions=None):
        self.scoring_functions = MultiScore(scoring_functions)
        self.names = self.scoring_functions.names

    def __call__(self, smiles_list):
        """Get total weighted score for each smiles"""
        scores, frac = self.scoring_functions(smiles_list)
        return scores, frac
