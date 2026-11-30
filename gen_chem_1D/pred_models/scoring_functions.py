#!/usr/bin/env python
import os

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors

from gen_chem_1D.pred_models.features.create_features import create_features
from gen_chem_1D.pred_models.rf_model import load_rf_model

CALC_PROPS = [
    "mw",
    "tpsa",
    "logp",
    "hbd",
    "hba",
    "rotb",
    "fracsp3",
    "coo_counts",
    "num_aromatic_rings",
]


class ConvertScore:
    """Class for converting a predicted or calculated value to a score bounded by 0 to 1"""

    def __init__(self, scale_params=[]):
        if len(scale_params) not in (1, 3, 4):
            raise ValueError(
                f"Expected 1, 3, or 4 scale values, but got {len(scale_params)}: {scale_params}. "
                "1 = [acceptable] (already in 0 to 1); "
                "3 = [acceptable, worst, best]; "
                "4 = [acceptable low, acceptable high, min, max]."
            )
        self.scale_params = scale_params

        # already in range 0, 1
        if len(self.scale_params) == 1:
            self.acc = self.scale_params[0]

        # acceptable value, worst, best
        elif len(self.scale_params) == 3:
            self.b = self.scale_params[2]
            self.w = self.scale_params[1]
            self.acc = (self.scale_params[0] - self.w) / (self.b - self.w)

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

    def __call__(self, smiles_list, features=None):
        """Make predictions for a given list of SMILES.

        features: optional precomputed feature matrix. MultiScore computes it once per batch
        and shares it across all RF models so molecules are featurized once, not once per model.
        """
        values = self.predict(smiles_list, features=features)

        return self.convert_values_to_scores(values)

    def predict(self, smiles_list, features=None):
        pass


class CalcProp(ConvertScore):
    """Scores structures based on calculated properties from RDKit."""

    def __init__(self, name, scale):
        super().__init__(scale_params=scale)

        name = name.lower()
        if name == "mw":
            self.func = Descriptors.MolWt
        elif name == "tpsa":
            self.func = Descriptors.TPSA
        elif name == "logp":
            self.func = Descriptors.MolLogP
        elif name == "hbd":
            self.func = Descriptors.NumHDonors
        elif name == "hba":
            self.func = Descriptors.NumHAcceptors
        elif name == "rotb":
            self.func = Descriptors.NumRotatableBonds
        elif name == "fracsp3":
            self.func = Descriptors.FractionCSP3
        elif name == "coo_counts":
            self.func = Chem.Fragments.fr_COO
        elif name == "num_aromatic_rings":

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

    def predict(self, smiles_list, features=None):
        # features are ignored here: RDKit properties are computed directly from the SMILES
        out = np.zeros(len(smiles_list))
        for i, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            out[i] = self.func(mol)

        return out


class RFPredictor(ConvertScore):
    def __init__(self, model_path, scale=[0.5, 0.0, 1.0]):
        super().__init__(scale_params=scale)
        self.model_path = model_path
        # load the model once here, as in Olivecrona's activity_model and Reinvent 3.2's
        # PredictivePropertyComponent, so scoring every step of agent training does not
        # re-read the pickle from disk
        self.model = load_rf_model(model_path)

    def predict(self, smiles_list, features=None):
        # reuse MultiScore's shared features when provided, else featurize here (e.g. the
        # one-off sample.py path); avoids re-featurizing the same molecules once per RF model
        if features is None:
            features = create_features(pd.DataFrame(smiles_list, columns=["SMILES"]))
        return self.model.predict(features)


class MultiScore:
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

    def __init__(
        self,
        scoring_functions,
        scoring_mode="batch_norm",
        weights_mode="inverse_fraction",
        std_k=1.0,
        sigmoid_k=10.0,
    ):
        scorers = []
        names = []
        for sf, params in scoring_functions.items():
            if sf.lower() in CALC_PROPS:
                scorers.append(CalcProp(name=sf, scale=params))
            elif sf.split("_")[0] == "rf":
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

        # aggregation configuration (defaults reproduce the historical behavior exactly)
        if scoring_mode not in ("batch_norm", "fixed", "fixed_sigmoid"):
            raise ValueError(
                f"scoring_mode must be 'batch_norm', 'fixed', or 'fixed_sigmoid', got {scoring_mode!r}"
            )
        if weights_mode not in ("inverse_fraction", "equal"):
            raise ValueError(
                f"weights_mode must be 'inverse_fraction' or 'equal', got {weights_mode!r}"
            )
        if scoring_mode != "batch_norm" and std_k != 1.0:
            import warnings

            warnings.warn(
                f"std_k={std_k} is ignored when scoring_mode={scoring_mode!r} "
                "(std_k only affects 'batch_norm')."
            )
        self.scoring_mode = scoring_mode
        self.weights_mode = weights_mode
        self.std_k = std_k
        self.sigmoid_k = sigmoid_k

    def __call__(self, smiles_list):
        """Combine the per-objective [0,1] scores into one reward per molecule.

        scoring_mode:
          'batch_norm'    re-center each objective on the batch mean +/- std_k*std, then
                          min-max rescale the weighted sum across the batch. Non-stationary
                          (a molecule's reward depends on the rest of the batch); amplifies
                          within-batch contrast. This is the historical default.
          'fixed'         weighted sum of the clipped per-objective scores. Stationary.
          'fixed_sigmoid' like 'fixed' but each objective is first sharpened by a logistic
                          around 0.5 (sigmoid_k steepness). An approximation of REINVENT-style
                          per-component transforms; NOT identical to REINVENT 4.
        weights_mode: 'inverse_fraction' (upweight the objective fewest molecules satisfy) or 'equal'.
        """
        # featurize once per batch and share across all RF models (CalcProp ignores it),
        # instead of each RFPredictor re-featurizing the same molecules
        features = None
        if any(isinstance(s, RFPredictor) for s in self.scorers):
            features = create_features(pd.DataFrame(smiles_list, columns=["SMILES"]))
        scores = np.vstack([s(smiles_list, features=features) for s in self.scorers]).T
        # clip scores to [0, 1]
        scores = np.clip(scores, 0, 1)

        # frac of smiles above acceptable threshold (reported, and used for inverse-fraction weights)
        frac = np.sum(scores > self.acclist, axis=0) / len(scores)

        # Per-objective weights (one weight per objective, summing to 1).
        if self.weights_mode == "inverse_fraction":
            # weighted by inverse of frac
            # Upweight the objective that the fewest molecules currently satisfy:
            # small frac -> large weight, so the hardest objective pulls hardest.
            # Floor frac at 0.001 so a objective no molecule satisfies does not divide by zero.
            # Normalize to sum to 1.
            frac2 = np.array([f if f > 0 else 0.001 for f in frac])
            weights = 1 / frac2 / np.sum(1 / frac2)
        else:  # equal: every objective weighted the same (1 / number_of_objectives)
            weights = np.ones(scores.shape[1]) / scores.shape[1]

        if self.scoring_mode == "batch_norm":
            # norm each objective individually, st 0,1 are at 1 std from mean (default behavior)
            # Rescale each objective RELATIVE TO THIS BATCH, not to an absolute target:
            # map the window [mean - std_k*std, mean + std_k*std] onto [0,1].
            # A molecule's score becomes its rank within the batch, which sharpens the gradient between better/worse peers.
            std_tmp = np.std(scores, axis=0)
            mean_tmp = np.mean(scores, axis=0)
            mint = mean_tmp - self.std_k * std_tmp
            maxt = mean_tmp + self.std_k * std_tmp
            spread = maxt - mint
            # A constant objective (every molecule identical) has zero spread -> dividing would be NaN;
            # divide by 1 instead and set that objective to a neutral 0.5 for all molecules.
            constant = spread == 0
            scores = (scores - mint) / np.where(constant, 1.0, spread)
            scores[:, constant] = 0.5
            scores = np.clip(scores, 0, 1)
        elif self.scoring_mode == "fixed_sigmoid":
            # Sharpen each [0,1] score with a logistic centered at 0.5 (larger sigmoid_k = steeper):
            # pushes scores toward 0/1, approximating REINVENT's per-component transforms. 'fixed'
            # (no branch here) leaves the raw clipped scores untouched.
            scores = 1.0 / (1.0 + np.exp(-self.sigmoid_k * (scores - 0.5)))

        # Combine objectives into one reward per molecule: weighted sum across objectives.
        scalar_scores = np.sum(scores * weights, axis=1)

        if self.scoring_mode == "batch_norm":
            # Final batch rescale so the best molecule in the batch -> 1 and the worst -> 0, which
            # amplifies the contrast the policy learns from. ('fixed'/'fixed_sigmoid' skip this, so
            # their scores stay absolute.) An all-equal batch has zero range -> set everyone to 0.5.
            rng = np.max(scalar_scores) - np.min(scalar_scores)
            if rng == 0:
                scalar_scores = np.full_like(scalar_scores, 0.5)
            else:
                scalar_scores = (scalar_scores - np.min(scalar_scores)) / rng

        # float32 like the network and like the scorers of the REINVENT packages
        return scalar_scores.astype(np.float32), frac


class Scorer:
    def __init__(
        self,
        scoring_functions=None,
        scoring_mode="batch_norm",
        weights_mode="inverse_fraction",
        std_k=1.0,
        sigmoid_k=10.0,
    ):
        self.scoring_functions = MultiScore(
            scoring_functions,
            scoring_mode=scoring_mode,
            weights_mode=weights_mode,
            std_k=std_k,
            sigmoid_k=sigmoid_k,
        )
        self.names = self.scoring_functions.names

    def __call__(self, smiles_list):
        """Get total weighted score for each smiles"""
        scores, frac = self.scoring_functions(smiles_list)
        return scores, frac
