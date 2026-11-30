"""
Structural alert annotation for generated molecules.

This file modifies code originally from Pat Walters' rd_filters package, and the
companion alert_collection.csv is taken directly from that repository:
https://github.com/PatWalters/rd_filters
(alert_collection.csv: https://github.com/PatWalters/rd_filters/blob/master/rd_filters/data/alert_collection.csv)

Available rule sets and their alert counts:
    BMS            180
    Dundee         105
    Glaxo           55
    Inpharmatica    91
    LINT            57
    MLSMR          116
    PAINS          481
    SureChEMBL     166
Total 1251
"""

import os

import pandas as pd
from joblib import Parallel, delayed
from rdkit import Chem


def _check_alerts_single(smi, rule_list):
    """
    Check a single SMILES string against a pre-compiled alert rule list.

    This is a module-level function rather than a method because joblib
    serialises the function and its arguments separately when dispatching to
    worker processes. Instance methods carry a reference to ``self``, which
    would force the entire ``StructuralAlertAnnotator`` object (including all
    compiled SMARTS patterns) to be pickled and sent to every worker on every
    call, exactly the overhead we wish to avoid with parallelizing. Passing the compiled
    ``rule_list`` directly ensures only the data needed per call is serialised.

    Args:
        smi (str): SMILES string to evaluate.
        rule_list (list[dict]): Compiled rules, each with keys:
            smarts_mol, description, smarts_str, rule_set_name, priority.

    Returns:
        list[dict]: One dict per matched alert with keys description,
                    smarts, rule_set_name, priority, and num_matches.
                    Empty list if no alerts matched.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return [
            {
                "description": "INVALID_SMILES",
                "smarts": None,
                "rule_set": None,
                "priority": None,
                "num_matches": None,
            }
        ]

    matched = []
    for rule in rule_list:
        num_matches = len(mol.GetSubstructMatches(rule["smarts_mol"]))
        if num_matches > 0:
            matched.append(
                {
                    "description": rule["description"],
                    "smarts": rule["smarts_str"],
                    "rule_set": rule[
                        "rule_set"
                    ],  # refers to rule_set_name from the csv (e.g., "PAINS"). see _compile_and_append
                    "priority": rule["priority"],
                    "num_matches": num_matches,
                }
            )
    return matched


class StructuralAlertAnnotator:
    """
    Compile and apply structural alert rules to annotate generated molecules.

    The class owns the compiled SMARTS state so that:
        - Compilation happens once per rule set, not per molecule or per call.
        - Rule sets can be added or removed interactively without re-reading the alert collection CSV.
        - Custom rules can be injected alongside standard rule sets.
        - The label method can be called multiple times on different DataFrames without recompiling.

    Parameters
    ----------
    alert_collection_path : str
        Path to ``alert_collection.csv`` from the rd_filters package.

    Example Usage:
    annotator = StructuralAlertAnnotator('alert_collection.csv')
    annotator.add_rule_set('PAINS')
    annotator.add_rule_set('Glaxo')

    # ad-hoc alert from a chemist's domain knowledge
    annotator.add_custom_rule(
        smarts='[N;H1]-C(=O)-[N;H1]',
        description='Urea warhead',
        rule_set='Custom',
    )

    df = annotator.label(df, n_cores=n_cores)

    """

    def __init__(self, alert_collection_path):
        if not os.path.exists(alert_collection_path):
            raise FileNotFoundError(
                f"Structural alert collection not found: {alert_collection_path}"
            )
        self._alert_df = pd.read_csv(alert_collection_path).dropna()

        # _rule_list contains compiled rules: list of dicts with keys:
        # smarts_mol, description, smarts_str, rule_set, priority
        self._rule_list = []

        # track which named rule sets are currently active
        self._active_rule_sets = set()

    @property
    def available_rule_sets(self):
        """list[str]: All rule set names present in the alert collection CSV."""
        return sorted(self._alert_df["rule_set_name"].unique().tolist())

    @property
    def active_rule_sets(self):
        """list[str]: Rule sets (including 'Custom') currently loaded."""
        return sorted(self._active_rule_sets)

    @property
    def num_rules(self):
        """int: Total number of compiled alert patterns currently active."""
        return len(self._rule_list)

    def summary(self):
        """Print a human-readable summary of currently active rules."""
        if not self._rule_list:
            print("No rules currently loaded.")
            return None

        counts = {}
        for rule in self._rule_list:
            counts[rule["rule_set"]] = counts.get(rule["rule_set"], 0) + 1

        print(f"Active rule sets ({self.num_rules} patterns total):")
        for rule_set_name, count in sorted(counts.items()):
            print(f"  {rule_set_name:<20} {count} patterns")

    # private helper
    def _compile_and_append(self, subset_df, rule_set_label):
        """
        Compile SMARTS from a DataFrame subset and append valid rules.

        Args:
            subset_df (pd.DataFrame): Rows from the alert collection to compile.
            rule_set_label (str): Label to attach to each compiled rule.

        Returns:
            int: Number of rules successfully compiled and appended.
        """
        n_loaded = 0
        for _, row in subset_df[
            ["rule_id", "smarts", "description", "rule_set_name", "priority"]
        ].iterrows():
            smarts_mol = Chem.MolFromSmarts(row["smarts"])
            if smarts_mol is not None:
                self._rule_list.append(
                    {
                        "smarts_mol": smarts_mol,
                        "description": row["description"],
                        "smarts_str": row["smarts"],
                        "rule_set": row["rule_set_name"],
                        "priority": int(row["priority"]),
                    }
                )
                n_loaded += 1
            else:
                print(
                    f"  Warning: could not parse SMARTS for rule {row['rule_id']!r} "
                    f"({row['description']!r}) — skipping."
                )
        return n_loaded

    # ------------------------------------------------------------------
    # Adding rule sets
    # ------------------------------------------------------------------

    def add_rule_set(self, rule_set_name):
        """
        Load and compile all alerts from a named rule set.

        This method is idempotent: calling it twice with the same rule_set_name has no effect.

        Args:
            rule_set_name (str): Must match a value in the ``rule_set_name``
                                 column of the alert collection CSV.

        Raises:
            ValueError: If ``rule_set_name`` is not found in the alert collection.
        """
        if rule_set_name in self._active_rule_sets:
            print(f"Rule set '{rule_set_name}' is already loaded — skipping.")
            return

        available = set(self._alert_df["rule_set_name"].unique())
        if rule_set_name not in available:
            raise ValueError(
                f"Rule set '{rule_set_name}' not found in alert collection. "
                f"Available: {sorted(available)}"
            )

        subset = self._alert_df[self._alert_df["rule_set_name"] == rule_set_name]
        n_loaded = self._compile_and_append(subset, rule_set_label=rule_set_name)
        self._active_rule_sets.add(rule_set_name)
        print(
            f"Loaded '{rule_set_name}': {n_loaded} patterns compiled "
            f"({len(subset) - n_loaded} skipped due to invalid SMARTS)."
        )

    def add_rule_sets(self, rule_set_names):
        """
        Convenience method to load multiple rule sets at once.

        Args:
            rule_set_names (list[str]): Names of rule sets to load.
        """
        for name in rule_set_names:
            self.add_rule_set(name)

    def add_custom_rule(self, smarts, description, rule_set="Custom", priority=None):
        """
        Add a single ad-hoc alert rule, e.g. from a chemist's domain knowledge.

        Useful in interactive notebook sessions where a project team has
        identified a problematic substructure not covered by the standard sets.

        Args:
            smarts (str): SMARTS pattern string.
            description (str): Natural language description of the alert.
            rule_set (str): Label for this rule's source. Defaults to 'Custom'.
            priority (int | None): Optional severity indicator. Use the same
                                   scale as the alert collection (e.g. 8 = high
                                   priority in Glaxo). Defaults to None.

        Raises:
            ValueError: If the SMARTS string cannot be parsed by RDKit.

        Example::
            annotator.add_custom_rule(
                smarts='[N;H1]-C(=O)-[N;H1]',
                description='Urea warhead — investigate for off-target reactivity',
                rule_set='ProjectX_Custom',
                priority=8,
            )
        """
        smarts_mol = Chem.MolFromSmarts(smarts)
        if smarts_mol is None:
            raise ValueError(f"Could not parse SMARTS: '{smarts}'")

        self._rule_list.append(
            {
                "smarts_mol": smarts_mol,
                "description": description,
                "smarts_str": smarts,
                "rule_set": rule_set,
                "priority": priority,
            }
        )
        self._active_rule_sets.add(rule_set)
        print(f"Added custom rule '{description}' under rule set '{rule_set}'.")

    # ------------------------------------------------------------------
    # Removing rule sets
    # ------------------------------------------------------------------

    def remove_rule_set(self, rule_set_name):
        """
        Remove all compiled rules belonging to a named rule set.

        Args:
            rule_set_name (str): Name of the rule set to remove.

        Raises:
            ValueError: If the rule set is not currently loaded.
        """
        if rule_set_name not in self._active_rule_sets:
            raise ValueError(
                f"Rule set '{rule_set_name}' is not currently loaded. "
                f"Active sets: {self.active_rule_sets}"
            )
        before = len(self._rule_list)
        self._rule_list = [r for r in self._rule_list if r["rule_set"] != rule_set_name]
        self._active_rule_sets.discard(rule_set_name)
        removed = before - len(self._rule_list)
        print(f"Removed '{rule_set_name}': {removed} patterns unloaded.")

    def clear_rules(self):
        """Remove all compiled rules and reset to an empty state."""
        self._rule_list.clear()
        self._active_rule_sets.clear()
        print("All rules cleared.")

    # ------------------------------------------------------------------
    # Structural Alert Annotation
    # ------------------------------------------------------------------

    def label(self, df, n_cores=None):
        """
        Annotate a DataFrame of SMILES with any matched structural alerts.

        Compiled patterns are reused as-is i.e., call ``add_rule_set`` or
        ``remove_rule_set`` before calling this method to control which alerts
        are active.

        Each matched alert is recorded with its description, SMARTS string, and
        source rule set so that every flag is fully traceable. Molecules with no
        matches receive an empty list. Molecules are never removed.

        Args:
            df (pd.DataFrame): DataFrame containing a ``SMILES`` column.
            n_cores (int | None): Number of parallel workers. Defaults to half
                                  of available CPU cores.

        Returns:
            pd.DataFrame: Copy of input DataFrame with two new columns:
                - structural_alerts : list of dicts, one per match.
                  Each dict has keys of description, smarts, rule_set, priority, and num_matches.
                - has_structural_alert : bool, True if any alert matched.

        Raises:
            RuntimeError: If no rules are currently loaded.

        Example output for a PAINS hit::
            df['structural_alerts'].iloc[0]
            # [{'description': 'ene_one_A(cytotox)',
            #   'smarts': 'O=CC=C',
            #   'rule_set': 'PAINS',
            #   'priority': 8,
            #   'num_matches': 2}]
        """
        if not self._rule_list:
            raise RuntimeError(
                "No rules are currently loaded. Call add_rule_set() or add_custom_rule() first."
            )

        if n_cores is None:
            n_cores = os.cpu_count() // 2

        print(f"Checking {self.num_rules} alert patterns from: {self.active_rule_sets}")

        # pass rule_list as a local variable rather than referencing self inside
        # the lambda to avoid pickling the entire object in each worker call
        rule_list = self._rule_list
        results = Parallel(n_jobs=n_cores, batch_size="auto")(
            delayed(_check_alerts_single)(smi, rule_list) for smi in df["SMILES"].tolist()
        )

        df = df.copy()
        df["structural_alerts"] = results
        # an INVALID_SMILES record is not a real alert, so it must not set has_structural_alert
        df["has_structural_alert"] = df["structural_alerts"].apply(
            lambda alerts: any(a["description"] != "INVALID_SMILES" for a in alerts)
        )

        num_flagged = df["has_structural_alert"].sum()
        print(f"{num_flagged} of {len(df)} molecules matched at least one structural alert.")

        return df
