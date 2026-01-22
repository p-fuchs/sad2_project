"""
Evaluation module for comparing ground truth Boolean networks against BNFinder2 results.

Implements:
- Structural Hamming Distance (SHD) for graph structure comparison
- KL Divergence for conditional probability distribution comparison
"""

import ast
import math
from typing import Dict, List, Set, Tuple

from project.generator import GeneratedBooleanNetwork


class BNFResult:
    """Wrapper for BNFinder2 output dictionary with parsing and normalization utilities."""

    def __init__(self, data: dict):
        """
        Initialize from BNFinder2 result dictionary.

        Args:
            data: Dictionary with structure {"V0": {"pars": [...], "cpds": {...}, ...}, ...}
        """
        self.data = data
        self.num_nodes = len(data)

    @classmethod
    def from_file(cls, filepath: str) -> "BNFResult":
        """Load BNFinder2 result from a Python file."""
        with open(filepath, "r") as f:
            content = f.read()
        # Use ast.literal_eval to safely evaluate the dictionary
        data = ast.literal_eval(content)
        return cls(data)

    def get_edges(self) -> Set[Tuple[int, int]]:
        """
        Extract directed edges from the BNFinder result.

        Returns:
            Set of (parent, child) tuples representing directed edges.
        """
        edges = set()
        for var_name, var_info in self.data.items():
            child_idx = int(var_name[1:])  # "V0" -> 0
            for parent_name in var_info.get("pars", []):
                parent_idx = int(parent_name[1:])  # "V0" -> 0
                edges.add((parent_idx, child_idx))
        return edges

    def get_normalized_cpd(self, var_name: str) -> Dict[Tuple, Dict[int, float]]:
        """
        Get normalized CPD for a variable with None mass redistributed.

        For each parent configuration, redistributes the None probability mass
        proportionally among the actual outcomes (0, 1).

        Args:
            var_name: Variable name like "V0"

        Returns:
            Dictionary mapping parent_config -> {outcome: probability}
            E.g., {(0,): {0: 0.75, 1: 0.25}, (1,): {0: 0.1, 1: 0.9}}
        """
        var_info = self.data[var_name]
        cpds = var_info["cpds"]
        normalized = {}

        for parent_config, probs in cpds.items():
            if parent_config is None:
                # Skip the prior
                continue

            if isinstance(probs, dict):
                # Extract None mass and actual outcome probabilities
                outcome_probs = {k: v for k, v in probs.items() if k is not None}

                # Calculate total probability of actual outcomes
                total_prob = sum(outcome_probs.values())

                if total_prob > 0:
                    # Redistribute: each outcome gets its proportional share of (1 - none_mass)
                    # plus its proportional share of none_mass
                    normalized_probs = {}
                    for outcome, prob in outcome_probs.items():
                        proportion = prob / total_prob
                        normalized_probs[outcome] = proportion
                    normalized[parent_config] = normalized_probs
                else:
                    # If no outcome probabilities, assume uniform distribution
                    normalized[parent_config] = {0: 0.5, 1: 0.5}
            else:
                # If probs is not a dict, it's a single probability value
                # This shouldn't happen in normal BNFinder output, but handle gracefully
                normalized[parent_config] = {0: 1 - probs, 1: probs}

        return normalized


class NetworkEvaluator:
    """Evaluate inferred network structure and CPDs against ground truth."""

    def __init__(self, ground_truth: GeneratedBooleanNetwork, inferred: BNFResult):
        """
        Initialize evaluator.

        Args:
            ground_truth: Ground truth Boolean network (from JSON specification)
            inferred: Inferred network from BNFinder2
        """
        self.ground_truth = ground_truth
        self.inferred = inferred

    def get_ground_truth_edges(self) -> Set[Tuple[int, int]]:
        """Extract edges from ground truth network."""
        edges = set()
        for node in self.ground_truth.nodes:
            for parent_idx in node.parent_indices:
                edges.add((parent_idx, node.index))
        return edges

    def structural_hamming_distance(self) -> int:
        """
        Calculate Structural Hamming Distance (SHD).

        SHD is the minimum number of edge operations (additions, deletions, reversals)
        needed to transform the inferred graph into the ground truth graph.

        Returns:
            Integer count of edge operations
        """
        true_edges = self.get_ground_truth_edges()
        inferred_edges = self.inferred.get_edges()

        missing = true_edges - inferred_edges
        extra = inferred_edges - true_edges

        reversals = {(u, v) for (u, v) in extra if (v, u) in missing}
        deletions = extra - reversals
        additions = missing - {(v, u) for (u, v) in reversals}

        shd = len(additions) + len(deletions) + len(reversals)
        return shd

    def edge_precision_recall_f1(self) -> Dict[str, float]:
        """
        Calculate edge-level precision, recall, and F1.

        Treats each directed edge as a binary classification.
        """
        true_edges = self.get_ground_truth_edges()
        inferred_edges = self.inferred.get_edges()

        true_positives = len(true_edges & inferred_edges)
        false_positives = len(inferred_edges - true_edges)
        false_negatives = len(true_edges - inferred_edges)

        precision = (
            true_positives / (true_positives + false_positives)
            if (true_positives + false_positives) > 0
            else 0.0
        )
        recall = (
            true_positives / (true_positives + false_negatives)
            if (true_positives + false_negatives) > 0
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        return {"precision": precision, "recall": recall, "f1": f1}

    def get_ground_truth_cpds(
        self,
    ) -> Dict[int, Dict[Tuple[int, ...], Dict[int, float]]]:
        """
        Convert ground truth Boolean functions to deterministic CPDs.

        Returns:
            Dictionary mapping node_idx -> {parent_config: {outcome: probability}}
            where probability is 1.0 for the true outcome, 0.0 otherwise.
        """
        cpds: Dict[int, Dict[Tuple[int, ...], Dict[int, float]]] = {}

        for node in self.ground_truth.nodes:
            node_cpd: Dict[Tuple[int, ...], Dict[int, float]] = {}

            if len(node.parent_indices) == 0:
                output = node.boolean_function_callable([])
                outcome = 1 if output else 0
                node_cpd[()] = {
                    0: 0.0 if outcome == 1 else 1.0,
                    1: 1.0 if outcome == 1 else 0.0,
                }
            else:
                import itertools

                for parent_values in itertools.product(
                    [False, True], repeat=len(node.parent_indices)
                ):
                    output = node.boolean_function_callable(list(parent_values))
                    outcome = 1 if output else 0
                    parent_config = tuple(1 if pv else 0 for pv in parent_values)

                    node_cpd[parent_config] = {
                        0: 0.0 if outcome == 1 else 1.0,
                        1: 1.0 if outcome == 1 else 0.0,
                    }

            cpds[node.index] = node_cpd

        return cpds

    def kl_divergence(self, epsilon: float = 1e-10) -> float:
        """
        Calculate average KL divergence between ground truth and inferred CPDs.

        KL divergence: D_KL(P || Q) = sum_x P(x) * log(P(x) / Q(x))

        Averaged across all nodes and all parent configurations.

        When parent sets differ, broadcasts the inferred CPD:
        - If inferred claims independence from some parents, uses the same
          inferred distribution for all values of those parents
        - This properly penalizes incorrect independence assumptions

        Args:
            epsilon: Small constant to avoid log(0)

        Returns:
            Average KL divergence
        """
        true_cpds = self.get_ground_truth_cpds()
        total_kl = 0.0
        count = 0

        for node in self.ground_truth.nodes:
            var_name = f"V{node.index}"

            true_node_cpd = true_cpds[node.index]
            inferred_node_cpd = self.inferred.get_normalized_cpd(var_name)

            true_parents = set(node.parent_indices)
            inferred_info = self.inferred.data[var_name]
            inferred_parents = set(int(p[1:]) for p in inferred_info.get("pars", []))

            for parent_config, true_dist in true_node_cpd.items():
                # Find the matching inferred configuration(s)
                # If parent sets match, use exact config; otherwise broadcast/marginalize
                if parent_config in inferred_node_cpd:
                    # Exact match - use the corresponding inferred CPD
                    inferred_dist = inferred_node_cpd[parent_config]
                else:
                    # Parent sets differ - need to handle mismatch
                    if len(inferred_parents) <= len(true_parents):
                        # Inferred has fewer parents - broadcast its simpler CPD
                        projected_config = self._project_parent_config(
                            parent_config,
                            list(true_parents),
                            list(inferred_parents),
                        )
                        if projected_config in inferred_node_cpd:
                            inferred_dist = inferred_node_cpd[projected_config]
                        else:
                            # Use marginal (empty config)
                            inferred_dist = inferred_node_cpd.get((), {0: 0.5, 1: 0.5})
                    else:
                        # Inferred has extra parents - marginalize over them
                        # Average the inferred CPD over all values of extra parents
                        inferred_dist = self._marginalize_inferred_cpd(
                            parent_config,
                            list(true_parents),
                            inferred_node_cpd,
                            list(inferred_parents),
                        )

                kl = 0.0
                for outcome in [0, 1]:
                    p = true_dist.get(outcome, 0.0)
                    q = inferred_dist.get(outcome, 0.0)

                    # Add epsilon to avoid log(0)
                    p_safe = max(p, epsilon)
                    q_safe = max(q, epsilon)

                    kl += p * math.log(p_safe / q_safe)

                total_kl += kl
                count += 1

        return total_kl / count if count > 0 else 0.0

    def _project_parent_config(
        self,
        config: Tuple,
        true_parent_indices: List[int],
        inferred_parent_indices: List[int],
    ) -> Tuple:
        """
        Project a parent configuration to a subset of parents.

        Args:
            config: Parent configuration tuple (e.g., (0, 1, 0))
            true_parent_indices: Ordered list of parent indices in ground truth
            inferred_parent_indices: Ordered list of parent indices in inferred network

        Returns:
            Projected configuration tuple
        """
        if not inferred_parent_indices:
            return ()

        # Build mapping from parent index to value in config
        config_dict = dict(zip(true_parent_indices, config))

        # Extract values for inferred parents in order
        projected = tuple(config_dict.get(p, 0) for p in inferred_parent_indices)
        return projected

    def _marginalize_inferred_cpd(
        self,
        true_config: Tuple,
        true_parent_indices: List[int],
        inferred_cpd: Dict[Tuple, Dict[int, float]],
        inferred_parent_indices: List[int],
    ) -> Dict[int, float]:
        """
        Marginalize inferred CPD over extra parents not in ground truth.

        When inferred network has more parents than ground truth, we average
        over all values of the extra parents to get the marginal distribution.

        Args:
            true_config: Ground truth parent configuration
            true_parent_indices: Parent indices in ground truth
            inferred_cpd: Full inferred CPD for this node
            inferred_parent_indices: Parent indices in inferred network

        Returns:
            Averaged probability distribution over outcomes
        """
        import itertools

        # Build mapping of true parent values
        true_config_dict = dict(zip(true_parent_indices, true_config))

        # Find which inferred parent indices are extra (not in ground truth)
        extra_parent_indices = [
            p for p in inferred_parent_indices if p not in true_parent_indices
        ]

        if not extra_parent_indices:
            # No extra parents, shouldn't reach here
            # Just project to true parents
            projected = tuple(
                true_config_dict.get(p, 0) for p in inferred_parent_indices
            )
            return inferred_cpd.get(projected, {0: 0.5, 1: 0.5})

        # Generate all combinations of extra parent values
        num_configs = 2 ** len(extra_parent_indices)
        marginalized_dist = {0: 0.0, 1: 0.0}

        for extra_values in itertools.product([0, 1], repeat=len(extra_parent_indices)):
            # Build full inferred config: true parents + extra parents
            inferred_config_dict = true_config_dict.copy()
            for extra_idx, extra_val in zip(extra_parent_indices, extra_values):
                inferred_config_dict[extra_idx] = extra_val

            # Convert to tuple in inferred parent order
            inferred_config = tuple(
                inferred_config_dict.get(p, 0) for p in inferred_parent_indices
            )

            # Get CPD for this config and add to average
            if inferred_config in inferred_cpd:
                dist = inferred_cpd[inferred_config]
                for outcome in [0, 1]:
                    marginalized_dist[outcome] += dist.get(outcome, 0.0) / num_configs

        return marginalized_dist

    def evaluate(self) -> Dict[str, float]:
        """
        Run all evaluation metrics.

        Returns:
            Dictionary with metric names and values
        """
        prf = self.edge_precision_recall_f1()
        return {
            "structural_hamming_distance": self.structural_hamming_distance(),
            "precision": prf["precision"],
            "recall": prf["recall"],
            "f1": prf["f1"],
            "kl_divergence": self.kl_divergence(),
        }
