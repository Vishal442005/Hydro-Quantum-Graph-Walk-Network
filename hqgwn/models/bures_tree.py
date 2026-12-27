"""
Metric-Pruned Bures-Wasserstein Prototype Indexer (Triangle-Inequality Search)
Leverages the exact triangle inequality of the Riemannian Bures-Wasserstein metric:
    d_B(rho_q, p_j) >= |d_B(p_i, p_j) - d_B(rho_q, p_i)|
to skip prototype evaluations provably incapable of beating the current incumbent.
Note: Worst-case query complexity is O(K) on equidistant prototypes; best-case
with tight inter-prototype separation achieves sub-linear distance evaluations.
"""

from typing import Tuple, Union
import numpy as np
from ..thermo.qkl import compute_bures_distance


class BuresMetricBallTree:
    """
    Triangle-inequality pruned nearest-prototype indexer on the Bures-Wasserstein manifold.
    """

    def __init__(self, prototypes: dict):
        if not prototypes:
            raise ValueError("prototypes dictionary must be non-empty")
        self.class_labels = list(prototypes.keys())
        self.prototypes = [prototypes[c] for c in self.class_labels]
        self.K = len(self.class_labels)

        # Precompute exact pairwise Bures distance matrix between prototypes
        self.dist_matrix = np.zeros((self.K, self.K), dtype=float)
        for i in range(self.K):
            for j in range(i + 1, self.K):
                d = compute_bures_distance(self.prototypes[i], self.prototypes[j])
                self.dist_matrix[i, j] = d
                self.dist_matrix[j, i] = d

        # Precompute pivot order (greedy farthest-first maximizes pruning bounds)
        self._visit_order = self._build_farthest_first_order()

    def _build_farthest_first_order(self):
        if self.K <= 1:
            return list(range(self.K))
        order = [0]
        remaining = set(range(1, self.K))
        while remaining:
            nxt = max(remaining, key=lambda j: min(self.dist_matrix[j, o] for o in order))
            order.append(nxt)
            remaining.remove(nxt)
        return order

    def query_nearest(
        self,
        rho_query: np.ndarray,
        return_evals: bool = False,
    ) -> Union[Tuple, Tuple[object, float, int]]:
        """
        Queries the exact nearest prototype using triangle-inequality lower bounds.

        Returns:
            (nearest_class, min_dist) or (nearest_class, min_dist, n_distance_evals)
        """
        best_dist = float("inf")
        best_class = None
        evaluated = []  # list of (idx, d(q, p_idx))
        n_evals = 0

        for idx in self._visit_order:
            # Lower bound via triangle inequality against all evaluated pivots
            pruned = False
            for piv_idx, d_q_piv in evaluated:
                lb = abs(self.dist_matrix[piv_idx, idx] - d_q_piv)
                if lb >= best_dist - 1e-12:
                    pruned = True
                    break
            if pruned:
                continue

            d = compute_bures_distance(rho_query, self.prototypes[idx])
            n_evals += 1
            evaluated.append((idx, d))
            if d < best_dist:
                best_dist = d
                best_class = self.class_labels[idx]

        if return_evals:
            return best_class, best_dist, n_evals
        return best_class, best_dist
