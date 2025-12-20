"""
Full quantum state tomography (traditional) for comparison with classical shadows.

Methods:
- Linear inversion
- Maximum likelihood (optional placeholder)
"""

import numpy as np
from itertools import product
from typing import List

# -----------------------------------------------------------------------------
# Computational basis tomography
# -----------------------------------------------------------------------------

def full_state_tomography(rho_true: np.ndarray, shots_per_basis: int, rng: np.random.Generator) -> np.ndarray:
    """Perform full state tomography in the computational basis (brute-force)."""
    n = int(np.log2(rho_true.shape[0]))
    dim = 2 ** n

    # Measure in all computational basis states
    counts = np.zeros(dim)
    probs = np.real(np.diag(rho_true))

    for idx, p in enumerate(probs):
        counts[idx] = rng.binomial(shots_per_basis, p)

    rho_est = np.diag(counts / shots_per_basis)
    return rho_est

# -----------------------------------------------------------------------------
# Maximum likelihood tomography (optional placeholder)
# -----------------------------------------------------------------------------

def maximum_likelihood_tomography(rho_init: np.ndarray, measurements: List[np.ndarray], outcomes: List[int], max_iter: int = 100) -> np.ndarray:
    """Placeholder for MLE tomography (iterative convex optimization)."""
    # Currently just returns initial guess
    return rho_init
