"""
Measurement models for classical shadow tomography.

Supports:
- Random Pauli measurements
- Random Clifford measurements (Stim-backed if available, otherwise fallback)
- Optional classical readout noise
"""

import numpy as np
from typing import List, Tuple, Optional

# Try to use Stim for efficient Clifford simulation
try:
    import stim
    _HAS_STIM = True
    stim.seed(rng.integers(2**32 - 1))
except ImportError:
    _HAS_STIM = False

# -----------------------------------------------------------------------------
# Pauli utilities
# -----------------------------------------------------------------------------

PAULI_MATRICES = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

PAULI_EIGENSTATES = {
    "X": [np.array([1, 1]) / np.sqrt(2), np.array([1, -1]) / np.sqrt(2)],
    "Y": [np.array([1, 1j]) / np.sqrt(2), np.array([1, -1j]) / np.sqrt(2)],
    "Z": [np.array([1, 0]), np.array([0, 1])],
}

# -----------------------------------------------------------------------------
# Random Pauli measurements
# -----------------------------------------------------------------------------

def random_pauli_basis(n: int, rng: np.random.Generator) -> List[str]:
    """Sample a random Pauli basis for each qubit."""
    return rng.choice(["X", "Y", "Z"], size=n).tolist()

def measure_pauli(rho, basis, rng, noise_prob=0.0):
    # 1. Map bases to rotation matrices
    rotations = {
        "Z": np.eye(2),
        "X": np.array([[1, 1], [1, -1]]) / np.sqrt(2), # Hadamard
        "Y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2) # HS_dagger
    }
    
    # 2. Build the full transformation matrix U
    U = rotations[basis[0]]
    for b in basis[1:]:
        U = np.kron(U, rotations[b])
        
    # 3. Rotate state and sample from diagonal
    rho_rotated = U @ rho @ U.conj().T
    probs = np.real(np.diag(rho_rotated))
    probs = np.maximum(probs, 0)
    probs /= np.sum(probs)
    
    sample_idx = rng.choice(len(probs), p=probs)
    # Convert index to bitstring (e.g., 5 -> '101')
    bitstring = format(sample_idx, f'0{len(basis)}b')
    
    # 4. Return eigenvalues {1, -1}
    outcomes = [1 if b == '0' else -1 for b in bitstring]
    return outcomes, basis

# def measure_pauli(
#     rho: np.ndarray,
#     basis: List[str],
#     rng: np.random.Generator,
#     noise_prob: float = 0.0,
# ) -> Tuple[List[int], List[str]]:
#     """Measure rho in a product Pauli basis.

#     Returns:
#         outcomes: list of ±1 measurement results
#         basis: measured Pauli basis per qubit
#     """
#     n = len(basis)
#     outcomes = []

#     for i, p in enumerate(basis):
#         if p == "I":
#             outcomes.append(1)
#             continue

#         # Reduced single-qubit density matrix
#         rho_i = partial_trace(
#             rho,
#             keep=[i],
#             dims=[2] * n,
#         )

#         eigvals, eigvecs = np.linalg.eigh(PAULI_MATRICES[p])
#         probs = [
#             np.real(eigvecs[:, j].conj().T @ rho_i @ eigvecs[:, j])
#             for j in range(2)
#         ]
#         probs = np.maximum(probs, 0)
#         probs = probs / np.sum(probs)
        
        
#         outcome_index = rng.choice([0, 1], p=probs)
#         outcome = int(np.sign(eigvals[outcome_index]))

#         # Classical bit-flip noise
#         if rng.random() < noise_prob:
#             outcome *= -1

#         outcomes.append(outcome)

#     return outcomes, basis

# -----------------------------------------------------------------------------
# Random Clifford measurements
# -----------------------------------------------------------------------------

def random_clifford_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    """Generate a random Clifford unitary.

    Uses Stim if available, otherwise falls back to Haar-random unitary
    (not Clifford but useful as a placeholder).
    """
    dim = 2 ** n
    
    if _HAS_STIM:
        tableau = stim.Tableau.random(n)
        return tableau.to_unitary_matrix()

    # Fallback: Haar random unitary (slow, not Clifford)
    X = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(X)
    diag = np.diag(R)
    Q *= diag / np.abs(diag)
    return Q

def measure_clifford(
    rho: np.ndarray,
    rng: np.random.Generator,
    noise_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Perform a random Clifford measurement.

    Returns:
        U: Clifford unitary applied before Z-measurement
        outcomes: bitstring of measurement results (0/1)
    """
    n = int(np.log2(rho.shape[0]))
    U = random_clifford_unitary(n, rng)

    rho_rot = U @ rho @ U.conj().T

    probs = np.real(np.diag(rho_rot))
    probs = np.maximum(probs, 0)
    probs /= np.sum(probs)

    outcome_index = rng.choice(len(probs), p=probs)
    bitstring = list(map(int, format(outcome_index, f"0{n}b")))

    # Classical readout noise
    for i in range(n):
        if rng.random() < noise_prob:
            bitstring[i] ^= 1

    return U, np.array(bitstring, dtype=int)

# -----------------------------------------------------------------------------
# Utilities (local import to avoid circular dependency)
# -----------------------------------------------------------------------------

def partial_trace(rho: np.ndarray, keep: List[int], dims: List[int]) -> np.ndarray:
    """
    Partial trace over subsystems not in `keep`.

    Args:
        rho: density matrix of shape (prod(dims), prod(dims))
        keep: list of subsystem indices to keep
        dims: list of subsystem dimensions (e.g. [2,2,2])

    Returns:
        Reduced density matrix on subsystems in `keep`
    """
    keep = sorted(keep)
    dims = list(dims)
    n = len(dims)

    # Reshape into tensor with indices:
    # (q0, q1, ..., q_{n-1}, q0', q1', ..., q_{n-1}')
    rho_t = rho.reshape(*dims, *dims)

    # Trace out subsystems NOT in keep
    traced = [i for i in range(n) if i not in keep]

    for i in reversed(traced):
        rho_t = np.trace(rho_t, axis1=i, axis2=i + len(dims))
        dims.pop(i)

    dim_keep = int(np.prod(dims))
    return rho_t.reshape(dim_keep, dim_keep)