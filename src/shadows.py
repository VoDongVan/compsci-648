"""
Classical shadow tomography reconstruction.

Implements:
- Pauli classical shadows
- Clifford classical shadows
- Observable estimation from shadows

Designed to work with measurements.py and states.py.

Note:
Pauli shadows are optimal for Pauli observables.
Clifford shadows are universal but more expensive.
"""

import numpy as np
from typing import List, Tuple, Dict

# -----------------------------------------------------------------------------
# Pauli classical shadows
# -----------------------------------------------------------------------------

def pauli_shadow_single(basis, outcomes):
    # Standard Pauli matrices
    paulis = {
        "X": np.array([[0, 1], [1, 0]], dtype=complex),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
        "Z": np.array([[1, 0], [0, -1]], dtype=complex),
    }

    rho_hat = np.array([[1.0]], dtype=complex)
    for p, o in zip(basis, outcomes):
        # o MUST be 1 or -1 here
        # Correct linear map: (I + 3*o*P) / 2
        local = 0.5 * (np.eye(2, dtype=complex) + 3.0 * float(o) * paulis[p])
        rho_hat = np.kron(rho_hat, local)

    return rho_hat

def pauli_shadows(
    bases: List[List[str]],
    outcomes: List[List[int]],
) -> np.ndarray:
    """Average Pauli classical shadow over many shots."""
    assert len(bases) == len(outcomes)

    rho_hat = None
    for b, o in zip(bases, outcomes):
        shot = pauli_shadow_single(b, o)
        rho_hat = shot if rho_hat is None else rho_hat + shot

    return rho_hat / len(bases)

# -----------------------------------------------------------------------------
# Clifford classical shadows
# -----------------------------------------------------------------------------

def clifford_shadow_single(
    U: np.ndarray,
    bitstring: np.ndarray,
) -> np.ndarray:
    """Single-shot Clifford classical shadow.

    rho_hat = (d + 1) * U^† |b><b| U - I
    """
    n = len(bitstring)
    dim = 2 ** n

    idx = int("".join(map(str, bitstring)), 2)
    proj = np.zeros((dim, dim), dtype=complex)
    proj[idx, idx] = 1.0

    rho_hat = (dim + 1) * (U.conj().T @ proj @ U) - np.eye(dim)
    return rho_hat


def clifford_shadows(
    unitaries: List[np.ndarray],
    bitstrings: List[np.ndarray],
) -> np.ndarray:
    """Average Clifford classical shadow over many shots."""
    assert len(unitaries) == len(bitstrings)

    rho_hat = None
    for U, b in zip(unitaries, bitstrings):
        shot = clifford_shadow_single(U, b)
        rho_hat = shot if rho_hat is None else rho_hat + shot

    return rho_hat / len(unitaries)

# -----------------------------------------------------------------------------
# Observable estimation from shadows
# -----------------------------------------------------------------------------

# def estimate_observable(
#     shadows: np.ndarray,
#     observable: np.ndarray,
# ) -> float:
#     """Estimate expectation value Tr(O rho) from shadow."""
#     return float(np.real(np.trace(observable @ shadows)))


def estimate_many_observables(
    shadows: np.ndarray,
    observables: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Estimate many observables at once."""
    return {
        name: estimate_observable(shadows, O)
        for name, O in observables.items()
    }

def estimate_observable(
    bases: List[List[str]], 
    outcomes: List[List[int]], 
    observable_dict: dict, 
    k_batches: int = 1
) -> float:
    """
    Estimate Tr(O rho) using Median-of-Means.
    
    Args:
        bases: List of measurement bases.
        outcomes: List of outcomes (+1 or -1).
        observable_dict: A dictionary mapping qubit indices to Pauli strings 
                         e.g., {0: 'X', 1: 'X'} for X1 X2.
        k_batches: Number of groups for Median-of-Means (default 1 = simple mean).
    """
    n_shots = len(bases)
    batch_size = n_shots // k_batches
    
    batch_means = []
    
    for i in range(k_batches):
        # 1. Get the slice of data for this batch
        start, end = i * batch_size, (i + 1) * batch_size
        batch_bases = bases[start:end]
        batch_outcomes = outcomes[start:end]
        
        # 2. Compute the mean for this batch
        shot_estimates = []
        for b, o in zip(batch_bases, batch_outcomes):
            # Calculate expectation for a single snapshot
            # Tr(O (rho1 @ rho2 ...)) = Tr(O1 rho1) * Tr(O2 rho2)...
            val = 1.0
            for qubit_idx, pauli in observable_dict.items():
                # Check if the measurement basis matches the observable
                if b[qubit_idx] == pauli:
                    # If match: Tr(P * (1.5 * o * P + 0.5 * I)) = 3 * o
                    val *= 3.0 * o[qubit_idx]
                elif pauli == "I":
                    val *= 1.0
                else:
                    # If basis mismatch, this snapshot contributes 0 to the mean
                    val = 0.0
                    break
            shot_estimates.append(val)
        
        batch_means.append(np.mean(shot_estimates))
    
    # 3. Take the median of the batch means
    return float(np.median(batch_means))