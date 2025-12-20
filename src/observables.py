"""
Observable generation utilities for classical shadow tomography.

Includes:
- Pauli strings of various weights
- k-local observables
- Entanglement witnesses
- Global observables for stress testing
"""

import numpy as np
import itertools
from typing import List, Dict, Tuple

# -----------------------------------------------------------------------------
# Pauli matrices
# -----------------------------------------------------------------------------

PAULI = {
    "I": np.array([[1, 0], [0, 1]], dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}

# -----------------------------------------------------------------------------
# Pauli string observables
# -----------------------------------------------------------------------------

def pauli_string(paulis: List[str]) -> np.ndarray:
    """Construct a Pauli string operator from labels."""
    op = PAULI[paulis[0]]
    for p in paulis[1:]:
        op = np.kron(op, PAULI[p])
    return op


def all_pauli_strings(n: int, weight: int) -> Dict[str, np.ndarray]:
    """Generate all Pauli strings of fixed weight.

    Weight = number of non-identity terms.
    """
    observables = {}
    positions = list(itertools.combinations(range(n), weight))
    non_id = ["X", "Y", "Z"]

    for pos in positions:
        for labels in itertools.product(non_id, repeat=weight):
            paulis = ["I"] * n
            for i, l in zip(pos, labels):
                paulis[i] = l
            key = "".join(paulis)
            observables[key] = pauli_string(paulis)

    return observables


def pauli_strings_up_to_weight(n: int, max_weight: int) -> Dict[str, np.ndarray]:
    """Generate all Pauli strings up to a given weight."""
    observables = {}
    for w in range(1, max_weight + 1):
        observables.update(all_pauli_strings(n, w))
    return observables

# -----------------------------------------------------------------------------
# k-local observables
# -----------------------------------------------------------------------------

def k_local_observables(
    n: int,
    k: int,
    paulis: Tuple[str, ...] = ("X", "Y", "Z"),
) -> Dict[str, np.ndarray]:
    """Generate k-local Pauli observables on n qubits."""
    if k > n:
        raise ValueError("k cannot exceed n")

    observables = {}
    positions = itertools.combinations(range(n), k)

    for pos in positions:
        for labels in itertools.product(paulis, repeat=k):
            pauli_list = ["I"] * n
            for i, l in zip(pos, labels):
                pauli_list[i] = l
            key = "".join(pauli_list)
            observables[key] = pauli_string(pauli_list)

    return observables

# -----------------------------------------------------------------------------
# Entanglement witnesses
# -----------------------------------------------------------------------------

def ghz_witness(n: int) -> np.ndarray:
    """GHZ entanglement witness.

    W = 1/2 I - |GHZ><GHZ|
    Negative expectation value certifies genuine multipartite entanglement.
    """
    dim = 2 ** n
    ghz = np.zeros(dim, dtype=complex)
    ghz[0] = 1
    ghz[-1] = 1
    ghz /= np.sqrt(2)

    proj = np.outer(ghz, ghz.conj())
    return 0.5 * np.eye(dim) - proj


def bell_witness() -> np.ndarray:
    """Two-qubit Bell-state entanglement witness."""
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    proj = np.outer(bell, bell.conj())
    return 0.5 * np.eye(4) - proj

# -----------------------------------------------------------------------------
# Global observables (stress tests)
# -----------------------------------------------------------------------------

def global_random_observable(n: int, seed: int = None) -> np.ndarray:
    """Random Hermitian observable on n qubits."""
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    X = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    H = X + X.conj().T
    H /= np.linalg.norm(H)
    return H

def projector_onto_state(psi: np.ndarray) -> np.ndarray:
    """Projector |psi><psi| as a global observable."""
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj())
