"""
Quantum state generation and manipulation.
Functions to create various quantum states for testing classical shadow tomography.
"""

import numpy as np
from scipy.linalg import sqrtm
from typing import Tuple, Optional, List

# -----------------------------------------------------------------------------
# Basic state generators
# -----------------------------------------------------------------------------

def computational_basis_state(n: int, bitstring: str) -> np.ndarray:
    """Return |bitstring> as a state vector of size 2^n."""
    if len(bitstring) != n:
        raise ValueError("Bitstring length must equal n")
    idx = int(bitstring, 2)
    psi = np.zeros(2 ** n, dtype=complex)
    psi[idx] = 1.0
    return psi


def product_state(n: int, single_qubit_states: List[np.ndarray]) -> np.ndarray:
    """Tensor product of single-qubit states.

    Each entry must be a normalized 2D vector.
    """
    if len(single_qubit_states) != n:
        raise ValueError("Number of single-qubit states must equal n")

    psi = single_qubit_states[0]
    for s in single_qubit_states[1:]:
        psi = np.kron(psi, s)
    return psi


def ghz_state(n: int) -> np.ndarray:
    """GHZ state: (|00...0> + |11...1>) / sqrt(2)."""
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0
    psi[-1] = 1.0
    return psi / np.sqrt(2)


def w_state(n: int) -> np.ndarray:
    """W state: equal superposition of all single-excitation states."""
    psi = np.zeros(2 ** n, dtype=complex)
    for i in range(n):
        psi[1 << (n - i - 1)] = 1.0
    return psi / np.sqrt(n)


def bell_state(which: int = 0) -> np.ndarray:
    """Return one of the four Bell states.

    which = 0: |Phi+>
    which = 1: |Phi->
    which = 2: |Psi+>
    which = 3: |Psi->
    """
    if which == 0:
        psi = np.array([1, 0, 0, 1], dtype=complex)
    elif which == 1:
        psi = np.array([1, 0, 0, -1], dtype=complex)
    elif which == 2:
        psi = np.array([0, 1, 1, 0], dtype=complex)
    elif which == 3:
        psi = np.array([0, 1, -1, 0], dtype=complex)
    else:
        raise ValueError("which must be in {0,1,2,3}")
    return psi / np.sqrt(2)

# -----------------------------------------------------------------------------
# Random states
# -----------------------------------------------------------------------------

def random_pure_state(n: int, seed: Optional[int] = None) -> np.ndarray:
    """Haar-random pure state on n qubits."""
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    real = rng.normal(size=dim)
    imag = rng.normal(size=dim)
    psi = real + 1j * imag
    psi /= np.linalg.norm(psi)
    return psi


def random_density_matrix(
    n: int,
    rank: Optional[int] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Random density matrix via Wishart construction."""
    rng = np.random.default_rng(seed)
    dim = 2 ** n
    if rank is None:
        rank = dim
    X = rng.normal(size=(dim, rank)) + 1j * rng.normal(size=(dim, rank))
    rho = X @ X.conj().T
    rho /= np.trace(rho)
    return rho

# -----------------------------------------------------------------------------
# Parameterized / structured states
# -----------------------------------------------------------------------------

def werner_state(n: int, p: float) -> np.ndarray:
    """Werner state for n=2, generalized as mixture with maximally mixed state."""
    if not (0.0 <= p <= 1.0):
        raise ValueError("p must be in [0,1]")
    dim = 2 ** n
    psi = ghz_state(n) if n > 1 else np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho_pure = pure_to_density(psi)
    rho_mix = np.eye(dim) / dim
    return p * rho_pure + (1 - p) * rho_mix


def separable_state(n: int, seed: Optional[int] = None) -> np.ndarray:
    """Random separable (product) state as a density matrix."""
    rng = np.random.default_rng(seed)
    single_states = []
    for _ in range(n):
        theta = rng.uniform(0, np.pi)
        phi = rng.uniform(0, 2 * np.pi)
        psi = np.array([
            np.cos(theta / 2),
            np.exp(1j * phi) * np.sin(theta / 2),
        ])
        single_states.append(psi)
    psi_full = product_state(n, single_states)
    return pure_to_density(psi_full)

# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------

def pure_to_density(psi: np.ndarray) -> np.ndarray:
    """Convert a pure state |psi> to density matrix |psi><psi|."""
    return np.outer(psi, psi.conj())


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

def fidelity(rho1: np.ndarray, rho2: np.ndarray) -> float:
    """Uhlmann fidelity between two density matrices."""
    sqrt_rho1 = sqrtm(rho1)
    inner = sqrtm(sqrt_rho1 @ rho2 @ sqrt_rho1)
    return float(np.real(np.trace(inner)) ** 2)

def von_neumann_entropy(rho: np.ndarray) -> float:
    """Von Neumann entropy S(rho) = -Tr(rho log rho)."""
    eigvals = np.linalg.eigvalsh(rho)
    eigvals = eigvals[eigvals > 1e-12]
    return float(-np.sum(eigvals * np.log(eigvals)))

def purity(rho: np.ndarray) -> float:
    """Purity Tr(rho^2)."""
    return float(np.real(np.trace(rho @ rho)))
