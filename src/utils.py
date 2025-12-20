"""
Helper utilities for classical shadows project.

Includes:
- Plotting utilities
- Data saving/loading (numpy .npz or json)
- Performance metrics (fidelity, MSE, trace distance)
"""

import numpy as np
import matplotlib.pyplot as plt
import json
from typing import Dict, Any

# -----------------------------------------------------------------------------
# Plotting utilities
# -----------------------------------------------------------------------------

def plot_observable_estimates(estimates: Dict[str, float], title: str = "Observables"):
    labels = list(estimates.keys())
    values = list(estimates.values())
    plt.figure(figsize=(min(12, len(labels)), 4))
    plt.bar(labels, values)
    plt.xticks(rotation=90)
    plt.ylabel("Expectation Value")
    plt.title(title)
    plt.tight_layout()
    plt.show()

# -----------------------------------------------------------------------------
# Data saving/loading
# -----------------------------------------------------------------------------

def save_shadow_data(filename: str, shadows: np.ndarray, metadata: Dict[str, Any] = None):
    np.savez_compressed(filename, shadows=shadows, metadata=json.dumps(metadata or {}))

def load_shadow_data(filename: str) -> Dict[str, Any]:
    data = np.load(filename, allow_pickle=True)
    shadows = data['shadows']
    metadata = json.loads(data['metadata'].item())
    return {'shadows': shadows, 'metadata': metadata}

# -----------------------------------------------------------------------------
# Performance metrics
# -----------------------------------------------------------------------------

# def fidelity(rho1: np.ndarray, rho2: np.ndarray) -> float:
#     from scipy.linalg import sqrtm
#     sqrt_rho1 = sqrtm(rho1)
#     inner = sqrtm(sqrt_rho1 @ rho2 @ sqrt_rho1)
#     return float(np.real(np.trace(inner)) ** 2)

def fidelity(rho_hat, rho_true):
    # This is numerically stable for shadows with negative eigenvalues
    return np.real(np.trace(rho_hat @ rho_true))

def mse(rho_hat: np.ndarray, rho_true: np.ndarray) -> float:
    return float(np.mean(np.abs(rho_hat - rho_true) ** 2))

def trace_distance(rho1: np.ndarray, rho2: np.ndarray) -> float:
    eigvals = np.linalg.eigvalsh(rho1 - rho2)
    return 0.5 * np.sum(np.abs(eigvals))
