"""The physics of one collision for the NumPy kernels; ``collision_math.cuh`` for the others.

Used by the NumPy versions of ``react_collide`` and ``mcc_collide``: scattering angles and
the sharing of the energy.
"""

from collections.abc import Sequence

import numpy as np

HARTREE_EV = 27.211386245988

#: The codes of the scattering models and of the energy sharing.
SCATTERING = {"isotropic": 0, "vahedi_surendra": 1, "okhrimovskyy": 2}
SHARING = {"equal": 0, "uniform": 1, "opal": 2}


def directions(
    model: str, energy_ev: np.ndarray, uniforms: Sequence[np.ndarray], g: np.ndarray
) -> np.ndarray:
    """Return unit vectors ``(3, N)`` at the angle of the model about ``g`` (isotropic: any)."""
    first, second = uniforms
    if model == "vahedi_surendra":
        small = energy_ev < 1.0e-6
        safe = np.where(small, 1.0, energy_ev)
        cosine = (2.0 + safe - 2.0 * (1.0 + safe) ** first) / safe
        cosine = np.where(small, 1.0 - 2.0 * first, cosine)
    elif model == "okhrimovskyy":
        scaled = 4.0 * energy_ev / HARTREE_EV
        xi = scaled / (1.0 + scaled)
        cosine = 1.0 - 2.0 * first * (1.0 - xi) / (1.0 + xi * (1.0 - 2.0 * first))
    else:
        cosine = 1.0 - 2.0 * first
    cosine = np.clip(cosine, -1.0, 1.0)
    sine = np.sqrt(1.0 - cosine**2)
    a, b = sine * np.cos(2.0 * np.pi * second), sine * np.sin(2.0 * np.pi * second)
    if model == "isotropic":
        return np.stack([a, b, cosine])
    # e1 = axis x g / |axis x g|, axis the coordinate axis least aligned with g
    axis = np.zeros_like(g)
    axis[0] = np.abs(g[0]) <= 0.9
    axis[1] = 1.0 - axis[0]
    e1 = np.cross(axis, g, axis=0)
    e1 /= np.linalg.norm(e1, axis=0)
    return cosine * g + a * e1 + b * np.cross(g, e1, axis=0)


def secondary_fraction(
    sharing: str, width: float, residual: np.ndarray, uniform: np.ndarray
) -> np.ndarray:
    """Return the fraction of the energy ``residual`` that the secondary electron gets."""
    if sharing == "equal":
        return np.full(residual.shape, 0.5)
    if sharing == "uniform":
        return uniform
    safe = np.where(residual > 0.0, residual, 1.0)
    fraction = width * np.tan(uniform * np.arctan(safe / (2.0 * width))) / safe
    return np.where(residual > 0.0, fraction, 0.0)
