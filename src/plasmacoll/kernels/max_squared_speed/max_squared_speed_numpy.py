"""The ``max_squared_speed`` kernel with NumPy array operations."""

import numpy as np


def max_squared_speed(vx, vy, vz, result) -> None:
    """Write ``max(vx^2 + vy^2 + vz^2)`` (0 for no markers) to ``result[0]``."""
    x, y, z = (np.asarray(v, dtype=float) for v in (vx, vy, vz))
    result[0] = np.max(x * x + y * y + z * z, initial=0.0)
