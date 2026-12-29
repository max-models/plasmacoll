"""The random numbers of the Pyccel kernels, drawn where they are used (see ``draws.cuh``).

Philox4x32-10 of Salmon et al. (SC'11) maps ``(seed, cell, counter)`` to four words of 32
random bits, the same as `cunumpy.rng.philox_uniform2` and the C++ and CUDA versions.
"""

# mypy: ignore-errors


def random_bits(seed: int, cell: int, counter: int) -> tuple[int, int, int, int]:
    """Return four words of 32 random bits for a counter of a cell.

    The integers are signed and have 64 bits, so the 64-bit products are built from
    halves: ``m c = (m c_high) 2^16 + m c_low``.
    """
    mask = 4294967295
    c0 = counter & mask
    c1 = counter >> 32
    c2 = cell & mask
    c3 = cell >> 32
    key0 = seed & mask
    key1 = seed >> 32
    for _ in range(10):
        low = 3528531795 * (c0 & 65535)
        middle = 3528531795 * (c0 >> 16) + (low >> 16)
        high0 = middle >> 16
        low0 = ((middle & 65535) << 16) | (low & 65535)
        low = 3449720151 * (c2 & 65535)
        middle = 3449720151 * (c2 >> 16) + (low >> 16)
        high1 = middle >> 16
        low1 = ((middle & 65535) << 16) | (low & 65535)
        c0 = high1 ^ c1 ^ key0
        c1 = low1
        c2 = high0 ^ c3 ^ key1
        c3 = low0
        key0 = (key0 + 2654435769) & mask
        key1 = (key1 + 3144134277) & mask
    return c0, c1, c2, c3


def to_uniform(high: int, low: int) -> float:
    """Return a double in [0, 1) with 53 random bits from two words."""
    return ((high << 21) | (low >> 11)) * 1.1102230246251565e-16
