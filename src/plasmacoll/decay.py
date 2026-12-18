"""Unimolecular decay in flight: cluster ions that break into a smaller ion and a neutral.

The ion beam of an ionic-liquid electrospray source holds the liquid's single ions and
their clusters with neutral ion pairs, ``[(C A)_n C]^+`` for a cation ``C`` and an anion
``A`` (``[(C A)_n A]^-`` in negative mode). The clusters are metastable: a dimer
``[(C A) C]^+`` breaks into ``C^+`` and the neutral pair ``C A``, inside the acceleration
region and beyond it. A `Decay` is one such channel, ``parent -> ion + neutral``, with
a first-order rate: the parent survives a time ``t`` in a constant field with probability
``exp(-k t)``. The rate may grow with the field, as the field lowers the barrier of the
breakup (Coles and Lozano): ``k(E) = exp(gamma |E| / T) / tau``, with ``tau`` the
lifetime without field, ``gamma`` the lowering of the barrier per unit field and ``T`` the
effective temperature of the cluster.

The products keep the parent's velocity: the energy released by the breakup (meV)
is neglected against the beam's (keV), so momentum and mass are conserved exactly and
the ion leaves with the share ``m_ion / m_parent`` of the parent's kinetic energy (the
energy deficit seen in retarding-potential measurements of fragments born before the
end of the acceleration). `Decay.decay_markers` is the step of a particle code;
`Decay.survival` and `Decay.event_times` serve a trajectory tracer.

`IonicLiquid` names and weighs the clusters of a liquid and builds the decays of its
``n``-mers; `EMI_BF4`, `EMI_IM` and `BMI_I` are common propellants.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cunumpy as xp
import numpy as np
from methodcard import Rule, method
from plasma_params.units import convert_units, unit_field

from plasmacoll._types import Array
from plasmacoll.constants import ATOMIC_MASS
from plasmacoll.markers import MarkerSet

__all__ = ["BMI_I", "EMI_BF4", "EMI_IM", "Decay", "DecayResult", "IonicLiquid"]


def _decay_rules() -> dict:
    """The SymPy rules of the decay rate and survival (for the tests)."""
    import sympy

    field, tau, gamma, temperature, time = sympy.symbols(
        "field tau gamma temperature time", positive=True
    )

    def rate(field, tau, gamma, temperature):
        decay = Decay("D+", "M+", "N", 300.0, 100.0, tau, gamma, temperature)
        return float(decay.rate(np.array([field]))[0])

    def survival(field, tau, gamma, temperature, time):
        decay = Decay("D+", "M+", "N", 300.0, 100.0, tau, gamma, temperature)
        return float(decay.survival(np.array([time]), np.array([field]))[0])

    k = sympy.exp(gamma * field / temperature) / tau
    ranges = {
        "field": (0.0, 2.0e9),
        "tau": (1e-7, 1e-5),
        "gamma": (0.0, 2e-11),
        "temperature": (0.05, 0.2),
    }
    return {
        "rate": Rule(k, implementation=rate, ranges=ranges),
        "survival": Rule(
            sympy.exp(-k * time),
            implementation=survival,
            ranges=ranges | {"time": (0.0, 1e-5)},
        ),
    }


@dataclass(frozen=True)
class DecayResult:
    """What `Decay.decay_markers` did in one step.

    Attributes:
        decayed: The number of markers that decayed.
        weight: Their total weight (physical particles).
    """

    decayed: int
    weight: float


@method(
    equations={
        "rate": r"k(E) = \frac{1}{\tau}\, e^{\gamma |E| / T}",
        "survival": r"P(t) = e^{-k t}, \qquad P = \exp\Big(-\sum_i k(E_i)\, \Delta t_i\Big) \text{ along a path}",
        "products": r"\mathbf v_\mathrm{ion} = \mathbf v_\mathrm{neutral} = \mathbf v, \qquad m_\mathrm{neutral} = m - m_\mathrm{ion}, \qquad \frac{K_\mathrm{ion}}{K} = \frac{m_\mathrm{ion}}{m}",
        "events": r"\int_0^{t_e} k\big(E(t)\big)\, dt = -\ln u, \quad u \sim U(0, 1]",
    },
    assumptions=(
        r"first order in the parent: a constant probability per unit time at a given field strength $|E|$; $\tau$ the lifetime without field, $\gamma$ the lowering of the barrier per unit field (eV per V/m), $T$ the effective temperature of the cluster (eV)",
        r"the rate is in the parent's rest frame, here the laboratory's (ions of keV, $v/c \sim 10^{-4}$)",
        r"the products keep the parent's velocity: the released energy (meV) is neglected, so mass and momentum are conserved exactly; a marker decays as a whole, with probability $1 - e^{-k\Delta t}$ over a step, exact for a field constant over it",
    ),
    references=(
        "[Coles and Lozano, Chem. Phys. 2013 (field-induced fragmentation of ionic-liquid clusters)](https://doi.org/10.1016/j.chemphys.2013.03.013)",
        "[Lozano and Martínez-Sánchez, J. Colloid Interface Sci. 282, 415 (2005)](https://doi.org/10.1016/j.jcis.2004.08.132)",
    ),
    symbolic=_decay_rules,
)
@dataclass(frozen=True)
class Decay:
    """One decay channel in flight, ``parent -> ion + neutral``, at a first-order rate.

    The masses are in u and take Quantities or strings, as the lifetime (s), the
    barrier lowering (eV per V/m, e.g. ``"0.5 eV nm / V"``) and the temperature (eV)
    do. With ``barrier_lowering=0`` the rate is ``1 / lifetime`` whatever the field.

    Example:
        A dimer of EMI-BF4 that breaks into EMI+ and a neutral pair with a lifetime
        of 1 µs without field::

            dimer = EMI_BF4.fragmentation(1, lifetime="1 us")
            dimer.ion_energy_fraction  # 0.36
    """

    parent: str
    ion: str
    neutral: str
    parent_mass: float = unit_field("u")
    ion_mass: float = unit_field("u")
    lifetime: float = unit_field("s")
    barrier_lowering: float = unit_field("eV m / V", 0.0)
    temperature: float = unit_field("eV", 0.1)
    name: str = ""

    def __post_init__(self) -> None:
        """Convert the units and check the channel."""
        convert_units(self)
        if not 0.0 < self.ion_mass < self.parent_mass:
            raise ValueError("a decay needs 0 < ion_mass < parent_mass")
        if not self.lifetime > 0.0:
            raise ValueError("the lifetime must be positive")
        if self.barrier_lowering < 0.0:
            raise ValueError("barrier_lowering must be >= 0")
        if not self.temperature > 0.0:
            raise ValueError("the temperature must be positive")
        if not self.name:
            object.__setattr__(
                self, "name", f"{self.parent} -> {self.ion} + {self.neutral}"
            )

    @property
    def neutral_mass(self) -> float:
        """The mass of the neutral fragment in u."""
        return self.parent_mass - self.ion_mass

    @property
    def ion_energy_fraction(self) -> float:
        """The share of the parent's kinetic energy the ion keeps, ``m_ion / m_parent``."""
        return self.ion_mass / self.parent_mass

    @property
    def masses_kg(self) -> tuple[float, float, float]:
        """The parent's, the ion's and the neutral's mass in kg."""
        return (
            self.parent_mass * ATOMIC_MASS,
            self.ion_mass * ATOMIC_MASS,
            self.neutral_mass * ATOMIC_MASS,
        )

    def rate(self, field_strength: Any = 0.0) -> Array:
        """The decay rate in 1/s at the field strengths ``|E|`` (V/m), elementwise."""
        field = xp.abs(xp.asarray(field_strength, dtype=float))
        return xp.exp(self.barrier_lowering * field / self.temperature) / self.lifetime

    def survival(self, times: Any, field_strength: Any = 0.0) -> Array:
        """The probability that a parent survives ``times`` (s) at constant fields (V/m)."""
        return xp.exp(-self.rate(field_strength) * xp.asarray(times, dtype=float))

    def depth(self, steps: Any, field_strength: Any = 0.0) -> Array:
        """The decay depth ``sum_i k(E_i) dt_i`` of paths of steps ``dt_i`` (s).

        ``steps`` and ``field_strength`` broadcast; the sum runs over the last axis.
        A parent survives the path with probability ``exp(-depth)``.
        """
        return xp.sum(
            self.rate(field_strength) * xp.asarray(steps, dtype=float), axis=-1
        )

    def event_times(
        self,
        times: Any,
        field_strength: Any,
        uniform: Any,
    ) -> Array:
        """The decay times of paths sampled at ``times`` (s) with fields (V/m) there.

        ``times`` and ``field_strength`` are ``(n, m)``: ``m`` samples along each of
        ``n`` paths, the rate linear between them. A path decays where its depth
        reaches ``-ln u`` for its ``uniform`` number ``u`` in (0, 1]; ``nan`` where it
        survives the whole path.
        """
        times = np.asarray(times, dtype=float)
        rate = np.asarray(xp.to_numpy(self.rate(field_strength)), dtype=float)
        rate = np.broadcast_to(rate, times.shape)
        dt = np.diff(times, axis=-1)
        # the depth at the samples, trapezoidal: exact for a rate linear between them
        cumulative = np.concatenate(
            [
                np.zeros(times.shape[:-1] + (1,)),
                np.cumsum(0.5 * (rate[..., 1:] + rate[..., :-1]) * dt, axis=-1),
            ],
            axis=-1,
        )
        target = np.broadcast_to(
            -np.log(np.asarray(uniform, dtype=float)), times.shape[:-1]
        )
        # the step in which each depth is reached: j with cumulative[j-1] < goal <= cumulative[j]
        j = np.sum(cumulative < target[..., None], axis=-1)
        survives = j >= times.shape[-1]
        j = np.clip(j, 1, times.shape[-1] - 1)

        def at(array, index):
            return np.take_along_axis(array, index[..., None], axis=-1)[..., 0]

        k0, k1 = at(rate, j - 1), at(rate, j)
        h = at(dt, j - 1)
        need = target - at(cumulative, j - 1)
        slope = (k1 - k0) / np.where(h > 0.0, h, 1.0)
        # the root of k0 s + slope s^2 / 2 = need, in the form without cancellation
        s = 2.0 * need / (k0 + np.sqrt(np.maximum(k0 * k0 + 2.0 * slope * need, 0.0)))
        result = at(times, j - 1) + np.clip(s, 0.0, h)
        result = np.where(target <= 0.0, times[..., 0], result)
        return np.where(survives, np.nan, result)

    def decay_markers(
        self,
        parents: MarkerSet,
        ions: MarkerSet,
        neutrals: MarkerSet | None,
        dt: float,
        field_strength: Any = 0.0,
        rng: Any = None,
    ) -> DecayResult:
        """Decay the ``parents`` markers over a step ``dt`` (s) at their fields ``|E|``.

        A marker decays as a whole with probability ``1 - exp(-k dt)``; it leaves
        ``parents`` and an ion marker (and a neutral one, unless ``neutrals`` is None)
        with its position, velocity and weight joins ``ions`` (``neutrals``).
        ``field_strength`` is a scalar or one value per marker (V/m); ``rng`` a
        generator of the active backend (``plasmacoll.mcc.make_rng``).
        """
        if rng is None:
            from plasmacoll.mcc import make_rng

            rng = make_rng()
        weights = parents.weights
        count = int(weights.shape[0])
        if count == 0:
            return DecayResult(0, 0.0)
        probability = 1.0 - xp.exp(
            -self.rate(
                xp.broadcast_to(xp.asarray(field_strength, dtype=float), (count,))
            )
            * float(dt)
        )
        decays = rng.random(count) < probability
        number = int(xp.sum(decays))
        if number == 0:
            return DecayResult(0, 0.0)
        positions = parents.positions[decays].copy()
        velocities = parents.velocities[decays].copy()
        weight = parents.weights[decays].copy()
        total = float(xp.sum(weight))
        parents.remove(decays)
        ions.add(positions, velocities, weight)
        if neutrals is not None:
            neutrals.add(positions.copy(), velocities.copy(), weight.copy())
        return DecayResult(number, total)


@dataclass(frozen=True)
class IonicLiquid:
    """An ionic liquid ``C A``: the names and masses of its cluster ions and their decays.

    The positive ``n``-mer is ``[(C A)_n C]^+``, the negative one ``[(C A)_n A]^-``;
    ``n = 0`` is the single ion. Masses in u (also Quantities or strings).
    """

    name: str
    cation: str
    anion: str
    cation_mass: float = unit_field("u")
    anion_mass: float = unit_field("u")

    def __post_init__(self) -> None:
        """Convert the units."""
        convert_units(self)
        if not (self.cation_mass > 0.0 and self.anion_mass > 0.0):
            raise ValueError("the ion masses must be positive")

    @property
    def pair_mass(self) -> float:
        """The mass of a neutral pair ``C A`` in u."""
        return self.cation_mass + self.anion_mass

    @property
    def pair(self) -> str:
        """The name of the neutral pair."""
        return f"{self.cation}-{self.anion}"

    def _check(self, n: int, polarity: int) -> None:
        if polarity not in (1, -1):
            raise ValueError("polarity is +1 or -1")
        if n < 0 or int(n) != n:
            raise ValueError("n is a non-negative integer")

    def cluster(self, n: int, polarity: int = 1) -> str:
        """The name of the ``n``-mer ion: ``EMI+``, ``(EMI-BF4)EMI+``, ``(EMI-BF4)2BF4-``."""
        self._check(n, polarity)
        ion = f"{self.cation}+" if polarity > 0 else f"{self.anion}-"
        if n == 0:
            return ion
        count = "" if n == 1 else str(n)
        return f"({self.pair}){count}{ion}"

    def cluster_mass(self, n: int, polarity: int = 1) -> float:
        """The mass of the ``n``-mer ion in u."""
        self._check(n, polarity)
        single = self.cation_mass if polarity > 0 else self.anion_mass
        return n * self.pair_mass + single

    def fragmentation(
        self,
        n: int,
        lifetime: Any,
        polarity: int = 1,
        barrier_lowering: Any = 0.0,
        temperature: Any = 0.1,
    ) -> Decay:
        """The decay of the ``n``-mer (``n >= 1``) into the ``(n - 1)``-mer and a pair."""
        self._check(n, polarity)
        if n < 1:
            raise ValueError("a single ion does not fragment")
        return Decay(
            self.cluster(n, polarity),
            self.cluster(n - 1, polarity),
            self.pair,
            self.cluster_mass(n, polarity),
            self.cluster_mass(n - 1, polarity),
            lifetime,
            barrier_lowering,
            temperature,
        )


#: 1-ethyl-3-methylimidazolium tetrafluoroborate (EMI+ C6H11N2, BF4-).
EMI_BF4 = IonicLiquid("EMI-BF4", "EMI", "BF4", 111.17, 86.81)
#: 1-ethyl-3-methylimidazolium bis(trifluoromethylsulfonyl)imide (Im- = (CF3SO2)2N).
EMI_IM = IonicLiquid("EMI-Im", "EMI", "Im", 111.17, 280.15)
#: 1-butyl-3-methylimidazolium iodide (BMI+ C8H15N2, I-).
BMI_I = IonicLiquid("BMI-I", "BMI", "I", 139.22, 126.90)
