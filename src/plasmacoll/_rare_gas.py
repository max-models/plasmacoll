"""What the process sets of the rare gases share (`plasmacoll.argon`, `plasmacoll.xenon`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from plasmacoll._types import PathLikeStr
from plasmacoll.cross_sections import (
    CrossSection,
    LXCatProcess,
    elastic_from_lxcat,
    read_lxcat,
)
from plasmacoll.process import CollisionProcess


def lxcat_blocks(
    lxcat: Sequence[LXCatProcess] | PathLikeStr, target: str | None = None
) -> list[LXCatProcess]:
    """Return the blocks of a file or a list, only those of ``target`` if given."""
    processes = (
        lxcat
        if isinstance(lxcat, Sequence) and not isinstance(lxcat, str)
        else read_lxcat(lxcat)
    )
    return [p for p in processes if target is None or p.target == target]


def ionization_blocks(
    blocks: Sequence[LXCatProcess], target: str
) -> list[LXCatProcess]:
    """Return the ``IONIZATION`` blocks; a `KeyError` if there is none."""
    ionizations = [p for p in blocks if p.kind == "IONIZATION"]
    if not ionizations:
        raise KeyError(f"No LXCat IONIZATION block for target {target!r}")
    return ionizations


def elastic_and_excitations(
    blocks: Sequence[LXCatProcess], *, background: str, target: str
) -> list[CollisionProcess]:
    """Return the elastic process and one excitation per ``EXCITATION`` block."""
    result = [
        CollisionProcess(
            kind="elastic",
            background=background,
            cross_section=elastic_from_lxcat(blocks, target=target),
            name="elastic",
            energy_frame="lab",
        )
    ]
    excitations = [p for p in blocks if p.kind == "EXCITATION"]
    for number, process in enumerate(excitations):
        result.append(
            CollisionProcess(
                kind="excitation",
                background=background,
                cross_section=process.cross_section,
                name=f"excitation_{number}:{process.product or process.threshold}",
                energy_frame="lab",
            )
        )
    return result


def _ion_tables_from_lxcat(
    processes: Sequence[LXCatProcess], target: str
) -> dict[str, CrossSection]:
    tables = {}
    for key, kind in (("isotropic", "ISOTROPIC"), ("backscatter", "BACKSCAT")):
        matches = [p for p in processes if p.kind == kind and p.target == target]
        if not matches:
            raise KeyError(f"No LXCat {kind} block for target {target!r}")
        tables[key] = matches[0].cross_section
    return tables


def ion_processes(
    cross_sections: Mapping[str, CrossSection] | Sequence[LXCatProcess] | PathLikeStr,
    *,
    background: str,
    neutral: str | None,
    prefix: str,
) -> list[CollisionProcess]:
    """Return the isotropic and the backscatter process of an ion in its own gas.

    ``cross_sections`` is a mapping with the keys ``"isotropic"`` and
    ``"backscatter"``, or the LXCat blocks (or their file) of these kinds.
    """
    tables = (
        cross_sections
        if isinstance(cross_sections, Mapping)
        else _ion_tables_from_lxcat(lxcat_blocks(cross_sections), background)
    )
    missing = {"isotropic", "backscatter"} - set(tables)
    if missing:
        raise KeyError(f"Missing cross sections for {sorted(missing)}")
    return [
        CollisionProcess(
            kind="elastic",
            background=background,
            cross_section=tables["isotropic"],
            name=f"{prefix}_isotropic",
            energy_frame="center_of_mass",
        ),
        CollisionProcess(
            kind="backscatter",
            background=background,
            cross_section=tables["backscatter"],
            name=f"{prefix}_backscatter",
            energy_frame="center_of_mass",
            products={} if neutral is None else {"neutral": neutral},
        ),
    ]
