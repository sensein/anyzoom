"""Byte sizes written as text in configs ("2TB", "512MiB") and physical units for voxel sizes."""

from __future__ import annotations

import re

_BYTE_UNITS = {
    "": 1, "b": 1,
    "kb": 10**3, "mb": 10**6, "gb": 10**9, "tb": 10**12, "pb": 10**15,
    "kib": 2**10, "mib": 2**20, "gib": 2**30, "tib": 2**40, "pib": 2**50,
}


def parse_bytes(value: float | str) -> int:
    """Parse 2TB, 1.5 TB, 512MiB or a plain number of bytes. Decimal units are powers of 10, binary ones of 2."""
    if isinstance(value, bool):
        raise ValueError(f"not a byte size: {value!r}")
    if isinstance(value, (int, float)):
        return int(value)
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*", str(value))
    if not m or m.group(2).lower() not in _BYTE_UNITS:
        raise ValueError(f"not a byte size: {value!r}")
    return int(float(m.group(1)) * _BYTE_UNITS[m.group(2).lower()])


def format_bytes(n: float) -> str:
    for unit, size in (("TB", 10**12), ("GB", 10**9), ("MB", 10**6), ("kB", 10**3)):
        if abs(n) >= size:
            return f"{n / size:.2f} {unit}"
    return f"{int(n)} B"


# OME-NGFF space units to micrometres.
_LENGTH_UM = {
    "angstrom": 1e-4, "nanometer": 1e-3, "micrometer": 1.0, "millimeter": 1e3, "centimeter": 1e4, "meter": 1e6,
    "nm": 1e-3, "um": 1.0, "µm": 1.0, "mm": 1e3, "cm": 1e4, "m": 1e6,
}


def length_to_um(unit: str | None) -> float:
    """Factor from an NGFF axis unit to micrometres. A missing unit is taken as micrometres."""
    if not unit:
        return 1.0
    try:
        return _LENGTH_UM[unit.lower()]
    except KeyError as exc:
        raise ValueError(f"unknown length unit {unit!r}") from exc
