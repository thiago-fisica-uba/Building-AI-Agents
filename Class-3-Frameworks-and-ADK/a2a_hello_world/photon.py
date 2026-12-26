"""Photon quantities: the domain logic served by the agent.

The three quantities are linked by E = h f and c = lambda f, with the exact SI
values of c, h and e fixed in 2019.
"""

import math
import re
from dataclasses import astuple, dataclass

SPEED_OF_LIGHT = 299_792_458.0  # m / s
PLANCK = 6.626_070_15e-34  # J s
ELEMENTARY_CHARGE = 1.602_176_634e-19  # C, equal to one electronvolt in joules

WAVELENGTH_UNITS = {"nm": 1e-9, "um": 1e-6}  # metres
FREQUENCY_UNITS = {"GHz": 1e9, "THz": 1e12}  # hertz
ENERGY_UNITS = {"eV": 1.0, "keV": 1e3}  # electronvolts
UNITS = (*WAVELENGTH_UNITS, *FREQUENCY_UNITS, *ENERGY_UNITS)

_UNIT_PATTERN = rf"(?:{'|'.join(UNITS)})(?!\w)"
# A number must not continue a word, so the 2 in "H2O" is not read as a value.
# The unit belongs to the number only if it follows it directly: in "532 nm in eV"
# the quantity is 532 nm, and eV is the unit asked for.
_QUANTITY = re.compile(
    rf"(?<![\w.])([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?:\s*({_UNIT_PATTERN}))?"
)
_UNIT = re.compile(rf"\b{_UNIT_PATTERN}")
_MICRO = re.compile("[\N{MICRO SIGN}\N{GREEK SMALL LETTER MU}]")


@dataclass(frozen=True)
class Photon:
    """A photon in vacuum."""

    wavelength_nm: float
    frequency_thz: float
    energy_ev: float


def photon_from(value: float, unit: str) -> Photon:
    """Return the photon whose wavelength, frequency or energy is `value` `unit`.

    Raises:
        ValueError: if the unit is unknown, or if the value is not positive or is
            so extreme that a result leaves the floating-point range.
    """
    if value <= 0:
        raise ValueError(f"{value:g} {unit} is not a positive quantity")
    if unit in WAVELENGTH_UNITS:
        frequency = SPEED_OF_LIGHT / WAVELENGTH_UNITS[unit] / value
    elif unit in FREQUENCY_UNITS:
        frequency = value * FREQUENCY_UNITS[unit]
    elif unit in ENERGY_UNITS:
        frequency = value * ENERGY_UNITS[unit] * ELEMENTARY_CHARGE / PLANCK
    else:
        raise ValueError(f"unknown unit {unit!r}")
    if frequency == 0:
        raise ValueError(f"{value:g} {unit} is outside the representable range")
    photon = Photon(
        wavelength_nm=SPEED_OF_LIGHT / frequency * 1e9,
        frequency_thz=frequency / 1e12,
        energy_ev=PLANCK * frequency / ELEMENTARY_CHARGE,
    )
    if not all(math.isfinite(item) and item > 0 for item in astuple(photon)):
        raise ValueError(f"{value:g} {unit} is outside the representable range")
    return photon


def read_quantity(messages: list[str]) -> tuple[float | None, str | None]:
    """Read a value and a unit from the user's messages, oldest first.

    The two may arrive in different turns ("532", then "nm"); the most recent
    mention of each one is kept. Either element is None while it is missing.

    Raises:
        ValueError: if a single message contains more than one number.
    """
    value: float | None = None
    unit: str | None = None
    for text in messages:
        text = _MICRO.sub("u", text)
        quantities = _QUANTITY.findall(text)
        if len(quantities) > 1:
            raise ValueError("send one quantity per request")
        if quantities:
            number, attached_unit = quantities[0]
            value = float(number)
            unit = attached_unit or unit
        elif match := _UNIT.search(text):
            unit = match.group()
    return value, unit
