"""Selected ME450 device properties. Use only on the verified receiver's TCP control path.

Wire definitions and allowed values: OrbbecSDK_v2 f5d5993 (see docs/lidar_properties.md).
The setter never sends a reboot, apply, save, motor speed or MEMS tuning command.
"""

import math
import struct
from dataclasses import dataclass

from .me450_udp import DeviceRejected, command

SUPPORTED_FW = {"1.0.0.6", "1.0.0.7"}


class InvalidSetting(ValueError):
    """No write was attempted."""


class ReadbackMismatch(RuntimeError):
    """The device acknowledged a write but the requested setting was not confirmed."""


@dataclass(frozen=True)
class Property:
    get: int
    unit: str = ""
    encoding: str = ">i"
    setter: int | None = None
    choices: tuple[str, ...] = ()


FIELDS = {
    "model": Property(0x020A, encoding="text"),
    "firmware": Property(0x020B, encoding="text"),
    "repetitive_scan_mode": Property(
        0x0274, setter=0x0173, choices=("Non-repetitive", "Repetitive ×1", "Repetitive ×2", "Repetitive ×4")
    ),
    "tail_filter_level": Property(0x0218, setter=0x0111, choices=("Off", "1", "2", "3", "4", "5")),
    "scan_speed": Property(0x0205, "rpm"),
    "motor_spin_speed": Property(0x0210, "raw"),
    "warning_info": Property(0x020E, "bitmask"),
    "mems_fov": Property(0x0270, "°", "<f"),
    "mems_frequency": Property(0x0271, "Hz", "<f"),
    "mcu_temperature_raw": Property(0x0211, "raw"),
    "apd_temperature_raw": Property(0x0215, "raw"),
}


def _read(tcp, spec):
    data = command(tcp, spec.get)
    if spec.encoding == "text":
        value = data.rstrip(b"\0")
        if not value:
            raise ValueError(f"Empty string from {spec.get:#06x}")
        return value.decode("ascii")
    if len(data) != 4:
        raise ValueError(f"Invalid payload length from {spec.get:#06x}")
    (value,) = struct.unpack(spec.encoding, data)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite value from {spec.get:#06x}")
    return value


def _row(name, value, firmware, error=None):
    spec = FIELDS[name]
    reason = None
    if spec.setter is not None:
        if not firmware or firmware.removeprefix("V") not in SUPPORTED_FW:
            reason = "Firmware outside verified SDK profile"
        elif value not in range(len(spec.choices)):
            reason = "Current register outside documented range"
    return dict(
        name=name,
        value=value,
        unit=spec.unit,
        writable=bool(spec.setter and not reason and not error),
        min=0 if spec.setter else None,
        max=len(spec.choices) - 1 if spec.setter else None,
        step=1 if spec.setter else None,
        choices=list(spec.choices) or None,
        reason=reason,
        error=error,
    )


def read_properties(tcp):
    """Explicit refresh only. Never continue on a malformed or interrupted response."""
    result = []
    firmware = None
    for name, spec in FIELDS.items():
        try:
            value = _read(tcp, spec)
        except DeviceRejected as e:
            if name == "model":
                raise
            result.append(_row(name, None, firmware, str(e)))
            continue
        if name == "model" and value != "ME450":
            raise ValueError("Unexpected device model")
        if name == "firmware":
            firmware = value
        result.append(_row(name, value, firmware))
    return result


def validate_setting(name: str, value: int):
    spec = FIELDS.get(name)
    if not spec or spec.setter is None:
        raise InvalidSetting(f"Unknown or read-only setting: {name}")
    if type(value) is not int or value not in range(len(spec.choices)):
        raise InvalidSetting(f"{name} expects an integer from 0 to {len(spec.choices) - 1}")
    return spec


def write_property(tcp, name: str, value: int):
    """Single guarded change. Never replay a write after an ambiguous outcome."""
    spec = validate_setting(name, value)
    if _read(tcp, FIELDS["model"]) != "ME450":
        raise InvalidSetting("Unexpected device model")
    firmware = _read(tcp, FIELDS["firmware"])
    current = _row(name, _read(tcp, spec), firmware)
    if not current["writable"]:
        raise InvalidSetting(current["reason"])
    if current["value"] == value:
        return current
    command(tcp, spec.setter, struct.pack(">i", value))
    try:
        observed = _read(tcp, spec)
    except DeviceRejected as exc:
        raise ReadbackMismatch(f"{name} acknowledged but readback refused") from exc
    if observed != value:
        raise ReadbackMismatch(f"{name} acknowledged {value} but returned {observed}")
    return _row(name, observed, firmware)


def fake_properties():
    """Synthetic controls for --fake. Never represent these values as live hardware."""
    return [
        _row(name, value, "1.0.0.6")
        for name, value in (
            ("model", "ME450"),
            ("firmware", "1.0.0.6"),
            ("repetitive_scan_mode", 0),
            ("tail_filter_level", 0),
            ("scan_speed", 1200),
        )
    ]
