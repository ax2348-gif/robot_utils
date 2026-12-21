"""Script the real TCP framing, never contact a live sensor."""

import struct

import pytest

from robot_utils.nodes.lidar import properties as p
from robot_utils.nodes.lidar.me450_udp import DeviceRejected, crc


def number(value):
    return struct.pack(">i", value)


class Control:
    def __init__(self, **overrides):
        self.values = {
            0x20A: b"ME450\0\0",
            0x20B: b"1.0.0.6\0",
            0x274: number(0),
            0x218: number(2),
            0x205: number(1200),
            0x210: number(1199),
            0x20E: number(1),
            0x270: struct.pack("<f", 59.5),
            0x271: struct.pack("<f", 1100),
            0x211: number(3021),
            0x215: number(3170),
        }
        for name, payload in overrides.items():
            self.values[p.FIELDS[name].get] = payload
        self.calls = []
        self.reply = b""
        self.bad_crc = None
        self.ignore_set = False

    def sendall(self, request):
        assert not self.reply
        magic, version, size, op, flags = struct.unpack("!HBHHH", request[:9])
        assert (magic, version, size, flags) == (510, 1, len(request) - 10, 0)
        assert request[-1:] == crc(request[:-1])
        data = request[9:-1]
        self.calls.append((op, data))
        if op in (0x173, 0x111):
            if not self.ignore_set:
                self.values[{0x173: 0x274, 0x111: 0x218}[op]] = data
            payload = b""
        else:
            assert data == b""
            payload = self.values[op]
        err = 0 if payload is not None else 4
        payload = payload or b""
        packet = struct.pack("!HBHHBB", 510, 1, len(payload), op, 1, err) + payload
        self.reply = packet + bytes([crc(packet)[0] ^ int(op == self.bad_crc)])

    def recv(self, size):
        chunk, self.reply = self.reply[:size], self.reply[size:]
        return chunk


def test_refresh():
    tcp = Control(mcu_temperature_raw=None)
    rows = {r["name"]: r for r in p.read_properties(tcp)}
    assert {k for k, v in rows.items() if v["writable"]} == {"repetitive_scan_mode", "tail_filter_level"}
    assert rows["repetitive_scan_mode"]["choices"][3] == "Repetitive ×4"
    assert rows["tail_filter_level"]["max"] == 5
    assert rows["scan_speed"]["value"] == 1200
    assert rows["mems_fov"]["value"] == 59.5
    assert rows["mems_frequency"]["value"] == 1100
    assert rows["mcu_temperature_raw"]["error"]
    assert rows["apd_temperature_raw"]["value"] == 3170
    assert all(op >= 0x200 and not data for op, data in tcp.calls)


@pytest.mark.parametrize(
    "name,val",
    [
        ("scan_speed", 1200),
        ("repetitive_scan_mode", 4),
        ("unknown", 1),
        ("tail_filter_level", -1),
        ("tail_filter_level", 6),
        ("tail_filter_level", True),
        ("tail_filter_level", 2.0),
        ("tail_filter_level", "1"),
    ],
)
def test_invalid(name, val):
    tcp = Control()
    with pytest.raises(p.InvalidSetting):
        p.write_property(tcp, name, val)
    assert not tcp.calls


@pytest.mark.parametrize(
    "name,get,set_op,val", [("repetitive_scan_mode", 0x274, 0x173, 3), ("tail_filter_level", 0x218, 0x111, 5)]
)
def test_set_and_confirm(name, get, set_op, val):
    tcp = Control()
    assert p.write_property(tcp, name, val)["value"] == val
    assert tcp.calls == [(0x20A, b""), (0x20B, b""), (get, b""), (set_op, number(val)), (get, b"")]
    tcp.calls.clear()
    p.write_property(tcp, name, val)
    assert len(tcp.calls) == 3 and all(op >= 0x200 for op, _ in tcp.calls)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(model=b"SL450"),
        dict(firmware=b"1.0.0.5"),
        dict(firmware=None),
        dict(tail_filter_level=number(8)),
        dict(tail_filter_level=None),
    ],
)
def test_guard(kwargs):
    tcp = Control(**kwargs)
    with pytest.raises((p.InvalidSetting, DeviceRejected)):
        p.write_property(tcp, "tail_filter_level", 3)
    assert all(op >= 0x200 for op, _ in tcp.calls)
    if "model" not in kwargs:
        row = next(r for r in p.read_properties(tcp) if r["name"] == "tail_filter_level")
        assert not row["writable"] and (row["reason"] or row["error"])


def test_mismatch_is_not_replayed():
    tcp = Control()
    tcp.ignore_set = True
    with pytest.raises(p.ReadbackMismatch):
        p.write_property(tcp, "tail_filter_level", 1)
    assert tcp.calls.count((0x111, number(1))) == 1


@pytest.mark.parametrize("payload", [b"", b"\x01", struct.pack("<f", float("nan"))])
def test_invalid_reply_stops_refresh(payload):
    tcp = Control(mems_fov=payload)
    with pytest.raises(ValueError):
        p.read_properties(tcp)
    assert tcp.calls[-1] == (0x270, b"")


def test_corrupt_rejection_stops_refresh():
    tcp = Control(repetitive_scan_mode=None)
    tcp.bad_crc = 0x274
    with pytest.raises(ValueError, match="CRC"):
        p.read_properties(tcp)
    assert tcp.calls[-1] == (0x274, b"")


def test_fake_isolated():
    p.fake_properties()[2]["value"] = 3
    assert p.fake_properties()[2]["value"] == 0


def test_observed_firmware_prefix():
    tcp = Control(firmware=b"V1.0.0.7")
    assert {row["name"] for row in p.read_properties(tcp) if row["writable"]} == {
        "tail_filter_level",
        "repetitive_scan_mode",
    }
    assert p.write_property(tcp, "repetitive_scan_mode", 1)["value"] == 1
