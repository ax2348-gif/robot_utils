"""Synthetic ME450 packets and in-memory transports. No sensor or networking needed."""

import math
import struct
from threading import Event
from unittest.mock import MagicMock

import numpy as np
import pytest

from robot_utils.nodes.lidar import imu


def packet():
    data = bytearray(68)
    data[:9] = bytes.fromhex("4d5302f4eb90004401")
    struct.pack_into(">HBQB", data, 12, 65535, 0, 2**63 + 29, 2)
    struct.pack_into(">H", data, 33, 3150)
    struct.pack_into("<6f", data, 40, 90, -180, 0, 0, 0, 1)
    data[-4:] = bytes([254]) * 4
    return data


def test_sample():
    sample = imu.decode(packet(), "V1.0.0.7", 100, 333, 444)
    assert sample["frame_index"] == 65535
    assert sample["host_monotonic_ns"] == 444 and sample["host_time_ns"] == 333
    assert sample["sync_mode"] == 2
    assert sample["device_time_ns_raw"] == 2**63 + 29
    assert sample["accel_m_s2"] == [0, 0, 1]
    assert sample["gyro_rad_s"] == [math.pi / 2, -math.pi, 0]
    assert sample["temperature_c"] == 31.5
    sample = imu.decode(packet(), "1.0.0.6", 50, 333, 444)
    assert sample["accel_m_s2"] == [0, 0, 9.80665]
    assert sample["gyro_rad_s"] == [math.pi / 2, -math.pi, 0]


@pytest.mark.parametrize("offset", [0, 7, 8, 14, 66, 40])
def test_malformed(offset):
    data = packet()
    if offset == 40:
        struct.pack_into("<f", data, 40, float("nan"))
    else:
        data[offset] ^= 1
    with pytest.raises(ValueError):
        imu.decode(data, "1.0.0.7", 100, 1, 2)


def blob(matrix):
    return bytes(848) + np.asarray(matrix, dtype="<f8").tobytes()


def test_transform():
    m = np.array([[0, -1, 0, 15], [1, 0, 0, -30], [0, 0, 1, 4], [0, 0, 0, 1]])
    transform = imu.parse_calibration(blob(m))
    assert transform["rotation"] == m[:3, :3].tolist()
    assert transform["translation_m"] == [0.015, -0.03, 0.004]
    assert imu.parse_calibration(blob(m)[:-1]) is None
    assert imu.parse_calibration(blob(np.eye(4))) is None
    for bad in (-1, 2, math.nan):
        b = m.astype(float)
        b[2, 2] = bad
        assert imu.parse_calibration(blob(b)) is None


@pytest.fixture()
def transport(monkeypatch):
    tcp = MagicMock()
    tcp.fileno.return_value = 8
    tcp.getsockname.return_value = ("local", 2401)
    tcp.getpeername.return_value = ("device", 2401)
    udp = MagicMock()
    udp.__enter__.return_value = udp
    udp.getsockname.return_value = ("local", 55555)
    monkeypatch.setattr(imu.socket, "socket", lambda *_: udp)
    calls = []
    replies = {0x20B: b"V1.0.0.7\0", 0x223: struct.pack(">HH", 16, 2000), 0x224: None}

    def cmd(sock, op, data=b""):
        assert sock is tcp
        calls.append((op, int.from_bytes(data, "big")))
        value = replies.get(op, b"")
        if value is None:
            raise imu.DeviceRejected(op, 4)
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(imu, "command", cmd)
    return tcp, udp, replies, calls


def test_stream_and_cleanup(transport):
    tcp, udp, replies, calls = transport
    done = Event()

    def recv(_):
        if not queue:
            done.wait(0.01)
            raise TimeoutError
        return queue.pop(0)

    queue = [(packet(), ("foreign", 0)), (b"corrupt", ("device", 1)), (packet(), ("device", 2))]
    udp.recvfrom.side_effect = recv
    samples, errors, transforms = [], [], []

    def publish(sample):
        samples.append(sample)
        done.set()

    with imu.receiver(tcp, done, publish, errors.append, calibration=transforms.append):
        assert done.wait(1)
    assert len(samples) == 1 and not errors and not transforms
    assert calls == [(0x20B, 0), (0x223, 0), (0x224, 0), (0x113, 0), (0x112, 55555), (0x113, 100), (0x113, 0)]
    udp.__exit__.assert_called_once()


@pytest.mark.parametrize("op,response", [(0x20B, b"V0"), (0x223, None), (0x223, b""), (0x223, bytes(4)), (0x112, None)])
def test_degrade(transport, op, response):
    tcp, udp, replies, calls = transport
    replies[op] = response
    errors = []
    with imu.receiver(tcp, Event(), pytest.fail, errors.append):
        assert errors
    assert calls[-1][0] == op
    udp.recvfrom.assert_not_called()


def test_fatal_control(transport):
    tcp, udp, replies, calls = transport
    replies[0x223] = TimeoutError()
    with pytest.raises(TimeoutError), imu.receiver(tcp, Event(), pytest.fail, pytest.fail):
        pytest.fail()
    tcp.close.assert_called_once()
    assert len(calls) == 2


def test_bad_rate(transport):
    tcp, _, _, calls = transport
    with pytest.raises(ValueError), imu.receiver(tcp, Event(), pytest.fail, pytest.fail, rate_hz=40):
        pytest.fail()
    assert not calls


def test_failed_control_setup_reconnects_cloud_only(monkeypatch):
    from unittest.mock import Mock

    from robot_utils.nodes.lidar import imu
    from robot_utils.nodes.lidar.node import Lidar

    tcp = Mock()
    node = Lidar()
    receiver = Mock(side_effect=EOFError("broken reply"))
    monkeypatch.setattr(imu, "receiver", receiver)
    with pytest.raises(EOFError):
        with node._inertial(tcp):
            pytest.fail("invalid TCP connection reused")
    tcp.close.assert_called_once()
    with node._inertial(Mock()):
        assert "broken reply" in node.imu_state()["error"]
    receiver.assert_called_once()
