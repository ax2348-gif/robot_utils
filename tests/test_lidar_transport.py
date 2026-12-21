from unittest.mock import Mock

import pytest

from robot_utils.nodes.lidar import me450_udp as m


def test_handshake():
    udp = Mock()
    udp.recv.side_effect = [bytes(1044), m.ACK]
    m.handshake(udp)
    udp.send.assert_called_once_with(m.HELLO)
    for packet in (m.HELLO, m.ACK):
        assert m.crc(packet[:-1]) == packet[-1:]
    udp.recv.side_effect = [m.ACK[:-1] + b"\x01"]
    with pytest.raises(ValueError):
        m.handshake(udp)


def test_control():
    sock = Mock()
    sock.recv.side_effect = [m.ACK[:3], m.ACK[3:9], m.ACK[-1:]]
    assert m.command(sock, 0x109, b"\x12\x34\x56\x78") == b""
    sock.sendall.assert_called_once_with(m.HELLO)
    sock.recv.side_effect = [m.ACK[:9], b"\0"]
    with pytest.raises(ValueError, match="CRC"):
        m.command(sock, 0x109)


def test_no_stream_command_until_bound_and_verified(monkeypatch):
    from unittest.mock import MagicMock

    tcp = MagicMock()
    udp = MagicMock()
    tcp.__enter__.return_value = tcp
    udp.__enter__.return_value = udp
    monkeypatch.setattr(m.socket, "create_connection", lambda *a, **kw: tcp)
    monkeypatch.setattr(m.socket, "socket", lambda *a: udp)
    command = Mock(return_value=b"unknown")
    monkeypatch.setattr(m, "command", command)
    with pytest.raises(RuntimeError, match="identity"):
        with m.direct(None):
            pytest.fail("unexpected connection")
    assert command.call_count == 1
    command.reset_mock()
    command.side_effect = [m.MAC, b"ME450", bytes(4)]
    udp.bind.side_effect = OSError("in use")
    with pytest.raises(OSError, match="in use"):
        with m.direct(None):
            pytest.fail("unexpected bind")
    assert [c.args[1] for c in command.call_args_list] == [0x203, 0x20A, 0x205]
