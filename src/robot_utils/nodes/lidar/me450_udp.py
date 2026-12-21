"""Direct ME450 streaming, following OrbbecSDK_v2 LiDARStreamer and LiDARDataStreamPort."""

import socket
import struct
import time
from contextlib import contextmanager

HOST = "192.168.8.210"
MAC = bytes.fromhex("204b5e472961")
PORT = 2401
HELLO = bytes.fromhex("01fe010004010900001234567884")
ACK = bytes.fromhex("01fe010000010901001f")


def crc(data):
    value = 0
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = ((value << 1) ^ (0x4D if value & 128 else 0)) & 255
    return bytes([value])


def read_exact(sock, size):
    buf = bytearray()
    while len(buf) < size:
        chunk = sock.recv(size - len(buf))
        if not chunk:
            raise EOFError("ME450 closed control socket")
        buf.extend(chunk)
    return bytes(buf)


class DeviceRejected(ValueError):
    """A valid, completely consumed negative acknowledgment."""

    def __init__(self, opcode, code):
        self.opcode, self.code = opcode, code
        super().__init__(f"ME450 rejected {opcode:#06x} (error {code:#04x})")


def command(sock, opcode, data=b""):
    req = struct.pack("!HBHHH", 0x1FE, 1, len(data), opcode, 0) + data
    sock.sendall(req + crc(req))
    header = read_exact(sock, 9)
    magic, version, size, op, direction, error = struct.unpack("!HBHHBB", header)
    if (magic, version, op, direction) != (0x1FE, 1, opcode, 1) or size > 1024:
        raise ValueError(f"Unexpected reply to {opcode:#06x}: {header.hex()}")
    result = read_exact(sock, size)
    if read_exact(sock, 1) != crc(header + result):
        raise ValueError("ME450 control CRC mismatch")
    if error:
        raise DeviceRejected(opcode, error)
    return result


def handshake(udp):
    udp.send(HELLO)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        packet = udp.recv(2048)
        if packet == ACK:
            return
        if len(packet) != 1044:
            raise ValueError(f"Unexpected handshake reply: {packet[:16].hex()}")
    raise TimeoutError("No ME450 UDP handshake acknowledgment")


def packets(udp, closed):
    last = time.monotonic()
    count = 0
    while not closed.is_set():
        try:
            data = udp.recv(2048)
        except socket.timeout:
            if time.monotonic() - last > 5:
                raise TimeoutError("No ME450 scan data for five seconds")
            continue
        if len(data) == 1044:
            last = time.monotonic()
            count += 1
            if count == 1:
                print("First UDP payload", len(data), data[:16].hex(), flush=True)
        yield data


@contextmanager
def direct(closed, *, imu_enabled=False):
    with (
        socket.create_connection((HOST, PORT), timeout=2) as tcp,
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as udp,
    ):
        if command(tcp, 0x203) != MAC or command(tcp, 0x20A).rstrip(b"\0") != b"ME450":
            raise RuntimeError("Unexpected sensor identity, refusing stream control")
        speed = command(tcp, 0x205)
        print("ME450 verified. Existing speed setting", speed.hex(), flush=True)
        udp.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 256 * 1024)
        udp.bind((tcp.getsockname()[0], PORT))
        udp.connect((HOST, PORT))
        udp.settimeout(0.5)
        print("UDP endpoint", udp.getsockname(), flush=True)
        command(tcp, 0x10F, struct.pack("!I", 0))
        try:
            handshake(udp)
            print("UDP handshake acknowledged", flush=True)
        except Exception:
            # Restore the original enabled state if negotiation fails.
            command(tcp, 0x10F, struct.pack("!I", 1))
            raise
        try:
            # Leave the existing scan profile untouched.
            command(tcp, 0x10F, struct.pack("!I", 1))
            yield packets(udp, closed), tcp
        finally:
            try:
                command(tcp, 0x10F, bytes(4))
            except (OSError, EOFError):
                with socket.create_connection((HOST, PORT), timeout=2) as retry:
                    if command(retry, 0x203) == MAC:
                        command(retry, 0x10F, bytes(4))
                        if imu_enabled:
                            command(retry, 0x113, bytes(4))
