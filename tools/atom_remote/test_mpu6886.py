"""Offline tests of mpu6886.py against a fake I2C bus (stubs for the MicroPython-only modules)."""
import math
import os
import struct
import sys
import time
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.modules.setdefault("micropython", types.SimpleNamespace(const=lambda x: x))
if not hasattr(time, "sleep_ms"):
    time.sleep_ms = lambda ms: None
import mpu6886  # noqa: E402


class FakeI2C:
    def __init__(self, who=0x19):
        self.regs = bytearray(256)
        self.regs[0x75] = who
        self.writes = []

    def writeto_mem(self, addr, reg, buf):
        assert addr == 0x68
        self.writes.append((reg, buf[0]))
        self.regs[reg] = buf[0]

    def readfrom_mem_into(self, addr, reg, buf):
        assert addr == 0x68
        buf[:] = self.regs[reg:reg + len(buf)]

    def set_sample(self, ax, ay, az, t, gx, gy, gz):
        self.regs[0x3B:0x3B + 14] = struct.pack(">7h", ax, ay, az, t, gx, gy, gz)


def test_config_written():
    bus = FakeI2C()
    mpu6886.MPU6886(bus)
    w = dict(bus.writes)
    assert w[0x6B] == 0x01 and (0x6B, 0x80) in bus.writes           # reset, then awake on the PLL
    assert w[0x1C] == 0x08 and w[0x1B] == 0x10                       # +-4 g, +-1000 dps
    assert w[0x1A] == 0x03 and w[0x1D] == 0x03 and w[0x19] == 0x00   # DLPFs, 1 kHz


def test_wrong_chip_raises():
    with pytest.raises(RuntimeError, match="WHO_AM_I"):
        mpu6886.MPU6886(FakeI2C(who=0x71))


def test_read_scales_and_signs():
    bus = FakeI2C()
    imu = mpu6886.MPU6886(bus)
    bus.set_sample(8192, -8192, 0, 0, 328, -3280, 32767)
    ax, ay, az, gx, gy, gz = imu.read()
    assert abs(ax - 9.80665) < 1e-9 and abs(ay + 9.80665) < 1e-9 and az == 0
    assert abs(gx - math.radians(10.0)) < 1e-3 and abs(gy + math.radians(100.0)) < 1e-2
    assert abs(gz - math.radians(1000.0)) < 1e-2
    assert imu.temperature() == 25.0


def test_gyro_calibration_subtracts_offset():
    bus = FakeI2C()
    imu = mpu6886.MPU6886(bus)
    bus.set_sample(0, 0, 8192, 0, 12, -7, 3)
    assert imu.calibrate_gyro(samples=10, delay_ms=0) == [12, -7, 3]
    assert imu.read()[3:] == (0.0, 0.0, 0.0)
