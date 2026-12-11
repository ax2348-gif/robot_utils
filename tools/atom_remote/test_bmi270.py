"""Offline tests of bmi270.py's gyro cross-axis compensation (Bosch v2.86.1 bmi2.c): the factor's 7-bit sign, the
correction x -= cas * z / 512 with C's truncating division, saturation, and the factor read from feature page 0."""
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))


def load():
    m = types.ModuleType("machine")
    m.I2C, m.Pin = object, object
    sys.modules["machine"] = m
    sys.path.insert(0, HERE)
    sys.modules.pop("bmi270", None)
    import bmi270
    return bmi270


def test_the_factor_is_seven_bit_signed():
    b = load()
    assert b.cas_factor(0x05) == 5 and b.cas_factor(0x3F) == 63
    assert b.cas_factor(0x40) == -64 and b.cas_factor(0x7F) == -1
    assert b.cas_factor(0x85) == 5                       # the MSB discarded


def test_the_correction_matches_bosch():
    b = load()
    assert b.compensate_x(100, 10000, 5) == 100 - 97     # 50000 / 512 = 97.66 -> 97 (toward zero)
    assert b.compensate_x(100, -10000, 5) == 100 + 97    # -97.66 -> -97: toward zero, as C
    assert b.compensate_x(0, 32767, -64) == 4095
    assert b.compensate_x(32000, -32768, 63) == 32767    # saturated
    assert b.compensate_x(123, 0, 40) == 123             # no turn about z: nothing


def test_the_factor_is_read_from_feature_page_0():
    b = load()

    class I2C:
        def __init__(self):
            self.writes = []

        def writeto_mem(self, addr, reg, buf):
            self.writes.append((reg, bytes(buf)))

        def readfrom_mem_into(self, addr, reg, buf):
            assert reg == b.FEATURES
            for i in range(len(buf)):
                buf[i] = 0
            buf[b.GYR_CAS_BYTE] = 0x7A                    # -6

    imu = b.BMI270.__new__(b.BMI270)
    imu.i2c, imu.addr, imu._b1 = I2C(), 0x68, bytearray(1)
    assert imu.read_gyr_cas() == -6 and imu.i2c.writes == [(b.FEAT_PAGE, bytes([0]))]
