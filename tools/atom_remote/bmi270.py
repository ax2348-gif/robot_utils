# Bosch BMI270 IMU driver for MicroPython (the M5Stack Atom Matrix's IMU in this revision: chip ID 0x24 at register 0x00,
# I2C 0x68 on SDA 25 / SCL 21). Same interface as mpu6886.py: read() -> (ax, ay, az, gx, gy, gz) in m/s^2 and rad/s in
# the chip frame, calibrate_gyro(). The BMI270 outputs nothing until Bosch's configuration file (8192 bytes,
# BMI270_SensorAPI bmi270_config_file, BSD-3) is loaded at every power-up: /bmi270_config.bin on the board.
# The gyro's z -> x cross-axis sensitivity is compensated as Bosch's API does (bmi2.c comp_gyro_cross_axis_sensitivity,
# v2.86.1): the chip's own factor GYR_CAS (7-bit signed, feature page 0, byte 0x0C), x -= GYR_CAS * z / 512 on the raw
# data. Without it a turn about z leaks into x: a false tilt that the 6-DoF filter only slowly removes.
import struct
import time

from machine import I2C, Pin

CHIP_ID = 0x00
INTERNAL_STATUS = 0x21
DATA_ACC = 0x0C                       # acc x, y, z then gyr x, y, z: 12 bytes, little-endian int16
ACC_CONF, ACC_RANGE, GYR_CONF, GYR_RANGE = 0x40, 0x41, 0x42, 0x43
INIT_CTRL, INIT_ADDR_0, INIT_ADDR_1, INIT_DATA = 0x59, 0x5B, 0x5C, 0x5E
PWR_CONF, PWR_CTRL, CMD = 0x7C, 0x7D, 0x7E
FEAT_PAGE, FEATURES = 0x2F, 0x30      # the feature page select, then 16 bytes of that page
GYR_CAS_PAGE, GYR_CAS_BYTE = 0, 0x0C  # BMI270_GYRO_CROSS_SENSE_STRT_ADDR
G = 9.80665
ACC_RANGES = {2: 0, 4: 1, 8: 2, 16: 3}
GYR_RANGES = {2000: 0, 1000: 1, 500: 2, 250: 3, 125: 4}
CHUNK = 64                            # config bytes per I2C write (even: the address counts 16-bit words)


def cas_factor(b):
    """GYR_CAS from its register byte: the MSB discarded, 7-bit two's complement (Bosch: v - 128 if bit 6)."""
    v = b & 0x7F
    return v - 128 if v & 0x40 else v


def compensate_x(gx, gz, cas):
    """Bosch's comp_gyro_cross_axis_sensitivity: x - cas * z / 512 (C integer division: toward zero), saturated."""
    p = cas * gz
    q = -((-p) // 512) if p < 0 else p // 512
    return max(-32767, min(32767, gx - q))


def default_i2c():
    return I2C(0, sda=Pin(25), scl=Pin(21), freq=400000)


class BMI270:
    def __init__(self, i2c=None, addr=0x68, accel_g=4, gyro_dps=1000, config="/bmi270_config.bin"):
        self.i2c = i2c or default_i2c()
        self.addr = addr
        self._b1 = bytearray(1)
        self._buf = bytearray(12)
        cid = self._r(CHIP_ID)
        if cid != 0x24:
            raise RuntimeError("BMI270: chip ID at 0x%02x is 0x%02x, expected 0x24" % (addr, cid))
        self._w(CMD, 0xB6)                            # soft reset
        time.sleep_ms(2)
        self._w(PWR_CONF, 0x00)                       # advanced power save off (needed for the config load)
        time.sleep_ms(1)
        self._w(INIT_CTRL, 0x00)
        with open(config, "rb") as f:
            off = 0
            while True:
                chunk = f.read(CHUNK)
                if not chunk:
                    break
                w = off // 2
                self._w(INIT_ADDR_0, w & 0x0F)
                self._w(INIT_ADDR_1, (w >> 4) & 0xFF)
                self.i2c.writeto_mem(self.addr, INIT_DATA, chunk)
                off += len(chunk)
        self._w(INIT_CTRL, 0x01)
        t0 = time.ticks_ms()
        while self._r(INTERNAL_STATUS) & 0x0F != 0x01:
            if time.ticks_diff(time.ticks_ms(), t0) > 200:
                raise RuntimeError("BMI270: config load failed (INTERNAL_STATUS 0x%02x)" % self._r(INTERNAL_STATUS))
            time.sleep_ms(5)
        self._w(PWR_CTRL, 0x0E)                       # accelerometer, gyroscope, temperature on
        self._w(ACC_CONF, 0xA8)                       # 100 Hz, normal averaging, performance mode
        self._w(ACC_RANGE, ACC_RANGES[accel_g])
        self._w(GYR_CONF, 0xA8)                       # 100 Hz, normal filter, performance mode
        self._w(GYR_RANGE, GYR_RANGES[gyro_dps])
        self._w(PWR_CONF, 0x02)                       # fast power-up, advanced power save stays off
        time.sleep_ms(50)
        self.gyr_cas = self.read_gyr_cas()
        self._sa = accel_g * G / 32768.0
        self._sg = gyro_dps * 3.141592653589793 / 180.0 / 32768.0
        self.gyro_offset = [0, 0, 0]

    def _w(self, reg, val):
        self._b1[0] = val
        self.i2c.writeto_mem(self.addr, reg, self._b1)

    def _r(self, reg):
        self.i2c.readfrom_mem_into(self.addr, reg, self._b1)
        return self._b1[0]

    def read_gyr_cas(self):
        """The chip's gyro z -> x cross-axis factor (Bosch bmi2_get_gyro_cross_sense): 7 bits, bit 6 the sign."""
        self._w(FEAT_PAGE, GYR_CAS_PAGE)
        page = bytearray(16)
        self.i2c.readfrom_mem_into(self.addr, FEATURES, page)
        return cas_factor(page[GYR_CAS_BYTE])

    def read_raw(self):
        self.i2c.readfrom_mem_into(self.addr, DATA_ACC, self._buf)
        ax, ay, az, gx, gy, gz = struct.unpack("<hhhhhh", self._buf)
        return ax, ay, az, compensate_x(gx, gz, self.gyr_cas), gy, gz

    def read(self):
        ax, ay, az, gx, gy, gz = self.read_raw()
        sa, sg, o = self._sa, self._sg, self.gyro_offset
        return (ax * sa, ay * sa, az * sa, (gx - o[0]) * sg, (gy - o[1]) * sg, (gz - o[2]) * sg)

    def calibrate_gyro(self, samples=100, delay_ms=10):
        """Average the gyro over ~1 s into gyro_offset (raw LSB). Returns the largest per-axis standard deviation in
        rad/s: still on a table it is noise (~0.003); in a hand far more, and the offset is then wrong (the caller
        decides: keep it, or use a saved one)."""
        s, s2 = [0, 0, 0], [0, 0, 0]
        for _ in range(samples):
            r = self.read_raw()
            for i in range(3):
                s[i] += r[3 + i]
                s2[i] += r[3 + i] * r[3 + i]
            time.sleep_ms(delay_ms)
        self.gyro_offset = [v // samples for v in s]
        var = max(s2[i] / samples - (s[i] / samples) ** 2 for i in range(3))
        return (max(var, 0.0) ** 0.5) * self._sg
