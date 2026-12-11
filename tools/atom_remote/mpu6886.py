# MPU6886 driver for the M5Stack Atom Matrix (ESP32-PICO-D4), MicroPython.
#   bus: I2C(0, sda=Pin(25), scl=Pin(21), freq=400000), address 0x68 (confirmed by a bus scan)
#   ranges: accel +-4 g (8192 LSB/g), gyro +-1000 dps (32.8 LSB/dps). A handheld remote sees well under 4 g except
#     in hard shakes (which the filter's accel gate ignores anyway) and turns of a few hundred dps; +-1000 dps keeps a
#     flick from clipping (clipped gyro = lost heading) at 0.03 dps/LSB, far below the sensor noise.
#   DLPF: gyro 41 Hz (CONFIG=3), accel 44.8 Hz (ACCEL_CONFIG2=3), internal sample rate 1 kHz (SMPLRT_DIV=0):
#     band-limited below the 50 Hz Nyquist of a 100 Hz reader, and every read sees a fresh sample (an output rate
#     equal to the read rate would alias the two clocks into repeated / skipped samples).
# read() is one 14-byte burst from 0x3B (accel xyz, temp, gyro xyz) into a preallocated buffer; the conversion uses
# small ints only. The returned floats are still objects (boxed on the ESP32 port), which no Python code avoids.
#
# Axes: the chip's own (right-handed) axes, unchanged. Where they point on the Atom Matrix is in mahony.py's header.
import time
from micropython import const

_SMPLRT_DIV = const(0x19)
_CONFIG = const(0x1A)
_GYRO_CONFIG = const(0x1B)
_ACCEL_CONFIG = const(0x1C)
_ACCEL_CONFIG2 = const(0x1D)
_FIFO_EN = const(0x23)
_INT_ENABLE = const(0x38)
_ACCEL_XOUT_H = const(0x3B)
_USER_CTRL = const(0x6A)
_PWR_MGMT_1 = const(0x6B)
_PWR_MGMT_2 = const(0x6C)
_WHO_AM_I = const(0x75)
WHO_AM_I_MPU6886 = const(0x19)

G = 9.80665
_ACCEL_FS = {2: 0x00, 4: 0x08, 8: 0x10, 16: 0x18}         # g -> ACCEL_CONFIG FS_SEL bits
_GYRO_FS = {250: 0x00, 500: 0x08, 1000: 0x10, 2000: 0x18}  # dps -> GYRO_CONFIG FS_SEL bits


def default_i2c():
    from machine import I2C, Pin
    return I2C(0, sda=Pin(25), scl=Pin(21), freq=400000)


class MPU6886:
    def __init__(self, i2c=None, addr=0x68, accel_g=4, gyro_dps=1000, gyro_dlpf=3, accel_dlpf=3):
        if accel_g not in _ACCEL_FS or gyro_dps not in _GYRO_FS:
            raise ValueError("accel_g in (2, 4, 8, 16), gyro_dps in (250, 500, 1000, 2000)")
        self.i2c = default_i2c() if i2c is None else i2c
        self.addr = addr
        self._b1 = bytearray(1)
        self._buf = bytearray(14)
        try:
            who = self._r(_WHO_AM_I)
        except OSError as e:
            raise RuntimeError("MPU6886: no answer at I2C 0x%02x (%r)" % (addr, e))
        if who != WHO_AM_I_MPU6886:
            raise RuntimeError("MPU6886: WHO_AM_I at 0x%02x is 0x%02x, expected 0x19 (another IMU?)" % (addr, who))
        self._w(_PWR_MGMT_1, 0x00); time.sleep_ms(10)           # wake
        self._w(_PWR_MGMT_1, 0x80); time.sleep_ms(10)           # device reset (registers to defaults)
        self._w(_PWR_MGMT_1, 0x01); time.sleep_ms(10)           # awake, clock: best available (gyro PLL)
        self._w(_PWR_MGMT_2, 0x00)                              # all six axes on
        self._w(_CONFIG, gyro_dlpf & 0x07)                      # gyro/temp DLPF (FCHOICE_B=00); 3 = 41 Hz
        self._w(_SMPLRT_DIV, 0x00)                              # 1 kHz / (1 + 0)
        self._w(_GYRO_CONFIG, _GYRO_FS[gyro_dps])
        self._w(_ACCEL_CONFIG, _ACCEL_FS[accel_g])
        self._w(_ACCEL_CONFIG2, accel_dlpf & 0x07)              # accel DLPF, no averaging; 3 = 44.8 Hz
        self._w(_FIFO_EN, 0x00)
        self._w(_USER_CTRL, 0x00)
        self._w(_INT_ENABLE, 0x00)
        time.sleep_ms(30)                                       # let the DLPF settle
        self.a_scale = G * accel_g / 32768.0                    # LSB -> m/s^2
        self.g_scale = 3.141592653589793 / 180.0 * gyro_dps / 32768.0   # LSB -> rad/s (32.8 LSB/dps at 1000)
        self.gyro_offset = [0, 0, 0]                            # raw LSB, subtracted before scaling
        self._t = 0

    def _w(self, reg, val):
        self._b1[0] = val
        self.i2c.writeto_mem(self.addr, reg, self._b1)

    def _r(self, reg):
        self.i2c.readfrom_mem_into(self.addr, reg, self._b1)
        return self._b1[0]

    def read(self):
        """(ax, ay, az, gx, gy, gz): m/s^2 and rad/s in the chip frame. At rest the accel is +g along 'up'."""
        b = self._buf
        self.i2c.readfrom_mem_into(self.addr, _ACCEL_XOUT_H, b)
        ax = (b[0] << 8) | b[1]
        ay = (b[2] << 8) | b[3]
        az = (b[4] << 8) | b[5]
        t = (b[6] << 8) | b[7]
        gx = (b[8] << 8) | b[9]
        gy = (b[10] << 8) | b[11]
        gz = (b[12] << 8) | b[13]
        if ax & 0x8000: ax -= 0x10000
        if ay & 0x8000: ay -= 0x10000
        if az & 0x8000: az -= 0x10000
        if t & 0x8000: t -= 0x10000
        if gx & 0x8000: gx -= 0x10000
        if gy & 0x8000: gy -= 0x10000
        if gz & 0x8000: gz -= 0x10000
        self._t = t
        o = self.gyro_offset
        sa = self.a_scale
        sg = self.g_scale
        return (ax * sa, ay * sa, az * sa, (gx - o[0]) * sg, (gy - o[1]) * sg, (gz - o[2]) * sg)

    def temperature(self):
        """Die temperature (deg C) of the last read()."""
        return self._t / 326.8 + 25.0

    def calibrate_gyro(self, samples=200, delay_ms=5):
        """Average the gyro at rest (keep the Atom still) into gyro_offset; returns it (raw LSB).
        Optional: the Mahony integral term also learns the bias, but slower (tens of seconds)."""
        s = [0, 0, 0]
        b = self._buf
        self.gyro_offset = [0, 0, 0]
        for _ in range(samples):
            self.i2c.readfrom_mem_into(self.addr, _ACCEL_XOUT_H, b)
            for i in range(3):
                v = (b[8 + 2 * i] << 8) | b[9 + 2 * i]
                s[i] += v - 0x10000 if v & 0x8000 else v
            time.sleep_ms(delay_ms)
        self.gyro_offset = [(v + samples // 2) // samples for v in s]
        return self.gyro_offset
