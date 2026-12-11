# Mahony orientation filter, 6-DoF (gyro + accelerometer, no magnetometer). Pure Python with `math` only: runs in
# MicroPython (the Atom Matrix, 100 Hz) and in CPython (tests).
#
# Frames and conventions
#   body  = the IMU chip's axes (mpu6886.py returns them unchanged), right-handed.
#   world = z up (gravity along -z), x/y horizontal; the world yaw origin is arbitrary (no magnetometer), so only
#           yaw *differences* mean anything: use clutch() / relative().
#   q = (w, x, y, z) rotates body vectors into world. Euler angles are ZYX (yaw about world z, then pitch about the
#   new y, then roll about the body x): R = Rz(yaw) Ry(pitch) Rx(roll). Pitch is +-pi/2 at gimbal lock (body x
#   vertical), where yaw and roll are not separable: keep the pointing axis away from vertical, or pick the body
#   frame so that it is.
#   Inputs: gyro in rad/s, accel in any unit (m/s^2 from mpu6886.py; `g` must match for the gate). At rest the
#   accelerometer reads +g along world up (specific force), the MPU6886's own sign.
#
# On the Atom Matrix (UNVERIFIED: not checked on the device): the MPU6886 sits under the 5x5 LED matrix with its z
# axis normal to the board, x and y in the board plane, parallel to the case edges. Which way z points (LED face or
# back) and which edge x points to are not confirmed. Check once at the REPL with mpu6886.MPU6886().read():
#   LED face up on a table   -> az ~ +9.8 means z points out of the LED face (else -9.8: out of the back)
#   stand it on each edge    -> the axis reading +9.8 points away from the edge it stands on
# then, if wanted, remap/negate axes in main.py before update() (keep the frame right-handed: swapping two axes
# needs one sign flip). With z out of the LED face, held face up: roll = tilt about x, pitch = tilt about y,
# yaw = turn about vertical.
import math

TWO_PI = 2.0 * math.pi


def wrap(a):
    """Angle to [-pi, pi)."""
    return (a + math.pi) % TWO_PI - math.pi


class Mahony:
    def __init__(self, kp=1.0, ki=0.05, g=9.80665, gate=0.15, i_max=0.2, i_gate=0.2, max_dt=0.1):
        """kp: accel correction gain (1/s): tilt converges with time constant ~1/kp.
        ki: integral gain (1/s^2): gyro bias learned with time constant ~kp/ki (20 s at the defaults).
        gate: skip the correction (P and I) when | |a| - g | > gate * g (shakes, impacts); None disables.
        i_max: clamp on each bias estimate (rad/s), anti-windup.
        i_gate: integrate only while |error| < i_gate (~ sine of the tilt error; 0.2 ~ 11.5 deg): a bias leaves a
          small steady error (|b| / kp), while a large one is a transient (start-up, a fast turn) that would wind
          the integral up. max_dt: dt is clamped to (0, max_dt]."""
        self.kp = kp
        self.ki = ki
        self.g = g
        self.set_gate(gate)
        self.i_max = i_max
        self.i_gate2 = i_gate * i_gate
        self.max_dt = max_dt
        self.yaw0 = 0.0
        self.reset()

    def set_gate(self, gate):
        if gate is None:
            self._lo2, self._hi2 = 0.0, float("inf")
        else:
            self._lo2 = (self.g * (1.0 - gate)) ** 2
            self._hi2 = (self.g * (1.0 + gate)) ** 2

    def reset(self, ax=None, ay=None, az=None):
        """Identity orientation and zero bias; with an accel sample, start level with it (yaw 0), no convergence."""
        self.q0, self.q1, self.q2, self.q3 = 1.0, 0.0, 0.0, 0.0
        self.ix = self.iy = self.iz = 0.0
        self.gated = False          # the last update() skipped the accel correction
        if ax is not None:
            roll = math.atan2(ay, az)
            pitch = math.atan2(-ax, math.sqrt(ay * ay + az * az))
            cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
            cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
            self.q0, self.q1, self.q2, self.q3 = cr * cp, sr * cp, cr * sp, -sr * sp

    def update(self, gx, gy, gz, ax, ay, az, dt):
        q0 = self.q0
        q1 = self.q1
        q2 = self.q2
        q3 = self.q3
        if dt > self.max_dt:
            dt = self.max_dt
        elif dt <= 0.0:
            return
        n2 = ax * ax + ay * ay + az * az
        if self._lo2 < n2 < self._hi2 and n2 > 0.0:
            self.gated = False
            r = 1.0 / math.sqrt(n2)
            ax *= r
            ay *= r
            az *= r
            # world up in the body frame (third row of R)
            vx = 2.0 * (q1 * q3 - q0 * q2)
            vy = 2.0 * (q0 * q1 + q2 * q3)
            vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
            # error = measured x estimated (rotation taking the estimate towards the measurement)
            ex = ay * vz - az * vy
            ey = az * vx - ax * vz
            ez = ax * vy - ay * vx
            ki = self.ki
            if ki > 0.0 and ex * ex + ey * ey + ez * ez < self.i_gate2:
                k = ki * dt
                m = self.i_max
                ix = self.ix + k * ex
                iy = self.iy + k * ey
                iz = self.iz + k * ez
                self.ix = m if ix > m else (-m if ix < -m else ix)
                self.iy = m if iy > m else (-m if iy < -m else iy)
                self.iz = m if iz > m else (-m if iz < -m else iz)
            kp = self.kp
            gx += kp * ex + self.ix
            gy += kp * ey + self.iy
            gz += kp * ez + self.iz
        else:
            self.gated = True
            gx += self.ix
            gy += self.iy
            gz += self.iz
        h = 0.5 * dt
        gx *= h
        gy *= h
        gz *= h
        # q += 0.5 q (x) (0, w) dt
        a0 = q0 - q1 * gx - q2 * gy - q3 * gz
        a1 = q1 + q0 * gx + q2 * gz - q3 * gy
        a2 = q2 + q0 * gy - q1 * gz + q3 * gx
        a3 = q3 + q0 * gz + q1 * gy - q2 * gx
        r = 1.0 / math.sqrt(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3)
        self.q0 = a0 * r
        self.q1 = a1 * r
        self.q2 = a2 * r
        self.q3 = a3 * r

    def quaternion(self):
        """(w, x, y, z), body -> world."""
        return (self.q0, self.q1, self.q2, self.q3)

    def bias(self):
        """The integral term (rad/s), added to the gyro: minus the estimated gyro bias."""
        return (self.ix, self.iy, self.iz)

    def _yaw(self):
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        return math.atan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))

    def euler(self):
        """(roll, pitch, yaw) in rad, ZYX."""
        q0, q1, q2, q3 = self.q0, self.q1, self.q2, self.q3
        roll = math.atan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
        s = 2.0 * (q0 * q2 - q3 * q1)
        pitch = math.asin(1.0 if s > 1.0 else (-1.0 if s < -1.0 else s))
        return roll, pitch, self._yaw()

    def clutch(self):
        """Store the current yaw as the zero of relative()."""
        self.yaw0 = self._yaw()

    def relative(self):
        """(yaw - clutched yaw about world vertical, wrapped to [-pi, pi); pitch; roll), rad. Pitch and roll are
        absolute (against gravity)."""
        roll, pitch, yaw = self.euler()
        return wrap(yaw - self.yaw0), pitch, roll
