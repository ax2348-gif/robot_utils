# AtomRemote: an M5Stack Atom Matrix (ESP32-PICO-D4) as a BLE HID device (HID over GATT), MicroPython.
#   input  report 1: 8 buttons (bit 0 = the Atom's button, GPIO39); the orientation quaternion (w, x, y, z) as 4 int16
#                    (x 32767; the Mahony filter on the BMI270, 100 Hz; body = the chip frame, world z up); the last
#                    output sequence number applied (0..127). Sent at once on a button edge or a new echo, else at
#                    most every SEND_MS while the orientation moves past a deadband (the latest state only)
#   output report 2: 4 bytes from the host, little-endian: bits 26-31 a sequence number (1..63), echoed back in
#                    report 1 once applied (the host measures the latency and the backlog); bit 25 the mode:
#                    1 = status: bits 0-1 the border (0 no node, 1 node attached), bits 4-6 the interior (0 off,
#                        1 white: press acknowledged, no drive; 2 green: driving; 3 red X: refused or dropped);
#                    0 = pixels (debug): bits 0-24 a mask (bit i = pixel i, row-major from the top-left), one colour.
# The display (drawn in the main loop; the latest host write wins):
#   link down (advertising / connecting / not yet encrypted): a yellow segment chasing round the border;
#   link up: the border blue (no node) until the host's status says green (the node holds the remote);
#   a press must be acknowledged by a host write within ACK_MS, else the node is taken as gone: the border back to
#   blue and a red X for FLASH_MS; a release clears the interior at once (the host's write follows).
# Just Works bonding (Linux HOGP needs an encrypted link); bond keys kept in /bonds.json.
# The hardware watchdog (WDT_MS) resets the chip if the main loop stalls: the link drops, the host's dead-man event.
# A hang with the radio still up sends nothing, which the host cannot tell from a still remote; the watchdog bounds it
# to about the link's supervision timeout.
import bluetooth, json, struct, time
from machine import Pin, WDT
from micropython import const
import neopixel
import gc
from bmi270 import BMI270
from mahony import Mahony

NAME = "AtomRemote"
FW_VERSION = 4                          # the PnP ID's product version: the host reads it (the kernel's input id
                                        # version) and refuses to drive with another. 4: the status LEDs, 6-bit seq
BTN = Pin(39, Pin.IN)                   # active low (external pull-up on the Atom)
NP = neopixel.NeoPixel(Pin(27), 25)
MAX_LEVEL = 40                          # the matrix gets hot at full brightness
PIXEL = (0, 30, 12)                     # the host's pixels (debug mode): one fixed colour
OFF, YELLOW, BLUE = (0, 0, 0), (MAX_LEVEL, MAX_LEVEL, 0), (0, 0, MAX_LEVEL)
GREEN, WHITE, RED = (0, MAX_LEVEL, 0), (24, 24, 24), (MAX_LEVEL, 0, 0)
BORDER = (0, 1, 2, 3, 4, 9, 14, 19, 24, 23, 22, 21, 20, 15, 10, 5)   # clockwise from the top-left
INNER = (6, 7, 8, 11, 12, 13, 16, 17, 18)
X_PAT = (6, 8, 12, 16, 18)
ACK_MS = 300                            # a press without a host write within this: no node
FLASH_MS = 1000
CHASE_MS = 70
SEND_MS = 40                            # orientation at most every 40 ms (25 Hz: half the 20 ms link's events)
DEADBAND = 30                           # quaternion counts (~0.1 deg) before an orientation change is sent
WDT_MS = 250                            # the loop runs every 10 ms; set once, after a good start (ESP32: final)
WDOG = None
IN_FMT = "<BhhhhB"                      # report 1: buttons, w, x, y, z, echo

_IRQ_CENTRAL_CONNECT = const(1)
_IRQ_CENTRAL_DISCONNECT = const(2)
_IRQ_GATTS_WRITE = const(3)
_IRQ_ENCRYPTION_UPDATE = const(28)
_IRQ_GET_SECRET = const(29)
_IRQ_SET_SECRET = const(30)
_IRQ_PASSKEY_ACTION = const(31)

_F_READ = const(0x0002)
_F_WRITE_NR = const(0x0004)
_F_WRITE = const(0x0008)
_F_NOTIFY = const(0x0010)
_F_READ_ENC = const(0x0200)
_F_WRITE_ENC = const(0x1000)

REPORT_MAP = bytes([
    0x05, 0x01, 0x09, 0x05, 0xA1, 0x01,             # Generic Desktop, Game Pad, Collection (Application)
    0x85, 0x01, 0x05, 0x09, 0x19, 0x01, 0x29, 0x08,  # Report ID 1, Button page, usages 1..8
    0x15, 0x00, 0x25, 0x01, 0x75, 0x01, 0x95, 0x08,  # 0..1, 8 x 1 bit
    0x81, 0x02,                                      # Input (Data, Var, Abs)
    0x05, 0x01, 0x09, 0x30, 0x09, 0x31, 0x09, 0x32, 0x09, 0x33,   # X, Y, Z, Rx: the quaternion w, x, y, z
    0x16, 0x01, 0x80, 0x26, 0xFF, 0x7F, 0x75, 0x10, 0x95, 0x04,   # -32767..32767, 4 x 16 bit
    0x81, 0x02,
    0x09, 0x34, 0x15, 0x00, 0x25, 0x7F, 0x75, 0x08, 0x95, 0x01,   # Ry: the output sequence number applied (0..63)
    0x81, 0x02,
    0x85, 0x02, 0x06, 0x00, 0xFF, 0x09, 0x01,        # Report ID 2, vendor page 0xFF00, usage 1
    0x15, 0x00, 0x26, 0xFF, 0x00, 0x75, 0x08, 0x95, 0x04,   # 0..255, 4 x 8 bit
    0x91, 0x02,                                      # Output (Data, Var, Abs)
    0xC0,
])

U = bluetooth.UUID
HID = (U(0x1812), (
    (U(0x2A4A), _F_READ | _F_READ_ENC),                                   # HID Information
    (U(0x2A4B), _F_READ | _F_READ_ENC),                                   # Report Map
    (U(0x2A4C), _F_WRITE_NR | _F_WRITE_ENC),                              # HID Control Point
    (U(0x2A4E), _F_READ | _F_WRITE_NR | _F_READ_ENC | _F_WRITE_ENC),      # Protocol Mode
    (U(0x2A4D), _F_READ | _F_NOTIFY | _F_READ_ENC,                        # Report: input 1
     ((U(0x2908), _F_READ | _F_READ_ENC),)),
    (U(0x2A4D), _F_READ | _F_WRITE | _F_WRITE_NR | _F_READ_ENC | _F_WRITE_ENC,   # Report: output 2
     ((U(0x2908), _F_READ | _F_READ_ENC),)),
))
DIS = (U(0x180A), (
    (U(0x2A50), _F_READ),                                                 # PnP ID
))
BAS = (U(0x180F), (
    (U(0x2A19), _F_READ | _F_NOTIFY),                                     # Battery Level
))


def adv_payload():
    name = NAME.encode()
    p = bytes([2, 0x01, 0x06])                                            # flags: LE general, no BR/EDR
    p += bytes([3, 0x19]) + struct.pack("<H", 0x03C4)                     # appearance: gamepad
    p += bytes([3, 0x03]) + struct.pack("<H", 0x1812)                     # 16-bit UUIDs: HID
    p += bytes([len(name) + 1, 0x09]) + name
    return p


class Bonds:
    """MicroPython's BLE asks the app to store bond keys: kept in a JSON file (hex strings)."""
    PATH = "/bonds.json"

    def __init__(self):
        try:
            with open(self.PATH) as f:
                self.d = json.load(f)
        except (OSError, ValueError):
            self.d = {}

    def _k(self, t, key):
        return "%d:%s" % (t, bytes(key).hex())

    def get(self, t, i, key):
        if key is None:                         # enumerate the i-th secret of type t
            vals = [v for k, v in self.d.items() if k.startswith("%d:" % t)]
            return bytes.fromhex(vals[i]) if i < len(vals) else None
        v = self.d.get(self._k(t, key))
        return bytes.fromhex(v) if v else None

    def set(self, t, key, value):
        k = self._k(t, key)
        if value is None:
            self.d.pop(k, None)
        else:
            self.d[k] = bytes(value).hex()
        if WDOG is not None:                    # a flash write (at pairing) can take tens of ms: fed around it
            WDOG.feed()
        with open(self.PATH, "w") as f:
            json.dump(self.d, f)
        if WDOG is not None:
            WDOG.feed()
        return True


class Remote:
    def __init__(self):
        self.bonds = Bonds()
        self.ble = bluetooth.BLE()
        self.ble.active(True)
        self.ble.config(gap_name=NAME, bond=True, le_secure=True, mitm=False, io=3)   # io 3: NoInputNoOutput
        self.ble.irq(self.irq)
        ((self.h_info, self.h_map, self.h_ctrl, self.h_proto, self.h_in, self.h_in_ref,
          self.h_out, self.h_out_ref), (self.h_pnp,), (self.h_batt,)) = self.ble.gatts_register_services(
            (HID, DIS, BAS))
        self.ble.gatts_write(self.h_info, struct.pack("<HBB", 0x0111, 0, 0x02))
        self.ble.gatts_set_buffer(self.h_map, len(REPORT_MAP))
        self.ble.gatts_write(self.h_map, REPORT_MAP)
        self.ble.gatts_write(self.h_proto, b"\x01")
        self.ble.gatts_set_buffer(self.h_in, struct.calcsize(IN_FMT))
        self.ble.gatts_write(self.h_in, struct.pack(IN_FMT, 0, 32767, 0, 0, 0, 0))
        self.seq = 0                                                       # the last output sequence applied
        self.ble.gatts_write(self.h_in_ref, bytes([1, 1]))                 # report id 1, input
        self.ble.gatts_set_buffer(self.h_out, 8)
        self.ble.gatts_write(self.h_out, bytes(4))
        self.ble.gatts_write(self.h_out_ref, bytes([2, 2]))                # report id 2, output
        self.ble.gatts_write(self.h_pnp, struct.pack("<BHHH", 0x02, 0x303A, 0x4154, FW_VERSION))  # USB VID src
        self.ble.gatts_write(self.h_batt, b"\x64")
        self.conn = None
        self.secure = False
        self.word, self.new = 0, False                                     # the latest host write (the IRQ's)
        self.advertise()

    def advertise(self):
        self.ble.gap_advertise(50_000, adv_data=adv_payload())

    def irq(self, event, data):
        if event == _IRQ_CENTRAL_CONNECT:
            self.conn, self.secure = data[0], False
        elif event == _IRQ_CENTRAL_DISCONNECT:
            self.conn, self.secure = None, False
            self.advertise()
        elif event == _IRQ_ENCRYPTION_UPDATE:
            conn, encrypted, authenticated, bonded, key_size = data
            self.secure = bool(encrypted)
        elif event == _IRQ_GATTS_WRITE:
            conn, handle = data
            if handle == self.h_out:
                v = self.ble.gatts_read(self.h_out)
                if len(v) >= 4:                                            # kept; the main loop applies the latest
                    self.word = struct.unpack("<I", bytes(v[:4]))[0]
                    self.new = True
        elif event == _IRQ_GET_SECRET:
            return self.bonds.get(*data)
        elif event == _IRQ_SET_SECRET:
            return self.bonds.set(*data)
        elif event == _IRQ_PASSKEY_ACTION:
            pass                                                           # Just Works: nothing to show

    def send(self, buttons, q=(32767, 0, 0, 0)):
        if self.conn is None:
            return
        self.ble.gatts_write(self.h_in, struct.pack(IN_FMT, buttons, q[0], q[1], q[2], q[3], self.seq))
        if self.secure:
            try:
                self.ble.gatts_notify(self.conn, self.h_in)
            except OSError:
                pass


class Display:
    """The matrix from the link, the host's latest write and the press acknowledgement (main loop only)."""

    def __init__(self):
        self.host = None                    # None (no node), ("status", border, interior) or ("pixels", mask)
        self.ack_due = None                 # ms: a press waiting for a host write
        self.ack_seq = 0
        self.flash_until = 0
        self.last = None

    def apply(self, r, ms):
        if not r.new:
            return
        r.new = False                       # before reading: a write landing meanwhile is applied next loop
        w = r.word
        seq = (w >> 26) & 0x3F
        self.host = ("status", w & 0x3, (w >> 4) & 0x7) if (w >> 25) & 1 else ("pixels", w & 0x1FFFFFF)
        r.seq = seq
        if self.ack_due is not None and seq != self.ack_seq:
            self.ack_due = None             # the node answered the press

    def press(self, ms, seq):
        self.ack_due, self.ack_seq = time.ticks_add(ms, ACK_MS), seq

    def release(self):
        self.ack_due = None
        if self.host is not None and self.host[0] == "status":
            self.host = ("status", self.host[1], 0)

    def frame(self, r, ms):
        px = [OFF] * 25
        if r.conn is None or not r.secure:
            self.host, self.ack_due = None, None
            k = (ms // CHASE_MS) % 16
            for j in range(3):
                px[BORDER[(k + j) % 16]] = YELLOW
            return px
        if self.ack_due is not None and time.ticks_diff(ms, self.ack_due) > 0:
            self.ack_due, self.host = None, None                       # no answer: no node
            self.flash_until = time.ticks_add(ms, FLASH_MS)
        h = self.host
        if h is not None and h[0] == "pixels":
            for i in range(25):
                if (h[1] >> i) & 1:
                    px[i] = PIXEL
            return px
        b = GREEN if h is not None and h[1] == 1 else BLUE
        for i in BORDER:
            px[i] = b
        inner = h[2] if h is not None else 0
        if time.ticks_diff(self.flash_until, ms) > 0:
            inner = 3
        if inner == 1 or inner == 2:
            for i in INNER:
                px[i] = WHITE if inner == 1 else GREEN
        elif inner == 3:
            for i in X_PAT:
                px[i] = RED
        return px

    def show(self, r, ms):
        px = self.frame(r, ms)
        if px != self.last:
            for i in range(25):
                NP[i] = px[i]
            NP.write()
            self.last = px


def q16(f):
    w, x, y, z = f.quaternion()
    return (int(w * 32767), int(x * 32767), int(y * 32767), int(z * 32767))


def main():
    global WDOG
    if not BTN.value():                 # safe mode: button held at power-up -> stay in the REPL, no app
        NP.fill((MAX_LEVEL, 0, 0)); NP.write()
        return
    r = Remote()
    imu = BMI270()
    time.sleep_ms(20)
    imu.calibrate_gyro()                # ~1 s: keep it still at power-up
    f = Mahony()
    a = imu.read()
    f.reset(a[0], a[1], a[2])
    wdt = WDOG = WDT(timeout=WDT_MS)    # after a good start: a stalled loop resets the chip (the link drops)
    disp = Display()
    last_b, last_q, last_seq, last_send = None, None, None, 0
    t = time.ticks_us()
    while True:
        ax, ay, az, gx, gy, gz = imu.read()
        now = time.ticks_us()
        f.update(gx, gy, gz, ax, ay, az, time.ticks_diff(now, t) * 1e-6)
        t = now
        b = 0 if BTN.value() else 1     # pressed = low
        q = q16(f)
        ms = time.ticks_ms()
        disp.apply(r, ms)
        if b != last_b and last_b is not None:
            if b:
                disp.press(ms, r.seq)
            else:
                disp.release()
        disp.show(r, ms)
        moved = last_q is None or max(abs(q[i] - last_q[i]) for i in range(4)) > DEADBAND
        if b != last_b or r.seq != last_seq or (moved and time.ticks_diff(ms, last_send) >= SEND_MS):
            r.send(b, q)
            last_b, last_q, last_seq, last_send = b, q, r.seq, ms
        wdt.feed()
        gc.collect()
        time.sleep_ms(max(0, 10 - time.ticks_diff(time.ticks_us(), now) // 1000))

main()
