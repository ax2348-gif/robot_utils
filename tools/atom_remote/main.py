# AtomRemote: an M5Stack Atom Matrix (ESP32-PICO-D4) as a BLE HID device (HID over GATT), MicroPython.
#   input  report 1: 8 buttons (bit 0 = the Atom's button, GPIO39), sent on change
#   output report 2: 4 bytes from the host: a 25-bit pixel mask, little-endian (bit i = pixel i, row-major from the
#                    top-left), lit in one fixed colour; until the host's first write the matrix shows the link state
# Just Works bonding (Linux HOGP needs an encrypted link); bond keys kept in /bonds.json.
# The hardware watchdog resets the chip if the main loop stalls (the link drops: the host's dead-man event).
import bluetooth, json, struct, time
from machine import Pin, WDT
from micropython import const
import neopixel

NAME = "AtomRemote"
BTN = Pin(39, Pin.IN)                   # active low (external pull-up on the Atom)
NP = neopixel.NeoPixel(Pin(27), 25)
MAX_LEVEL = 40                          # the matrix gets hot at full brightness
PIXEL = (0, 30, 12)                     # the host's pixels: one fixed colour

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
        with open(self.PATH, "w") as f:
            json.dump(self.d, f)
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
        self.ble.gatts_write(self.h_in, b"\x00")
        self.ble.gatts_write(self.h_in_ref, bytes([1, 1]))                 # report id 1, input
        self.ble.gatts_set_buffer(self.h_out, 8)
        self.ble.gatts_write(self.h_out, bytes(4))
        self.ble.gatts_write(self.h_out_ref, bytes([2, 2]))                # report id 2, output
        self.ble.gatts_write(self.h_pnp, struct.pack("<BHHH", 0x02, 0x303A, 0x4154, 0x0001))  # USB VID src
        self.ble.gatts_write(self.h_batt, b"\x64")
        self.conn = None
        self.secure = False
        self.led(1, 0, 0, MAX_LEVEL)                                       # blue: advertising
        self.advertise()

    def advertise(self):
        self.ble.gap_advertise(50_000, adv_data=adv_payload())

    def irq(self, event, data):
        if event == _IRQ_CENTRAL_CONNECT:
            self.conn, self.secure = data[0], False
            self.led(1, MAX_LEVEL, MAX_LEVEL, 0)                           # yellow: connected, not encrypted
        elif event == _IRQ_CENTRAL_DISCONNECT:
            self.conn, self.secure = None, False
            self.led(1, 0, 0, MAX_LEVEL)
            self.advertise()
        elif event == _IRQ_ENCRYPTION_UPDATE:
            conn, encrypted, authenticated, bonded, key_size = data
            self.secure = bool(encrypted)
            if encrypted:
                self.led(1, 0, MAX_LEVEL, 0)                               # green: encrypted (paired)
        elif event == _IRQ_GATTS_WRITE:
            conn, handle = data
            if handle == self.h_out:
                v = self.ble.gatts_read(self.h_out)
                if len(v) >= 4:
                    self.mask(struct.unpack("<I", bytes(v[:4]))[0])
        elif event == _IRQ_GET_SECRET:
            return self.bonds.get(*data)
        elif event == _IRQ_SET_SECRET:
            return self.bonds.set(*data)
        elif event == _IRQ_PASSKEY_ACTION:
            pass                                                           # Just Works: nothing to show

    def led(self, mode, r, g, b):
        r, g, b = (min(int(x), MAX_LEVEL) for x in (r, g, b))
        for i in range(25):
            y, x = divmod(i, 5)
            on = (mode == 1 or (mode == 2 and (x in (0, 4) or y in (0, 4))) or (mode == 3 and i == 12))
            NP[i] = (r, g, b) if on else (0, 0, 0)
        NP.write()

    def mask(self, m):
        for i in range(25):
            NP[i] = PIXEL if (m >> i) & 1 else (0, 0, 0)
        NP.write()

    def send(self, buttons):
        if self.conn is None:
            return
        self.ble.gatts_write(self.h_in, bytes([buttons]))
        if self.secure:
            try:
                self.ble.gatts_notify(self.conn, self.h_in)
            except OSError:
                pass


def main():
    if not BTN.value():                 # safe mode: button held at power-up -> stay in the REPL, no app
        NP.fill((MAX_LEVEL, 0, 0)); NP.write()
        return
    r = Remote()
    wdt = WDT(timeout=3000)             # after a good start: a stalled loop resets the chip (the link drops)
    last = None
    while True:
        b = 0 if BTN.value() else 1     # pressed = low
        if b != last:
            r.send(b)
            last = b
        wdt.feed()
        time.sleep_ms(10)


main()
