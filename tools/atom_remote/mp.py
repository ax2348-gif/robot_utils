"""Tiny MicroPython serial tool over the raw REPL (pyserial only):
    python mp.py exec "print(1)"        run code, print its output
    python mp.py put local [remote]     write a file onto the board
    python mp.py reset                  soft reset (runs boot.py / main.py)
    python mp.py tail SECONDS           print serial output for a while (no reset)
    --fresh (first argument)            hard-reset the board and interrupt main.py in its first second, before it
                                        starts the hardware watchdog (else the watchdog resets it mid-command)
"""
import sys
import time

import serial

PORT = "/dev/ttyUSB0"


def open_port():
    s = serial.Serial()
    s.port, s.baudrate, s.timeout = PORT, 115200, 0.1
    s.dtr, s.rts = False, False          # opening must not reset the board (RTS = EN on the Atom)
    s.open()
    return s


def read_until(s, marker, timeout=10.0):
    buf, t0 = b"", time.time()
    while time.time() - t0 < timeout:
        buf += s.read(4096)
        if marker in buf:
            return buf
    raise TimeoutError(f"no {marker!r}; got {buf[-300:]!r}")


def raw_enter(s):
    s.write(b"\r\x03\x03")               # interrupt whatever runs
    time.sleep(0.2)
    s.read(8192)
    s.write(b"\r\x01")                   # raw REPL
    read_until(s, b"raw REPL; CTRL-B to exit\r\n>")


def raw_exec(s, code, timeout=20.0):
    s.write(code.encode() if isinstance(code, str) else code)
    s.write(b"\x04")
    buf = read_until(s, b"OK", timeout)
    t0 = time.time()
    while b"\x04>" not in buf.partition(b"OK")[2]:     # "OK" stdout \x04 stderr \x04>  (keep what came with OK)
        if time.time() - t0 > timeout:
            raise TimeoutError(f"no end of output; got {buf[-300:]!r}")
        buf += s.read(4096)
    out = buf.partition(b"OK")[2]
    stdout, _, rest = out.partition(b"\x04")
    stderr = rest.rpartition(b"\x04>")[0]
    return stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace")


def fresh(s):
    """Hard reset (EN via RTS), then Ctrl-C repeatedly while main.py is still starting (BLE init ~1 s), so it never
    reaches its WDT: the REPL then stays up for as long as needed."""
    s.rts = True; time.sleep(0.1); s.rts = False
    t0 = time.time()
    while time.time() - t0 < 2.5:
        s.write(b"\x03")
        time.sleep(0.05)
    s.read(65536)


def main(argv):
    argv = list(argv)
    is_fresh = "--fresh" in argv
    if is_fresh:
        argv.remove("--fresh")
    cmd = argv[1]
    s = open_port()
    if is_fresh:
        fresh(s)
    if cmd == "tail":
        t0 = time.time()
        while time.time() - t0 < float(argv[2]):
            d = s.read(4096)
            if d:
                sys.stdout.write(d.decode("utf-8", "replace")); sys.stdout.flush()
        return 0
    raw_enter(s)
    if cmd == "exec":
        out, err = raw_exec(s, argv[2])
    elif cmd == "put":
        data = open(argv[2], "rb").read()
        remote = argv[3] if len(argv) > 3 else "/" + argv[2].rsplit("/", 1)[-1]
        out, err = raw_exec(s, f"f=open({remote!r},'wb')")
        for i in range(0, len(data), 256):
            o, e = raw_exec(s, f"f.write({data[i:i + 256]!r})")
            err += e
        o, e = raw_exec(s, f"f.close(); import os; print(os.stat({remote!r})[6])")
        out, err = out + o, err + e
    elif cmd == "reset":
        s.write(b"\x02")                 # leave the raw REPL
        time.sleep(0.1)
        s.write(b"\x04")                 # soft reset: runs main.py
        out, err = "soft reset\n", ""
    else:
        raise SystemExit(__doc__)
    sys.stdout.write(out)
    if err:
        sys.stderr.write(err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
