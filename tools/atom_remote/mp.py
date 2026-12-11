"""Tiny MicroPython serial tool over the raw REPL (pyserial only):
    python mp.py exec "print(1)"        run code, print its output
    python mp.py put local [remote]     write a file onto the board
    python mp.py reset                  soft reset (runs boot.py / main.py)
    python mp.py tail SECONDS           print serial output for a while (no reset)
    python mp.py deploy [DIR]           the whole firmware (FILES, from DIR, default: here), each written aside,
                                        checked by SHA-256 on the board, then renamed into place; /deployed.json
                                        records the hashes; then a reset. Implies --fresh.
    python mp.py verify [DIR]           the board's files against DIR's by SHA-256 (stops the app; then a reset).
                                        Implies --fresh. Exit 1 on any difference.
    --fresh (first argument)            hard-reset the board and interrupt main.py in its first second, before it
                                        starts the hardware watchdog (else the watchdog resets it mid-command)
"""
import hashlib
import json
import os
import sys
import time

import serial

PORT = "/dev/ttyUSB0"
# the firmware: what deploy writes and verify checks (bmi270_config.bin is Bosch's, not in the repo: README)
FILES = ("bmi270_config.bin", "mahony.py", "bmi270.py", "main.py")     # main.py last: the app needs the others
BLOB_SHA256 = "2d75e68e343a13ff99be98261dfbd99d9e8c6f267da9e3c5aeb883276ad178db"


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


def put(s, data, remote):
    """Write ``data`` to ``remote`` on the board; returns stderr."""
    out, err = raw_exec(s, f"f=open({remote!r},'wb')")
    for i in range(0, len(data), 256):
        o, e = raw_exec(s, f"f.write({data[i:i + 256]!r})")
        err += e
    o, e = raw_exec(s, "f.close()")
    return err + e


def board_sha256(s, remote):
    """The SHA-256 of a file on the board (None: missing)."""
    out, err = raw_exec(s, "import hashlib, binascii\n"
                           "try:\n h = hashlib.sha256()\n f = open(%r, 'rb')\n"
                           " while True:\n  b = f.read(1024)\n  if not b: break\n  h.update(b)\n"
                           " f.close(); print(binascii.hexlify(h.digest()).decode())\n"
                           "except OSError:\n print('missing')\n" % remote)
    out = out.strip()
    return None if out == "missing" or err else out


def local_files(d):
    files = {}
    for name in FILES:
        data = open(os.path.join(d, name), "rb").read()
        files[name] = (data, hashlib.sha256(data).hexdigest())
    if files["bmi270_config.bin"][1] != BLOB_SHA256:
        raise SystemExit(f"bmi270_config.bin: SHA-256 {files['bmi270_config.bin'][1]} is not Bosch v2.86.1's "
                         f"{BLOB_SHA256} (README: extract_bmi270_config.py)")
    return files


def deploy(s, d):
    files = local_files(d)
    for name, (data, sha) in files.items():
        err = put(s, data, "/" + name + ".new")
        got = board_sha256(s, "/" + name + ".new")
        if err or got != sha:
            raise SystemExit(f"{name}: written {got}, expected {sha} {err}")
        raw_exec(s, f"import os; os.rename({'/' + name + '.new'!r}, {'/' + name!r})")    # atomic on littlefs
        print(f"{name}: {len(data)} bytes, sha256 {sha[:12]}")
    rec = {n: sha for n, (_, sha) in files.items()}
    put(s, json.dumps(rec).encode(), "/deployed.json")
    return 0


def verify(s, d):
    files, bad = local_files(d), 0
    for name, (_, sha) in files.items():
        got = board_sha256(s, "/" + name)
        ok = got == sha
        bad += not ok
        print(f"{name}: {'ok' if ok else 'DIFFERS'} (board {got and got[:12]}, here {sha[:12]})")
    return 1 if bad else 0


def reset(s):
    s.write(b"\x02")                    # leave the raw REPL
    time.sleep(0.1)
    s.write(b"\x04")                    # soft reset: runs main.py


def main(argv):
    argv = list(argv)
    is_fresh = "--fresh" in argv
    if is_fresh:
        argv.remove("--fresh")
    cmd = argv[1]
    is_fresh = is_fresh or cmd in ("deploy", "verify")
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
    if cmd in ("deploy", "verify"):
        d = argv[2] if len(argv) > 2 else "."
        try:
            rc = deploy(s, d) if cmd == "deploy" else verify(s, d)
        finally:
            reset(s)
        return rc
    if cmd == "exec":
        out, err = raw_exec(s, argv[2])
    elif cmd == "put":
        data = open(argv[2], "rb").read()
        remote = argv[3] if len(argv) > 3 else "/" + argv[2].rsplit("/", 1)[-1]
        err = put(s, data, remote)
        out, e = raw_exec(s, f"import os; print(os.stat({remote!r})[6])")
        err += e
    elif cmd == "reset":
        reset(s)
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
