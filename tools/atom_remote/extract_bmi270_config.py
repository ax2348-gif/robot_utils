"""Extract the BMI270's configuration file (the 8192-byte ``bmi270_config_file`` array) from Bosch's BMI270_SensorAPI
``bmi270.c`` and write ``bmi270_config.bin``, checked against the pinned SHA-256 (the blob is Bosch's, BSD-3, not in
this repo; the BMI270 outputs nothing until it is loaded at every power-up).

    curl -LO https://raw.githubusercontent.com/boschsensortec/BMI270_SensorAPI/v2.86.1/bmi270.c
    python extract_bmi270_config.py bmi270.c            # -> bmi270_config.bin

Pinned: BMI270_SensorAPI v2.86.1, bmi270.c SHA-256 SOURCE_SHA256, the blob BLOB_SHA256 (mp.py checks it before a
deploy).
"""
import hashlib
import re
import sys

SOURCE_SHA256 = "f6446867378bbcc90ea97ef6593555de8767ca20b799355c1b37c2cabb7b7b41"
BLOB_SHA256 = "2d75e68e343a13ff99be98261dfbd99d9e8c6f267da9e3c5aeb883276ad178db"
SIZE = 8192


def extract(src: str) -> bytes:
    m = re.search(r"bmi270_config_file\[\]\s*=\s*\{(.*?)\};", src, re.S)
    if not m:
        raise ValueError("no bmi270_config_file[] array")
    blob = bytes(int(h, 16) for h in re.findall(r"0x([0-9A-Fa-f]{2})", m.group(1)))
    if len(blob) != SIZE:
        raise ValueError(f"{len(blob)} bytes, expected {SIZE}")
    return blob


def main(argv) -> int:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    raw = open(argv[1], "rb").read()
    src_sha = hashlib.sha256(raw).hexdigest()
    if src_sha != SOURCE_SHA256:
        print(f"warning: {argv[1]} SHA-256 {src_sha} is not v2.86.1's {SOURCE_SHA256}", file=sys.stderr)
    blob = extract(raw.decode("utf-8", "replace"))
    sha = hashlib.sha256(blob).hexdigest()
    if sha != BLOB_SHA256:
        print(f"error: the blob's SHA-256 {sha} is not the pinned {BLOB_SHA256}", file=sys.stderr)
        return 1
    out = argv[2] if len(argv) > 2 else "bmi270_config.bin"
    with open(out, "wb") as f:
        f.write(blob)
    print(f"{out}: {len(blob)} bytes, sha256 {sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
