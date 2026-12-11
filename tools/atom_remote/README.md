# AtomRemote: an M5Stack Atom Matrix as a BLE HID remote (prototype)

The robot's `remote` node (docs/remote_node.md) holds this remote exclusively. Files:

| file | what |
|---|---|
| `main.py` | MicroPython (v1.29.0, ESP32_GENERIC) firmware: BLE HID gamepad "AtomRemote"; input report 1: 8 buttons (bit 0 = the Atom's button), the orientation quaternion (axes X, Y, Z, Rx = w, x, y, z, x 32767; Mahony on the BMI270 at 100 Hz; axes as M5Stack's diagram: X to the left edge, Y to the back, Z out of the bottom) and on Ry the last output sequence number applied; button edges and echoes at once, orientation at most every 40 ms past a ~0.1° deadband. Output report 2 (little-endian): bits 26-31 a sequence number (1..63); bit 25 the mode: status (bits 0-1 the border: 0 no node, 1 node; bits 4-6 the interior: off, white, green, red X) or pixels (bits 0-24 a mask, bit i = pixel i, row-major from the top-left, one colour). The display (docs/remote_node.md "The LEDs"), drawn in the main loop from the latest write: no link, a yellow segment chasing round the border; linked, a blue border until the node's status; a press not answered by a host write within 300 ms: no node (blue border, a red X for 1 s); a release clears the interior at once. Gyro calibration at power-up (~1 s): keep it still. `test_display.py`: the display offline. Just Works bonding (keys in `/bonds.json`). The hardware watchdog (250 ms, set after a good start) resets a stalled loop: the link drops, the host's dead-man event. A hang with the radio up would otherwise send nothing, which the host cannot tell from a still remote. Holding the button at power-up: safe mode (red, no app; only at a power-on or EN reset, never after a watchdog reset). Robustness: the IMU starts before the radio, and any failure in the app (a missing or corrupt blob, a dead IMU, an exception) turns the radio off, shows a red X and resets (the host sees a link loss, never a silent remote); IMU read errors are retried 5 times (10 ms apart) first; a notify that fails is retried until sent (a release is never lost); the button is debounced (20 ms) and not reported pressed until it has been released on the current link (a button held through a reconnect is not a new press); the gyro calibration is kept when the remote was still (spread < 0.02 rad/s, saved to `/gyro_bias.json`), else the last good one is used; bond keys and the saved bias are written aside, then renamed. `test_firmware.py` runs the app loop offline (stubs), `test_display.py` the display. |
| `bmi270.py` | the IMU driver: this Atom Matrix revision has a Bosch **BMI270** (chip ID 0x24 at 0x68), not the MPU6886 its pinout lists; same interface as `mpu6886.py`. The gyro's z → x cross-axis sensitivity is compensated as Bosch's API does (the chip's own factor GYR_CAS from feature page 0; x −= GYR_CAS·z/512 on the raw data): without it a turn about z leaks into a false tilt, seen as yaw-to-translation coupling in angle mode. `test_bmi270.py`: offline. The BMI270 outputs nothing until Bosch's configuration file is loaded at every power-up: `/bmi270_config.bin` on the board, the 8192-byte `bmi270_config_file` array of Bosch's `BMI270_SensorAPI` (`bmi270.c`, BSD-3; not in this repo), extracted as its hex bytes. |
| `mahony.py`, `mpu6886.py`, `test_*.py` | the orientation filter (Mahony, 6-DoF, clutch-relative yaw) and the MPU6886 driver, with offline tests |
| `mp.py` | a serial tool over MicroPython's raw REPL (pyserial only): `deploy` and `verify` (the whole firmware, by SHA-256), `exec`, `put`, `reset`, `tail`; `--fresh` hard-resets the board and interrupts `main.py` before it starts the watchdog (needed for any upload). |
| `extract_bmi270_config.py` | `bmi270_config.bin` from Bosch's `bmi270.c` v2.86.1, checked against the pinned SHA-256. |
| `70-atom-remote.rules` | udev: the active seat user may write the remote's hidraw node (the grid). Install once with sudo into `/etc/udev/rules.d/`. Its input node gets seat access as a joystick already. |

Everything on the board is pinned here:

| what | pin |
|---|---|
| MicroPython | `ESP32_GENERIC-20260824-v1.29.0.bin` (micropython.org), SHA-256 `e67ad6015a0a504c1fec9aa9bbf589d0432ed28e62546f4f8dd8a147f8bd95f6` |
| the app | `main.py`, `bmi270.py`, `mahony.py` from this directory (`mp.py` `FILES`) |
| the BMI270 config | `bmi270_config.bin`: Bosch BMI270_SensorAPI **v2.86.1** `bmi270.c` (SHA-256 `f6446867…7b41`), extracted by `extract_bmi270_config.py`, SHA-256 `2d75e68e…78db` (checked before every deploy) |
| the version | `FW_VERSION` in `main.py`, sent as the PnP ID's product version: the remote node reads it live over BlueZ's D-Bus at every connect (the kernel's input `id/version` is BlueZ's cached copy, not updated by a reflash) and does not drive unless it is the node's `FIRMWARE`. **Bump both together** whenever the reports' meaning changes |
| the factory firmware | a full 4 MB read-back before the first flash: `~/atom_hid/backup_atom_matrix_full_4MB.bin` on erid, SHA-256 `9cd492f9…88f6` (`esptool write-flash 0 <it>` restores it) |

Flashing (from the machine the Atom is plugged into; esptool and pyserial in a venv), once per board:

```bash
esptool --port /dev/ttyUSB0 erase-flash
esptool --port /dev/ttyUSB0 write-flash 0x1000 ESP32_GENERIC-20260824-v1.29.0.bin
```

The app (the first time, and after every change), from a directory with `FILES` in it:

```bash
curl -LO https://raw.githubusercontent.com/boschsensortec/BMI270_SensorAPI/v2.86.1/bmi270.c
python extract_bmi270_config.py bmi270.c
python mp.py deploy        # each file written aside, its SHA-256 checked on the board, renamed into place; a reset
python mp.py verify        # the board against these files (stops the app; then a reset)
```

`deploy` and `verify` interrupt the running app (the remote drops off the robot for a few seconds). `/deployed.json`
on the board records the hashes deployed. A single file: `python mp.py --fresh put main.py /main.py && python mp.py
reset` (not atomic; `deploy` is).

Baud rates above 115200 fail on this board's FTDI bridge. Pair once on the robot: `bluetoothctl` → `pair`, `trust`,
`connect` the address the scan shows ("AtomRemote"); it reconnects by itself after that.
