# AtomRemote: an M5Stack Atom Matrix as a BLE HID remote (prototype)

The robot's `remote` node (docs/remote_node.md) holds this remote exclusively. Files:

| file | what |
|---|---|
| `main.py` | MicroPython (v1.29.0, ESP32_GENERIC) firmware: BLE HID gamepad "AtomRemote"; input report 1: 8 buttons (bit 0 = the Atom's button), the orientation quaternion (axes X, Y, Z, Rx = w, x, y, z, x 32767; Mahony on the BMI270 at 100 Hz; axes as M5Stack's diagram: X to the left edge, Y to the back, Z out of the bottom) and on Ry the last output sequence number applied; button edges and echoes at once, orientation at most every 40 ms past a ~0.1° deadband. Output report 2 (little-endian): bits 26-31 a sequence number (1..63); bit 25 the mode: status (bits 0-1 the border: 0 no node, 1 node; bits 4-6 the interior: off, white, green, red X) or pixels (bits 0-24 a mask, bit i = pixel i, row-major from the top-left, one colour). The display (docs/remote_node.md "The LEDs"), drawn in the main loop from the latest write: no link, a yellow segment chasing round the border; linked, a blue border until the node's status; a press not answered by a host write within 300 ms: no node (blue border, a red X for 1 s); a release clears the interior at once. Gyro calibration at power-up (~1 s): keep it still. `test_display.py`: the display offline. Just Works bonding (keys in `/bonds.json`). The hardware watchdog (250 ms, set after a good start) resets a stalled loop: the link drops, the host's dead-man event. A hang with the radio up would otherwise send nothing, which the host cannot tell from a still remote. Holding the button at power-up: safe mode (red, no app). |
| `bmi270.py` | the IMU driver: this Atom Matrix revision has a Bosch **BMI270** (chip ID 0x24 at 0x68), not the MPU6886 its pinout lists; same interface as `mpu6886.py`. The BMI270 outputs nothing until Bosch's configuration file is loaded at every power-up: `/bmi270_config.bin` on the board, the 8192-byte `bmi270_config_file` array of Bosch's `BMI270_SensorAPI` (`bmi270.c`, BSD-3; not in this repo), extracted as its hex bytes. |
| `mahony.py`, `mpu6886.py`, `test_*.py` | the orientation filter (Mahony, 6-DoF, clutch-relative yaw) and the MPU6886 driver, with offline tests |
| `mp.py` | a serial tool over MicroPython's raw REPL (pyserial only): `exec`, `put`, `reset`, `tail`; `--fresh` hard-resets the board and interrupts `main.py` before it starts the watchdog (needed for any upload). |
| `70-atom-remote.rules` | udev: the active seat user may write the remote's hidraw node (the grid). Install once with sudo into `/etc/udev/rules.d/`. Its input node gets seat access as a joystick already. |

Flashing (from the machine the Atom is plugged into; esptool and pyserial in a venv):

```bash
esptool --port /dev/ttyUSB0 erase-flash
esptool --port /dev/ttyUSB0 write-flash 0x1000 ESP32_GENERIC-20260824-v1.29.0.bin    # micropython.org
python mp.py --fresh put main.py /main.py && python mp.py reset
```

Baud rates above 115200 fail on this board's FTDI bridge. Pair once on the robot: `bluetoothctl` → `pair`, `trust`,
`connect` the address the scan shows ("AtomRemote"); it reconnects by itself after that.
