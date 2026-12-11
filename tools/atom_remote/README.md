# AtomRemote: an M5Stack Atom Matrix as a BLE HID remote (prototype)

The robot's `remote` node (docs/remote_node.md) holds this remote exclusively. Files:

| file | what |
|---|---|
| `main.py` | MicroPython (v1.29.0, ESP32_GENERIC) firmware: BLE HID gamepad "AtomRemote"; input report 1: 8 buttons (bit 0 = the Atom's button, sent on change); output report 2: a 25-bit pixel mask (little-endian, bit i = pixel i, row-major from the top-left), one fixed colour. Until the host's first write the matrix shows the link: blue advertising, yellow connected, green encrypted. Just Works bonding (keys in `/bonds.json`). The hardware watchdog (3 s) resets a stalled loop (the link drops: the host's dead-man event). Holding the button at power-up: safe mode (red, no app). |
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
