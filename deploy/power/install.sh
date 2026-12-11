#!/bin/sh
# One-time install (needs sudo) of the power node's root helpers:
#   sudo sh ~/robot_utils/deploy/power/install.sh
# Installs:
# - /usr/local/sbin/robot-cpu-governor, the robot-cpu-governor@.service template, and a polkit rule that lets
#   botcore start only that unit (the CPU governor);
# - /usr/lib/systemd/system-shutdown/robot-ups-poweroff: the last step of every power-off tells the UPS HAT to cut
#   power ~30 s later (docs/power.md, "Shutdown");
# - /usr/local/sbin/robot-power-button and robot-power-button.service (enabled, started): a short press of the Pi 5's
#   power button is a clean power-off (GNOME holds the power key, so logind never acts on it).
# It also removes /etc/systemd/logind.conf.d/60-robot-power-key.conf, an earlier attempt (13b2d00) that could not work.
# Undo: sudo sh install.sh --remove
set -eu
D=$(cd "$(dirname "$0")" && pwd)
if [ "${1:-}" != "--remove" ] && ! command -v i2cget >/dev/null 2>&1; then
    echo "i2c-tools is missing: the UPS shutdown hook needs i2cget / i2cset (sudo apt install i2c-tools)" >&2
    exit 1
fi
if [ "${1:-}" = "--remove" ]; then
    rm -f /usr/local/sbin/robot-cpu-governor /etc/systemd/system/robot-cpu-governor@.service \
          /etc/polkit-1/rules.d/51-botcore-cpu-governor.rules /usr/lib/systemd/system-shutdown/robot-ups-poweroff
    systemctl disable --now robot-power-button.service 2>/dev/null || true
    rm -f /usr/local/sbin/robot-power-button /etc/systemd/system/robot-power-button.service
    systemctl daemon-reload
    echo "removed"; exit 0
fi
install -m 0755 -o root -g root "$D/robot-cpu-governor" /usr/local/sbin/robot-cpu-governor
install -m 0644 -o root -g root "$D/robot-cpu-governor@.service" /etc/systemd/system/robot-cpu-governor@.service
install -m 0644 -o root -g root "$D/51-botcore-cpu-governor.rules" /etc/polkit-1/rules.d/51-botcore-cpu-governor.rules
install -m 0755 -o root -g root "$D/robot-ups-poweroff" /usr/lib/systemd/system-shutdown/robot-ups-poweroff
install -m 0755 -o root -g root "$D/robot-power-button" /usr/local/sbin/robot-power-button
install -m 0644 -o root -g root "$D/robot-power-button.service" /etc/systemd/system/robot-power-button.service
if [ -e /etc/systemd/logind.conf.d/60-robot-power-key.conf ]; then      # 13b2d00's drop-in: did nothing, removed
    rm -f /etc/systemd/logind.conf.d/60-robot-power-key.conf
    systemctl reload systemd-logind
fi
systemctl daemon-reload
systemctl enable --now robot-power-button.service
systemctl restart robot-power-button.service                           # a reinstall runs the new script
echo "installed; the power node uses the UPS shutdown hook from its next power-off (GET /state shutdown.ups_cut)"
echo "power button: $(systemctl is-active robot-power-button.service) (journalctl -u robot-power-button)"
echo "test the CPU governor as botcore (no sudo): systemctl start robot-cpu-governor@schedutil.service && cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor"
