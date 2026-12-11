#!/bin/sh
# One-time install (needs sudo) of the power node's root helpers:
#   sudo sh ~/robot_utils/deploy/power/install.sh
# Installs:
# - /usr/local/sbin/robot-cpu-governor, the robot-cpu-governor@.service template, and a polkit rule that lets
#   botcore start only that unit (the CPU governor);
# - /usr/lib/systemd/system-shutdown/robot-ups-poweroff: the last step of every power-off tells the UPS HAT to cut
#   power ~30 s later (docs/power.md, "Shutdown");
# - /etc/systemd/logind.conf.d/60-robot-power-key.conf: a short press of the Pi 5's power button is a clean power-off
#   even while GNOME holds the power key (applied with `systemctl reload systemd-logind`, no reboot).
# Undo: sudo sh install.sh --remove
set -eu
D=$(cd "$(dirname "$0")" && pwd)
if [ "${1:-}" = "--remove" ]; then
    rm -f /usr/local/sbin/robot-cpu-governor /etc/systemd/system/robot-cpu-governor@.service \
          /etc/polkit-1/rules.d/51-botcore-cpu-governor.rules /usr/lib/systemd/system-shutdown/robot-ups-poweroff \
          /etc/systemd/logind.conf.d/60-robot-power-key.conf
    systemctl daemon-reload
    systemctl reload systemd-logind
    echo "removed"; exit 0
fi
install -m 0755 -o root -g root "$D/robot-cpu-governor" /usr/local/sbin/robot-cpu-governor
install -m 0644 -o root -g root "$D/robot-cpu-governor@.service" /etc/systemd/system/robot-cpu-governor@.service
install -m 0644 -o root -g root "$D/51-botcore-cpu-governor.rules" /etc/polkit-1/rules.d/51-botcore-cpu-governor.rules
install -m 0755 -o root -g root "$D/robot-ups-poweroff" /usr/lib/systemd/system-shutdown/robot-ups-poweroff
install -d -m 0755 -o root -g root /etc/systemd/logind.conf.d
install -m 0644 -o root -g root "$D/60-robot-power-key.conf" /etc/systemd/logind.conf.d/60-robot-power-key.conf
systemctl daemon-reload
systemctl reload systemd-logind
echo "installed; the power node uses the UPS shutdown hook from its next power-off (GET /state shutdown.ups_cut)"
echo "power key: $(systemd-analyze cat-config systemd/logind.conf | grep -E '^(HandlePowerKey|PowerKeyIgnoreInhibited)=' | tr '\n' ' ')"
echo "test the CPU governor as botcore (no sudo): systemctl start robot-cpu-governor@schedutil.service && cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor"
