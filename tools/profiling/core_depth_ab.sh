#!/bin/bash
# The core test twice back to back under live teleop (run on the Mac, while the operator teleoperates throughout):
#   1. reduced: the head camera's depth OFF (camera setting), the consumer reads colour (MJPG), IMU and every row stream
#   2. full:    depth back ON, the consumer reads colour + depth (DEPTH: zlib by default, or rvl / raw), IMU and
#               every row stream
# Each window is core_openarm.py (60 s; ~80 s with its consumer's lead and tail), so ~3 min in all. Ends with depth ON
# (the camera's normal setting). Nothing is written on the Pi; reports land in OUT (default ~/robot_profiles/<date>).
#   [DEPTH=zlib|rvl|raw] bash tools/profiling/core_depth_ab.sh [OUT] [SECONDS]
set -u
cd "$(dirname "$0")/../.."
OUT=${1:-$HOME/robot_profiles/$(date +%Y%m%d-%H%M)}
SEC=${2:-60}
mkdir -p "$OUT"
depth() {   # on | off
  local v=$([ "$1" = on ] && echo true || echo false)
  ssh botcore "curl -s -m 60 -X POST localhost/nodes/camera/settings -H 'Content-Type: application/json' \
    -d '{\"streams\":{\"depth\":$v}}'" |
    python3 -c "import json,sys; d=json.load(sys.stdin); s=d.get('settings') or d; print('  camera streams:', [k for k,v in (s.get('streams') or {}).items() if v] or d)"
}
trap 'echo "== restore: depth on"; depth on' EXIT
echo "== 1/2 reduced core: depth off  ($(date +%T))"; depth off; sleep 3
HEAD_STREAMS=color python3 tools/profiling/core_openarm.py "$OUT" reduced_depth_off "$SEC" > "$OUT/reduced_depth_off.txt" 2>&1
echo "== 2/2 full core: depth on  ($(date +%T))"; depth on; trap - EXIT; sleep 3
DEPTH=${DEPTH:-zlib} python3 tools/profiling/core_openarm.py "$OUT" full_depth_on "$SEC" > "$OUT/full_depth_on.txt" 2>&1
echo "== done ($(date +%T)): $OUT"
python3 - "$OUT" <<'EOF'
import json, sys
for name in ("reduced_depth_off", "full_depth_on"):
    try:
        d = json.load(open(f"{sys.argv[1]}/{name}.json"))
    except (OSError, ValueError) as e:
        print(f"{name}: no report ({e})"); continue
    pi, lp, c = d.get("pi") or {}, d.get("loops") or {}, (d.get("consumer") or {}).get("streams") or {}
    ik = lp.get("ik_teleop") or {}
    print(f"{name:18s} armed {d['teleop']['start'].get('armed')}->{d['teleop']['end'].get('armed')} | Pi busy "
          f"{(pi.get('core_busy_pct') or {}).get('cpu')}% psi {pi.get('psi_cpu_some_pct')} | ik_teleop overruns "
          f"{ik.get('new_overruns')} compute {ik.get('compute_ms')} ms | swerve {(lp.get('swerve') or {}).get('rate_hz')} Hz | "
          f"camera fps {(c.get('camera') or {}).get('fps')}")
    print(f"{'':18s} node CPU {pi.get('node_cpu_pct')}")
EOF
