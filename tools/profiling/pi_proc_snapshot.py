"""The Pi side of the OpenArm core test (tools/profiling/core_openarm.py): reads /proc only (no streams, no HTTP) and
prints one JSON line to stdout; writes nothing, so it is fed over ssh and never stored on the Pi:

  ssh botcore 'python3 - SECONDS LABEL' < tools/profiling/pi_proc_snapshot.py

Per core busy %, each node's whole process tree CPU %, the top other processes, PSI cpu "some", temperature, load.
Standard library only (the Pi's system python3).
"""
import json, os, sys, time
DUR = float(sys.argv[1]); LABEL = sys.argv[2]
TCK = os.sysconf("SC_CLK_TCK")
def stat():
    out = {}
    for l in open("/proc/stat"):
        if l.startswith("cpu"):
            f = l.split(); out[f[0]] = list(map(int, f[1:8]))
    return out
def procs():
    out = {}
    for pid in os.listdir("/proc"):
        if not pid.isdigit(): continue
        try:
            s = open(f"/proc/{pid}/stat").read(); r = s.rsplit(")", 1)[1].split()
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
            out[int(pid)] = (int(r[1]), int(r[11]) + int(r[12]), cmd, s[s.index("(") + 1:s.rindex(")")])
        except (OSError, IndexError, ValueError): pass
    return out
def psi():
    for l in open("/proc/pressure/cpu"):
        if l.startswith("some"): return int(l.split("total=")[1])
c0, p0, s0, t0 = stat(), procs(), psi(), time.monotonic()
temps = []
while time.monotonic() - t0 < DUR:
    temps.append(int(open("/sys/class/thermal/thermal_zone0/temp").read()) / 1000); time.sleep(1)
c1, p1, s1, dt = stat(), procs(), psi(), time.monotonic() - t0
roots = {p: v[2][v[2].index(b"--name") + 1].decode() for p, v in p1.items() if b"robot_utils.nodes." in b" ".join(v[2]) and b"--name" in v[2]}
def owner(p):
    for _ in range(8):
        if p in roots: return roots[p]
        p = p1[p][0] if p in p1 else 0
        if p <= 1: return None
    return None
node, other = {}, {}
for p, v in p1.items():
    if p not in p0: continue
    d = 100 * (v[1] - p0[p][1]) / TCK / dt
    n = owner(p)
    if n: node[n] = node.get(n, 0) + d
    else: other[v[3]] = other.get(v[3], 0) + d
cores = {}
for k in c1:
    a, b = c0[k], c1[k]; tot = sum(b) - sum(a); idle = (b[3] - a[3]) + (b[4] - a[4])
    cores[k] = round(100 * (tot - idle) / tot, 1)
print(json.dumps({"label": LABEL, "s": round(dt, 1), "core_busy_pct": cores, "psi_cpu_some_pct": round(100 * (s1 - s0) / 1e6 / dt, 1),
                  "node_cpu_pct": {k: round(v, 1) for k, v in sorted(node.items(), key=lambda x: -x[1])},
                  "node_total_pct": round(sum(node.values()), 1),
                  "other_top_pct": {k: round(v, 1) for k, v in sorted(other.items(), key=lambda x: -x[1])[:8]},
                  "temp_max": max(temps), "load_avg": open("/proc/loadavg").read().split()[:3]}))
