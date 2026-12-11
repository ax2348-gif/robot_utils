# OpenArm bench (temporary)

Until the OpenArm work merges into the robot's one checkout, the Pi runs it from a second worktree,
`~/robot_utils_openarm` (branch `feat/openarm-hw`, pushed from the Mac to `~/repos/robot_utils.git`, the `lab`
remote of `~/robot_utils`). The landing page runs from that worktree through a systemd drop-in, and the nodes it
starts run the same code (the frontend forwards its `PYTHONPATH`, frontend/manager.py):

`~/.config/systemd/user/robot-frontend.service.d/openarm-bench.conf`:

```ini
[Service]
WorkingDirectory=/home/botcore/robot_utils_openarm
Environment=PYTHONPATH=/home/botcore/robot_utils_openarm/src:/home/botcore/robot_utils_openarm/rebot_ctl
ExecStart=
ExecStart=/home/botcore/robot_utils/.venv/bin/python -m robot_utils.frontend --config /home/botcore/robot_utils_openarm/deploy/openarm_bench/nodes.yaml
```

Then `systemctl --user daemon-reload && systemctl --user restart robot-frontend`. Back to the reBot checkout: delete the
drop-in, daemon-reload, restart. Nodes already running keep their code until restarted.

Boot nodes run the code of whoever wrote their unit (docs/frontend.md, nodes that start at boot). Ticking **starts at
boot** on this landing page writes that node's unit with this worktree's `PYTHONPATH` (bench-only nodes such as `remote`
need it) and records the choice in `~/.config/robot_utils/boot.yaml`. The power node keeps the reBot checkout's unit
until it is toggled here. `install.sh` from the reBot checkout runs that checkout's `frontend.boot`: until this work
merges there it ignores `boot.yaml` and leaves the units written here alone (their marker line is newer); after, it
rewrites every boot unit to the reBot checkout, so rerun `python -m robot_utils.frontend.boot --config
deploy/openarm_bench/nodes.yaml` from this worktree (with its `PYTHONPATH`) afterwards.

`nodes.yaml` here: the packaged registry plus `arm_left` (the OpenArm's left arm on `can_arm_l`), with the description
and the WBC on the OpenArm profile (the WBC's right arm and base slots empty).
