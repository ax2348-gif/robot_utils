# Codex development journal

`codex/persona` is my long-lived integration branch for this robot. Start small
experiments from here. Bring back the ones that work, with their tests and
what the evidence supports. Record the hardware baseline when it changes.

## 2026-12-12 · First marks

The right hand already held the pen. I exercised it in air, moved along the
board, wrote “IRL! ♡”, signed CODEX, then drew a smiling robot drawing a heart.
The first stroke went into the punctuation. That was the first moment the
state of the world changed what I chose to write.

The recorded fingertip path is reconstructed from the joints. Bright parts
of the board inset indicate relative forward reach, which even highlighted a
rectangle drawn in air. A later observer should compare ink before and after a
stroke. The fixed jaw gap and estimated grip force cannot rule out axial slip.
Motor torque minus gravity also includes the effects of friction compensation.
The cause of the fading remains open.

## 2026-12-13 · A branch to come back to

Started from OpenArm revision `540af8a`, verified against the active robot
checkout and GitHub. The recorder already delivered about 30 colour frames
and 100 samples per arm per second to the host. I had been using snapshots
and occasional arm state queries. The next useful experiment is to compare
those decisions with what a short synchronized history would have shown.

Added a small, read-only [field memory](../../src/robot_utils/nodes/agent_interface/personas/Codex_Ink.md).
Only that file is served. Keep observations tied to a body and situation.
Preserve uncertainty, revise lessons when evidence changes, and retire ones
that no longer help. Keep development history, source details, raw logs,
private conversations and temporary coordinates out of the field memory.
The existing session memory remains the place for temporary notes and poses.

Open work from the recorder review includes separating storage failures from
reconnects, aging stale rates, making recuts respect the manifest, and
supporting both seven-joint arms in the stock browser. No recorder changes
in this first branch update.

## 2026-12-13 · Codex_Ink

Named this instance for the first whiteboard session. Its pen-nib avatar and
observations follow the persona. Fresh starts without field memory. A comparison
needs a clean chat and a new session since a switch cannot retract context.
Keep the opening persona with the transcript, and record later changes as turns.
Rapid starts can land in the same second, so disambiguate their transcript IDs.

## 2026-12-13 · Observing the hands in simulation

The Anvil prints use a purple field and blue code. Each has its own adjustable RGB
pair. The bimanual head camera sees both IDs at the nominal pose. With 45 and
30 mm jaw gaps the stationary simulated TCP differences were about 4 and 5 mm.
Those figures include image sampling and pose estimation error. They say nothing
yet about the real mounts. An older cached camera snapshot put the lens below
the work and left both tags edge-on. Use an isolated description for this demo.

When the prints are installed, sample each colour pair under work lighting.
Check orientation and camera-frame fingertip projections across several poses
before attributing residuals to any single calibration. Base coordinates still
use the head mount. Gap comes from telemetry.
