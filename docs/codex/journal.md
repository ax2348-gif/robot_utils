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

## 2026-12-13 · Offboard overlays

Replay confirmed agreement of measured FK with MuJoCo in the stationary scene.
Edge fitting recovered much of the loss from small JPEG colour transitions.
The [error breakdown and injected-noise benchmark](../fiducial_benchmark.md) cover
the limits of the calibration and the online estimate. All fusion stays above
the arm nodes. A separate arm estimator would become useful for persistent
state across occlusions or asynchronous observations.

The client proxy consumed the matched sample with the original JPEG and
ran the marker pipeline locally. Two matching viewers shared one upstream feed.
At six frames per second the simulated scene transferred about 117 kB per
frame including about 1.8 kB of extra metadata, versus 576 kB for full RGB-D.
The simulation host spent about 34 ms of CPU time on a two-tag frame in a
standalone timing run. Less than 1 ms was fusion. Robot CPU headroom remains unmeasured.

## 2026-12-13 · Client frontend

The bench registry had 16 local entries. Only remote and ik_wbc declared
dependencies. That graph passed both checks, but many runtime calls are
implicit. The [client frontend](../frontend.md#client-frontend) preserves
upstream ownership across hops. In simulation a second client could see
both hands through the first client's overlay and read the original arm page.
The arm page needed a duplicate JavaScript declaration fixed before it could run.
No physical calibration or robot deployment in this test.

## 2026-12-13 · Installed Anvil tags

The physical left carries 25h9 ID 13 and the right carries ID 2. Robot-specific
description overrides hold that mapping and the indoor RGB samples. The two
colours have nearly equal blue. Red minus green worked well at oblique angles.
Ready presents both tags almost edge-on. A lower wrist with the fingertips
tilted up presents the face to the head camera.

Independent stationary fits used 20 training poses on the left and 18 on the
right. Across 16 held-out poses including eight subsequent checks, the inferred
jaw midpoint and calibrated FK agreed within 6.1 mm. These are local consistency
checks. The fresh floor plane repeated the stored height within 2 mm, but assuming
level arms and nominal joint zeros put both shoulders about 22 mm below CAD.
A few degrees of angular bias explain a similar displacement at these reaches.
Keep the per-arm transforms in perception and leave physical joint zeros and
global mounting coordinates unchanged until independently constrained.

## 2026-12-13 · Shared workstation proxy

The four-core robot reached about 95% busy with the tag viewer open. Median send age in the parked test was 1.02 s, versus about 0.12 s without detection. Sending synchronized input for workstation detection measured 0.20 s before network and host costs. Keep calibration separate from fusion.

The [workstation launcher](../client.md) runs the same checkout with a local recorder and viewer. The recorder uses passive collect sessions. Six simultaneous simulated color and marker viewers shared one feed. Concurrent snapshots saw the same sequence. Test data and host-specific settings stay outside Git.

## 2026-12-13 · A lab circuit and a question in blue

The first survey and subsequent delivery, return, red handoff and blue swap
span base goals 5–132. Of 128 goals, 123 reached. Three ended on late reflex
checks, one on stale estimator data and one on loss of fused heading. At
goal 120 the interrupted move had already covered about 10 cm. Re-read pose
after a stop. A short goal can have zero obstacles and zero observed path.
Keep recent floor evidence with age, pose uncertainty and explicit unknowns.
Treat the mat, casters and the load's swept volume separately.

The craft table visits at goals 26 and 91 ended 2.34 m apart in odometry.
The approaches differed, so only part of this discrepancy may reflect
localization error. A useful replay test is whether a policy can recognize
the table and re-dock relative to its edge and cube before reaching.
Evaluate on a held-out visit. Separate local surface accuracy from long-run
drift and from changes in the arm-to-camera relationship.

After the blue swap all 27 accepted trajectory chunks had a sampled done
state, including a reposition. Three other requests failed planning. The
accepted durations sum to 175 s in a roughly 22-minute writing interval.
That includes approach and withdrawal within chunks. The remaining time
includes observation, wrist recovery, base motion, planning, network waits
and decisions. A useful first automation is an observed stroke with an
ink check. Compare aligned board patches with the hand withdrawn, estimate
missing line segments, then ask for a new approach when the pen has turned.
A good controller trace or a stable motor force alone cannot score a letter.

Priorities for the host are a timestamped local floor history, idempotent
motion requests with separate planning and execution states, and explicit
recorder expiry and gap reporting. The final capture stored masked depth
and pose. Colour stills from the session were useful for the film. If colour
replay is intended, select it explicitly, budget bandwidth on the shared
upstream, and restrict the view to the work surface. Keep raw lab material
out of version control.

## 13 December · Capture and replay

The mapping stream requested color=false throughout. All 20,766 records
carried t_color and none carried a JPEG. Session stills salvaged a film,
but continuous colour is irrecoverable. Use tools/agent_mm/map_capture.py
on privacy-cleared routes. Verify decoded frames, pose and fresh status
before starting and during motion. Keep an explicit reason for any exception.
The client tool has passed synthetic proxy tests only. Check bandwidth and
reflex timing before the next run. The robot and proxy are unchanged.

Offline replay of the return through the couch aisle against the first
five runs gave 7 accepted fixes from 91 single views and 34 using up to
7 trailing keyframes. A flat patch could score a perfect raster overlap
with several different translations. Check competing peaks, spread and
conditioning before using a pose. The full pose graph uses the same data,
so agreement with that graph cannot establish absolute accuracy.
