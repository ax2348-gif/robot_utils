# Where did the simulated hand error come from?

## Stationary replay, 2026-12-13

The original bimanual overlay at 1280×720 (JPEG quality 94, purple and blue) used
45 and 30 mm jaw gaps. A replay of its stationary joint state used the same model
version and reproduced the detected corners exactly. MuJoCo's optical camera and
end-link body transforms provided the reference. The live samples and replay were
separate captures, so this comparison only establishes agreement at this stationary pose.

| Measurement or controlled substitution | Left TCP, mm | Right TCP, mm |
|---|---:|---:|
| Measured FK versus MuJoCo | <0.001 | <0.001 |
| Exact corners through the square solver, correct intrinsics | <0.001 | <0.001 |
| Exact corners with the old principal point | 0.402 | 0.438 |
| Original detector on uncompressed RGB, correct intrinsics | 1.766 | 3.116 |
| Original detector on JPEG, correct intrinsics | 4.009 | 5.552 |
| Original live detector on JPEG, old principal point | 4.264 | 5.312 |
| Robust edge intersections on JPEG, correct intrinsics | 0.632 | 0.289 |

These are alternative pipeline errors. Their magnitudes do not add. The principal
point changes from (640, 360) to (639.5, 359.5) for OpenCV pixel centres. A shift
can partially cancel a detector error. JPEG raised the old corner RMS from
0.219 to 0.679 pixels on the left and 0.360 to 0.930 on the right. The solver's
own reprojection residual was only 0.23 and 0.24 pixels. A biased quadrilateral
can be consistent with a different pose. Rotation error then moves the fingertips
and TCP by different amounts because they are offset from the tag centre.

Over 118 detections from the first 60 views, the revised detector and intrinsics
reduced median TCP error from 3.72 to 0.76 mm and 90th percentile from 7.36 to
1.95 mm. These are development views with the true simulated mount.

## Held-out comparison

Run `python tools/benchmark_fiducials.py` with the sim and fiducials extras.
The benchmark renders 100 stationary views locally, uses the first 60 for fitting
and internal validation and reserves 40 for evaluation. It injects a fixed camera
transform error, a 1 mm and 0.01 rad mount error and two levels of random
FK perturbation at the tag centre. Mount prior standard deviations are 1 mm
and 0.5 degrees for this experiment. No synthetic fit is suitable for hardware.

Median TCP error in mm on the same accepted images in each row, rounded to two decimals.

| FK perturbation SD | Arm | Accepted | Raw FK | Calibrated FK | Nominal vision | Calibrated vision | Fused |
|---|---|---:|---:|---:|---:|---:|---:|
| 1.5 mm, 0.5° | Left | 40/40 | 17.70 | 2.41 | 1.52 | 0.99 | 0.97 |
| 1.5 mm, 0.5° | Right | 40/40 | 23.02 | 2.83 | 1.92 | 0.78 | 0.82 |
| 0.3 mm, 0.1° | Left | 36/40 | 17.46 | 0.57 | 1.51 | 0.84 | 0.41 |
| 0.3 mm, 0.1° | Right | 40/40 | 22.41 | 0.76 | 1.92 | 0.81 | 0.69 |

With noisy FK the dominant improvement came from calibration and better visual
localisation. The fitted translation SD was 1.42 and 1.50 mm, the rotation SD
0.53 and 0.52 degrees. Fusion helped more with repeatable FK. Four low-noise
left observations failed the gate. The simple noise model is imperfect and the
accepted subset can be optimistic. Inspect midpoint errors too. On the noisier
right arm the median fused midpoint error was 2.57 mm versus 1.94 mm with nominal
vision. Fitting to a narrow pose distribution can improve the TCP and still bias
the jaw centre. The simulator shares geometry across rendering and FK, and these
results do not predict physical alignment, latency under motion or contact accuracy.
