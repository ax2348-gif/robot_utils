# Offline RGB point cloud

Use a completed recording with camera.color, description.json and a fresh SLAM map with its matching trajectory JSON. Run in a Python environment with the project, SciPy and OpenCV installed. The fiducials extra includes both.

```sh
PYTHONPATH=src .client/python -m robot_utils.nodes.lidar_slam.color \
  .client/recordings/20261221-010345-4e00bf67 \
  .client/lidar-maps/20261221-010345-4e00bf67-1797833477530829000.npz \
  .client/lidar-maps/office-color.ply
```

Choose a new output path on each run. The script writes a binary little-endian XYZ/RGB PLY in map metres and an oblique PNG preview. The preview clips height to −0.12 through 2.25 m and trims the outer extent. The PLY includes all painted points, including possible outliers. It may retain people and private office details.

Each optimized keyframe must match a unique corrected trajectory pose. The script takes the closest camera sensor timestamp within 25 ms, interpolates XYZ and yaw over the remaining interval and applies the recorded base-to-color transform and lens calibration. A sparse depth buffer spanning five neighboring keyframes rejects likely occlusions. Each point takes an average of available RGB observations weighted toward its own keyframe. Unseen points are omitted. Keep the original map for complete geometry.

The office recording matched all 741 keyframes. Median absolute time separation was 8.60 ms and the 99th percentile was 16.42 ms. The export contains 1,037,688 of 2,719,514 points. The chest camera looks downward so floor coverage is much denser than upper wall coverage. Clock bias, extrinsic error, dynamic objects, sparse visibility and the gap between the camera and LiDAR can all cause miscoloring. These timestamps measure association, not calibration accuracy.
