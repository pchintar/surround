# WorldMerge pilot (training-free)
Two independent SURROUND rollouts explore different trajectories from identical
real-image anchors and meet at a common commanded camera. Reconstruct each from
calibrated cube views, reject unsupported points and visible contradictions, then
use the merged geometry to condition a new rollout. Original model code and
weights are unchanged. This is an experimental static-scene prototype, not a
claim of novelty or reliable world repair.

## Installation
Follow upstream `docs/installation.md` exactly (Python 3.13, matching CUDA/PyTorch,
MapAnything and EGL). Obtain access to the gated SURROUND weights and log in.
From the repository root:

```bash
hf download facebook/surround config.json surround-ar-960/config.json surround-ar-960/model.safetensors --local-dir checkpoints
python -m unittest discover -s tests -p test_worldmerge.py -v
python -m surround.worldmerge.experiment --branches-only
python -m surround.worldmerge.experiment --resume
```

Use an 80 GB GPU if available; actual memory fit must be verified, not assumed.
The first command for experimentation runs two 25-frame AR clips plus MapAnything
reconstruction and CPU fusion. The second reuses them and generates three
25-frame continuations (original anchors, naive union, conflict-aware merge).
Start with the first stage before committing to all five generations. For other
settings use a new output directory. The experiment launches separate Python
processes for GPU reconstruction and generation to release CUDA memory.

Outputs in `outputs/worldmerge`:
- a/b path JSON and rollouts, anchor cloud, calibrated per-view reconstructions.
- pose_report.json per branch: predicted-vs-commanded pose discrepancy after
  reference alignment. A small discrepancy does not verify generated camera fidelity.
- merged.npz and naive.npz: SURROUND-compatible points/colors plus source labels
  (0 original anchors, 1 or 2 branch). Original points/colors are retained exactly.
- merge_report.json: raw/supported/contradicted/retained counts.
- comparison.json: area-weighted panoramic endpoint PSNR and continuation start
  PSNR against both branch endpoints. These are consistency proxies, not ground truth.

## Algorithm and limitations
The pilot uses three sampled panoramas per branch, six 90-degree perspective
faces per panorama, calibrated intrinsics and commanded OpenCV cam-to-world
poses. MapAnything receives known intrinsics and metric poses but predicted depth
is still uncertain. Points use predicted z-depth and calibrated rays, not
independently estimated world coordinates. Actual anchor depth/poses come from
the original image reconstruction. Depth discontinuities and invalid regions
abstain. A generated point requires another distinct panorama's support.
A point in front of another observed surface or different in color at matching
depth is contradictory; a point behind a surface is merely occluded. Original
anchor evidence has veto priority. Near-anchor duplicates are removed in both
baselines. Branches use equal voxel resolution and identical deterministic
deduplication; branch ordering does not change selected point/color values.
Initial thresholds (5 cm + 3% depth tolerance, RGB mean absolute difference 45,
2.5 cm voxels and 3.5 cm anchor radius) are provisional. They need calibration.
Nonconflicting branch points may be dropped by within-branch support or voxel
deduplication; they are not guaranteed to survive exactly. Anchor-memory
preservation does not guarantee anchor appearance in a generated video.
Conflict quarantine is conservative, directional, and can reject valid foreground
geometry if the reconstructor is wrong. No local diffusion inpainting or global
3D consistency is guaranteed. Evaluate visually and on held-out real views
before any research-quality claim. If few points survive, or pose error is large,
investigate reconstruction/alignment rather than tuning against test outcomes.
