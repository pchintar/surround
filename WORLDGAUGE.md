# WorldGauge: controlled yaw-equivariance audit

This pilot is independent of WorldMerge. It retains the original reconstruction
and changes only the coordinate frame of an already rendered ERP video. In an
AR rollout, every initial and intermediate Gaussian noise draw is shifted by
the same fraction of latent width. A 90-degree local rightward yaw corresponds
to moving content left by one quarter of the ERP width. Inverse-shifting the
output permits exact spherical alignment, with no depth estimate or flow.
The zero-yaw pathway performs the original operation (no extra copies).
The test is an empirical reliability signal, not a hallucination certificate:
a model can consistently hallucinate, and its errors can include pose errors.

## Existing-output pilot (inside Singularity)

```bash
python -m surround.worldgauge.audit \
  --render outputs/worldmerge/a/render.mp4 \
  --images demo/nyc_living/images \
  --existing-baseline outputs/worldmerge/a/seed1/vision.mp4 \
  --output outputs/worldgauge
```

Existing baseline must be from identical inputs, seed, checkpoint and GPU.
This runs two additional rollouts. Omit --existing-baseline for a fresh baseline.
The conditioning video is re-encoded losslessly and verified per decoded RGB
pixel before generation. Output includes spherical weighted PSNR and MAE for
each frame, averages, and last-frame disagreement maps.

## Held-out test (host first, not Singularity)
Requires the previously reconstructed seven original images in
outputs/worldmerge/anchor. One image is excluded from both the reconstructed
cloud and appearance prefix. The all-view estimate provides the reference
camera calibration ONLY (not scene appearance conditioning). Similarity
alignment fits corresponding common camera poses. Large alignment error
invalidates the test. Estimated poses are not exact physical ground truth.

```bash
python -m surround.worldgauge.holdout select
python -m surround.worldmerge.reconstruct --images outputs/worldgauge_holdout/images --output outputs/worldgauge_holdout/anchor
python -m surround.worldgauge.holdout path
python -m surround.tools.render_point_cloud --points outputs/worldgauge_holdout/anchor/cloud.npz --path outputs/worldgauge_holdout/path.json --output outputs/worldgauge_holdout/render.mp4
```

Inside Singularity:

```bash
python -m surround.worldgauge.audit \
  --render outputs/worldgauge_holdout/render.mp4 \
  --images outputs/worldgauge_holdout/images \
  --reference outputs/worldgauge_holdout/reference.npz \
  --output outputs/worldgauge_holdout/audit
```

This runs three independent GPU rollouts, with matching seed and rotated noise
in the gauge trial, and an unmatched seed in the uncertainty baseline. The last
frame is projected to the held-out camera viewport. Compare 16x16 patch-level
pixel MAE prediction via Spearman correlation, AUROC (top quarter of errors),
and retained-patch risk at four coverages. Missing original geometry is an
additional baseline (approximate RGB occupancy proxy). This one-scene test is a
pilot, not sufficient to establish calibration or generalization; the fixed
prompt describes the room and may mention held-out content. For rigorous
evaluation, use prompts constructed from the remaining inputs, external
ground-truth camera poses and many scenes, plus multiple seeds and yaw offsets.

```bash
python -m unittest discover -s tests -p test_worldgauge.py -v
```
