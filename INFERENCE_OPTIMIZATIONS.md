# Optional autoregressive inference optimizations

The default generation path is unchanged. Two independent options apply to the
released vision-only autoregressive checkpoints:

- `--lean-preparation`: skip encoding the unconditioned target and the generic
  diffusion sampler's unused noise/mask initialization. Input photographs and
  rendered conditioning are still encoded, and the AR sampler is unchanged.
- `--width-only`: retain the full latent panorama, global VAE attention and
  temporal caches. Restrict the local decoder tail in width using its spatial
  dependencies and return a centered, approximately 90° × 90° equirectangular
  crop (not a panorama or rectilinear perspective image). The output's
  `viewport.json` records its bounds in the full panorama. Different convolution
  shapes can change floating-point rounding, so this is near-lossless rather
  than bitwise identical.

## Reproducing the NYC Living benchmark

Use the official seven photos, prompt and 81-frame path. Generate the conditioning
render once using the standard reconstruction/rendering tools, then reuse the
same render for each configuration. Use a fresh output directory for each trial.

```bash
python -m unittest discover -s tests -p test_inference_optimizations.py

set -o pipefail
root=outputs/nyc_benchmark
mkdir -p "$root"
for mode in baseline preparation combined; do
    flags=()
    [ "$mode" = preparation ] && flags=(--lean-preparation)
    [ "$mode" = combined ] && flags=(--lean-preparation --width-only)
    python -u -m surround.generate \
        --images demo/nyc_living/images \
        --render outputs/official81/render.mp4 \
        --prompt demo/nyc_living/prompt.txt \
        --checkpoint checkpoints/surround-ar-960 \
        --output "$root/$mode" --seed 1 --profile "${flags[@]}" \
        2>&1 | tee "$root/$mode.log" || break
done
```

`--profile` is optional benchmark instrumentation: synchronized stage latency,
allocated/reserved GPU memory, generated latent SHA256 and invocation time.
Compare the original video against the exact viewport bounds. The input
preparation change should preserve the latent hash and decoded RGB exactly.
The combined path should preserve the latent hash and produce a near-identical
crop. The Replica evaluation helpers remain in `scripts/`, separate from
inference code.
