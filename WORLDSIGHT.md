# WorldSight

Two opt-in inference changes for the released autoregressive checkpoint:

- `--lean-preparation`: skip the unconditioned target VAE encoding and the generic sampler's unused noise/mask initialization. The actual render and input images are still encoded. Verified identical generated latent hashes on the NYC example; other shapes and scenes need validation.
- `--width-only`: retain full height and the original global VAE attention, crop the local decoder tail progressively only in width, then extract the centered approximately 90x90-degree equirectangular rectangle. This returns a **crop, not a complete panorama or a rectilinear perspective projection**. The output folder includes `viewport.json` with pixel bounds in the original ERP. Numerical equivalence is approximate in BF16 because cuDNN may select a different accumulation schedule.
- `--worldsight`: both options.
- `--profile`: synchronized prepare, rollout, and decode timings; CUDA allocated and reserved memory peaks; generated latent hash; total invocation time including checkpoint loading and output handling.

Example (inside the configured runtime, with an existing render):

```bash
python -m surround.generate --images demo/nyc_living/images \
  --render outputs/worldmerge/query_anchor_only/render.mp4 \
  --prompt demo/nyc_living/prompt.txt --checkpoint checkpoints/surround-ar-960 \
  --output outputs/worldsight_clean --worldsight --profile
```

Remove `--worldsight` for the original full-panorama baseline; use separate output folders.
For an isolated preparation comparison use `--lean-preparation --profile` with the full-panorama output.
Compare stage absolute allocation peaks and incremental peaks, not reserved memory alone.
The placeholder and render encodes run sequentially; since the render is still encoded, dropping the dummy encode does not necessarily lower the preparation peak. It eliminates dead allocations/work and their associated memory traffic.

Previous exploratory methods and experimental diagnostics are available in Git history, not in the clean inference path.

## Experimental render-encoder memory reduction

On the eager Wan encoder, `SURROUND_RENDER_ENCODER=packed` avoids the full
cache concatenation before padding, releases previous chunk cache entries
as they are replaced, and reuses normalization output storage without
changing the arithmetic order. It leaves all convolution input shapes,
weights, temporal chunk sizes, rollout and decoding unchanged. This is an
opt-in experiment, not a verified lossless optimization yet.

Compare separate runs using `SURROUND_RENDER_ENCODER=baseline` and
`SURROUND_RENDER_ENCODER=packed`, both with `--worldsight --profile` and
identical input/seed. The render-encode record reports its elapsed time
and SHA256; overall preparation peak is still measured by the original
stage profiler. Require identical render and generated latent hashes,
lower preparation peak and no latency regression before adopting.
Run `python -m unittest discover -s tests -p test_render_encoder.py -v`
in the installed environment for padding and norm equivalence tests.
