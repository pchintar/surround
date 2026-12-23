# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Generate a 360° video with Surround from input images, their point cloud, a camera path and a prompt.

    python -m surround.generate --images images/ --points cloud.npz --path path.json \\
        --prompt prompt.txt --checkpoint checkpoints/surround-bidir-960 --output outputs/my_scene

This renders the point cloud along the camera path, writes the inference request with the
sampling the checkpoint was made for (40 steps for the bidirectional checkpoints, 4 for the
autoregressive ones) and runs it. The output folder ends up with:

    render.mp4           the point cloud rendered along the path, as the model sees it
    request.jsonl        the inference request
    seed1/vision.mp4     the generated video (one folder per seed)

``--render`` reuses an existing render instead, for example to try another ``--seed``. Run it on
one GPU; the step-by-step tools in ``surround.tools`` and ``surround.inference.cli`` cover
everything else.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from unittest.mock import patch
from pathlib import Path

# Inference settings for one sample on one GPU, as the released checkpoints were validated.
_ENGINE_FLAGS = (
    "--parallelism-preset", "latency",
    "--max-num-seqs", "1",
    "--no-guardrails",
    "--no-use-torch-compile",
    "--no-use-ema-weights",
)


def _render(points: Path, path: Path, output: Path, model: str) -> None:
    from surround.tools import render_point_cloud as renderer_module

    cameras, fps = renderer_module.load_path(path)
    frames = len(cameras)
    if (frames - 1) % 4 != 0:
        raise ValueError(f"{path} has {frames} cameras; Surround needs 4n + 1 frames")
    if model == "ar" and (frames + 3) % 28 != 0:
        raise ValueError(f"{path} has {frames} cameras; autoregressive models need 28k - 3 frames")
    point_xyz, colors = renderer_module.load_point_cloud(points)
    renderer = renderer_module.EquirectangularRenderer(point_xyz, colors)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        renderer_module.write_video((renderer.render(c2w) for c2w in cameras), output, fps)
    finally:
        renderer.close()
    print(f"rendered {frames} frames at {fps:g} fps to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", type=Path, required=True, help="folder of the input images")
    parser.add_argument("--points", type=Path, help="point cloud .npz of the input images")
    parser.add_argument("--path", type=Path, help="camera path .json")
    parser.add_argument("--render", type=Path, help="an existing render, instead of --points and --path")
    parser.add_argument("--prompt", required=True, help="the prompt, or a text file holding it")
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint folder")
    parser.add_argument("--output", type=Path, required=True, help="output folder")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lean-preparation", action="store_true", help="skip unused AR target preparation")
    parser.add_argument("--width-only", action="store_true", help="output the centered ~90 degree ERP crop, not a full panorama")
    parser.add_argument("--worldsight", action="store_true", help="enable lean preparation and width-only decoding")
    parser.add_argument("--profile", action="store_true", help="report stage latency and CUDA memory")
    args = parser.parse_args()
    if args.render is None and (args.points is None or args.path is None):
        parser.error("give --points and --path, or --render")
    if args.render is not None and (args.points is not None or args.path is not None):
        parser.error("give --points and --path, or --render, not both")

    from surround.inference import cli
    from surround.inference.checkpoint_contract import is_autoregressive_point_cloud_checkpoint
    from surround.tools.make_request import build_request, write_request

    config_file = args.checkpoint / "config.json"
    if not config_file.is_file():
        raise ValueError(f"{args.checkpoint} has no config.json; pass a downloaded checkpoint folder")
    model = "ar" if is_autoregressive_point_cloud_checkpoint(config_file) else "bidir"
    lean = args.lean_preparation or args.worldsight
    viewport = args.width_only or args.worldsight
    if (lean or viewport) and model != "ar":
        parser.error("WorldSight options require an autoregressive checkpoint")
    prompt_file = Path(args.prompt)
    prompt = prompt_file.read_text() if prompt_file.is_file() else args.prompt

    render = args.render
    if render is None:
        render = args.output / "render.mp4"
        _render(args.points, args.path, render, model)
    request_file = args.output / "request.jsonl"
    request = build_request(render, args.images, prompt, model, name=f"seed{args.seed}", seed=args.seed)
    write_request(request, request_file)
    metadata_path = (args.output / request["name"] / "viewport.json").resolve()
    if not viewport and metadata_path.exists():
        parser.error("output contains viewport metadata; use a separate directory for full panoramas")
    flags = {
        "SURROUND_LEAN_PREPARATION": str(int(lean)),
        "SURROUND_WIDTH_ONLY": str(int(viewport)),
        "SURROUND_PROFILE": str(int(args.profile)),
        "SURROUND_VIEWPORT_METADATA": str(metadata_path) if viewport else "",
    }
    t = time.perf_counter()
    with patch.dict(os.environ, flags):
        cli.run(
            [
                "-i", str(request_file),
                "-o", str(args.output),
                "--checkpoint-path", str(args.checkpoint),
                "--config-file", str(config_file),
                *_ENGINE_FLAGS,
            ]
        )
    if args.profile:
        print("SURROUND_PERF " + json.dumps({
            "stage": "invocation", "ms": 1000 * (time.perf_counter() - t),
            "lean": lean, "width_only": viewport,
        }), flush=True)
    if viewport:
        if not metadata_path.is_file():
            raise RuntimeError("WorldSight did not write viewport metadata")
        print(f"wrote {metadata_path}")
    print(f"wrote {args.output / request['name'] / 'vision.mp4'}")


if __name__ == "__main__":
    main()
