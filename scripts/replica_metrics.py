"""Collect per-scene paired performance and RGB fidelity; aggregate completed scenes."""
import argparse
import csv
import json
import math
from pathlib import Path


def profile(path):
    stages = {}
    for line in path.read_text().splitlines():
        if line.startswith("SURROUND_PERF "):
            obj = json.loads(line[len("SURROUND_PERF "):])
            stages[obj["stage"]] = obj
    required = {"prepare", "rollout", "decode", "latent_hash", "invocation"}
    if not required <= stages.keys():
        raise ValueError(f"Incomplete profile: {path}")
    return stages


def compare(full, other, bounds=None):
    import cv2
    import numpy as np
    a, b = cv2.VideoCapture(str(full)), cv2.VideoCapture(str(other))
    if not (a.isOpened() and b.isOpened()):
        raise RuntimeError("Cannot open comparison videos")
    n = exact = frames = 0
    sae = sse = 0.0
    try:
        while True:
            ok1, x = a.read()
            ok2, y = b.read()
            if ok1 != ok2:
                raise RuntimeError("Video frame count mismatch")
            if not ok1:
                break
            if bounds is not None:
                y0, y1, x0, x1 = bounds
                x = x[y0:y1, x0:x1]
            if x.shape != y.shape:
                raise RuntimeError(f"Video shape mismatch: {x.shape} vs {y.shape}")
            d = x.astype(np.float32) - y
            n += d.size
            exact += int(np.count_nonzero(d == 0))
            sae += float(np.abs(d).sum(dtype=np.float64))
            sse += float((d*d).sum(dtype=np.float64))
            frames += 1
    finally:
        a.release()
        b.release()
    if frames != 81:
        raise RuntimeError(f"Expected 81 frames, got {frames}")
    return {"frames": frames, "n": n, "exact": exact, "sae": sae, "sse": sse,
            "agreement_pct": 100*exact/n, "mae": sae/n,
            "psnr_db": 10*math.log10(255**2/max(sse/n, 1e-12))}


def scene(root):
    modes = ("baseline", "preparation", "combined")
    profiles = {m: profile(root / (m+".log")) for m in modes}
    bounds = json.loads((root/"combined/seed1/viewport.json").read_text())["pixel_bounds_y0_y1_x0_x1"]
    result = {"scene": root.name,
              "latent_equal": len({p["latent_hash"]["sha256"] for p in profiles.values()}) == 1}
    for m, p in profiles.items():
        for stage in ("prepare", "rollout", "decode", "invocation"):
            result[m+"."+stage+"_s"] = p[stage]["ms"]/1000
        result[m+".core_s"] = sum(p[s]["ms"] for s in ("prepare","rollout","decode"))/1000
        result[m+".decode_overhead_gib"] = p["decode"]["incremental_peak_mib"]/1024
        result[m+".peak_allocated_gib"] = max(p[s]["peak_mib"] for s in ("prepare","rollout","decode"))/1024
        result[m+".peak_reserved_gib"] = max(p[s]["peak_reserved_mib"] for s in ("prepare","rollout","decode"))/1024
    base = root/"baseline/seed1/vision.mp4"
    for m, crop in (("preparation",None), ("combined",bounds)):
        for k,v in compare(base, root/m/"seed1/vision.mp4",crop).items():
            result[m+"."+k] = v
    result.update(json.loads((root/"alignment.json").read_text()))
    (root/"metrics.json").write_text(json.dumps(result,indent=2))
    print(root.name, "latent exact:", result["latent_equal"],
          "core seconds:", round(result["baseline.core_s"],3), "->", round(result["combined.core_s"],3),
          "PSNR:", round(result["combined.psnr_db"],3))


def aggregate(root, dataset):
    scenes = sorted(p.name for p in dataset.iterdir() if (p/"mesh.ply").is_file())
    rows = [json.loads((root/s/"metrics.json").read_text()) for s in scenes
            if (root/s/"metrics.json").is_file()]
    print(f"Completed {len(rows)}/{len(scenes)} scenes")
    done = {r["scene"] for r in rows}
    print("Missing:", ", ".join(s for s in scenes if s not in done) or "none")
    if not rows:
        return
    with (root/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("Identical latent hashes:", sum(r["latent_equal"] for r in rows), "/", len(rows))
    for metric in ("prepare_s","rollout_s","decode_s","core_s","invocation_s",
                   "decode_overhead_gib","peak_allocated_gib","peak_reserved_gib"):
        b,p,c = (sum(r[m+"."+metric] for r in rows)/len(rows) for m in ("baseline","preparation","combined"))
        print(f"{metric:24s} {b:10.4f} -> {p:10.4f} -> {c:10.4f} | {100*(1-c/b):+.2f}% reduction")
    for mode in ("preparation","combined"):
        n, exact, sae, sse = (sum(r[mode+"."+k] for r in rows) for k in ("n","exact","sae","sse"))
        print(mode, "RGB agreement %:",100*exact/n, "MAE:",sae/n,
              "pooled PSNR:",10*math.log10(255**2/max(sse/n,1e-12)),
              "mean scene PSNR:",sum(r[mode+".psnr_db"] for r in rows)/len(rows))


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="stage",required=True)
    s=sub.add_parser("scene")
    s.add_argument("root",type=Path)
    a=sub.add_parser("aggregate")
    a.add_argument("root",type=Path)
    a.add_argument("dataset",type=Path)
    opts=p.parse_args()
    if opts.stage=="scene":
        scene(opts.root)
    else:
        aggregate(opts.root,opts.dataset)


if __name__=="__main__":
    main()
