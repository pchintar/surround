"""Reproducible paired inference benchmark using original Replica textured scenes.

Not the unpublished SURROUND test split. Render in Habitat-Sim 0.2.2;
align in the SURROUND environment after reconstructing only the four inputs.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def camera(p, yaw):
    m = np.eye(4)
    m[:3, :3] = rotation(yaw) @ np.diag([1, -1, -1])
    m[:3, 3] = np.asarray(p) + [0, 1.5, 0]
    return m


def render(a):
    import habitat_sim as hs
    from habitat_sim.utils.common import quat_from_angle_axis
    from PIL import Image
    scene = a.dataset / a.scene
    a.output.mkdir(parents=True, exist_ok=True)
    images = a.output / "images"
    images.mkdir(exist_ok=True)
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(scene / "mesh.ply")
    cfg.gpu_device_id = 0
    rgb = hs.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = hs.SensorType.COLOR
    rgb.resolution = [640, 640]
    rgb.hfov = 90
    rgb.position = [0, 1.5, 0]
    agent = hs.agent.AgentConfiguration()
    agent.sensor_specifications = [rgb]
    sim = hs.Simulator(hs.Configuration(cfg, [agent]))
    try:
        pf = sim.pathfinder
        pf.load_nav_mesh(str(scene / "habitat/mesh_semantic.navmesh"))
        if not pf.is_loaded:
            raise RuntimeError("Replica navigation mesh did not load")
        sim.seed(a.seed)
        pair = None
        for _ in range(2000):
            p = np.asarray(pf.get_random_navigable_point(), dtype=float)
            q = np.asarray(pf.get_random_navigable_point(), dtype=float)
            d = np.linalg.norm((q-p)[[0, 2]])
            if not (1.0 <= d <= 2.5 and abs(q[1]-p[1]) < 0.05):
                continue
            if all(pf.is_navigable((1-u)*p+u*q, 0.08) for u in np.linspace(0, 1, 41)):
                pair = (p, q)
                break
        if pair is None:
            raise RuntimeError("No straight navigable path found; try another seed")
        p, q = pair
        direction = q-p
        heading = np.arctan2(-direction[0], -direction[2])
        offset = np.deg2rad(25)
        views = [(p, heading-offset), (p, heading+offset),
                 (q, heading-offset), (q, heading+offset)]
        for i, (pos, yaw) in enumerate(views):
            state = hs.AgentState()
            state.position = pos
            state.rotation = quat_from_angle_axis(yaw, np.array([0., 1., 0.]))
            sim.get_agent(0).set_state(state)
            frame = sim.get_sensor_observations()["rgb"][:, :, :3]
            if frame.std() < 5:
                raise RuntimeError("Low-variance input; inspect camera placement")
            Image.fromarray(frame).save(images / ("view_%d.png" % i))
        target = [camera((1-u)*p+u*q, heading+offset*(2*u-1))
                  for u in np.linspace(0, 1, 81)]
        info = {"scene": a.scene, "seed": a.seed, "fps": 15,
                "input_names": ["view_%d.png" % i for i in range(4)],
                "input_camera_to_world": [camera(pos, yaw).tolist() for pos, yaw in views],
                "camera_to_world": [m.tolist() for m in target],
                "note": "Reconstructed Replica protocol: 4 inputs, 81 frames; not paper's exact paths."}
        (a.output / "ground_truth_poses.json").write_text(json.dumps(info, indent=2))
        kind = "office" if "office" in a.scene else "indoor room"
        (a.output / "prompt.txt").write_text("A realistic %s with a moving camera." % kind)
        print("Prepared", a.scene, "seed", a.seed, "4 images, 81 poses, path metres", float(np.linalg.norm(q-p)))
    finally:
        sim.close()


def align_poses(reference, estimated, path):
    # Use camera rotations to constrain the Sim(3) rotation even though two
    # views share each endpoint; center-only alignment would be degenerate.
    cross = sum(e[:3, :3] @ r[:3, :3].T for r, e in zip(reference, estimated))
    u, _, vt = np.linalg.svd(cross)
    correction = np.diag([1., 1., np.linalg.det(u @ vt)])
    rot = u @ correction @ vt
    x = reference[:, :3, 3] @ rot.T
    y = estimated[:, :3, 3]
    xc, yc = x-x.mean(0), y-y.mean(0)
    denom = np.sum(xc*xc)
    if denom < 1e-9:
        raise ValueError("Degenerate reference camera centers")
    scale = np.sum(xc*yc) / denom
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid alignment scale")
    trans = y.mean(0) - scale*x.mean(0)
    out = path.copy()
    out[:, :3, :3] = rot @ path[:, :3, :3]
    out[:, :3, 3] = scale*(path[:, :3, 3] @ rot.T)+trans
    error = np.linalg.norm(scale*x+trans-y, axis=1)
    relative = np.transpose(estimated[:, :3, :3], (0, 2, 1)) @ (rot @ reference[:, :3, :3])
    angles = np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2)-1)/2, -1, 1)))
    return out, {"scale": float(scale), "max_center_error_m": float(error.max()),
                 "max_rotation_error_deg": float(angles.max())}


def align(a):
    info = json.loads((a.output / "ground_truth_poses.json").read_text())
    with np.load(a.output / "cloud.npz", allow_pickle=False) as cloud:
        names = list(cloud["images"])
        estimated = np.asarray(cloud["camera_to_world"], dtype=float)
    if names != info["input_names"]:
        raise ValueError("Reconstruction input ordering mismatch")
    ref = np.asarray(info["input_camera_to_world"], dtype=float)
    path = np.asarray(info["camera_to_world"], dtype=float)
    result, stats = align_poses(ref, estimated, path)
    (a.output / "path.json").write_text(json.dumps({"fps": info["fps"], "camera_to_world": result.tolist()}))
    (a.output / "alignment.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("render")
    r.add_argument("--dataset", type=Path, required=True)
    r.add_argument("--scene", required=True)
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--output", type=Path, required=True)
    al = sub.add_parser("align")
    al.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    (render if a.stage == "render" else align)(a)


if __name__ == "__main__":
    main()
