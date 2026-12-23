"""MapAnything adapter. Imported only in GPU reconstruction stages."""
import argparse
import json
from pathlib import Path
import numpy as np
from .geometry import FACES, face_rotation, perspective, face_pose
from .merge import View


def array(x):
    return x.detach().float().cpu().numpy()


def frames_at(video, indices, expected):
    import av
    with av.open(str(video)) as container:
        frames = {i: f.to_ndarray(format="rgb24") for i,f in enumerate(container.decode(video=0)) if i in indices}
    # Check actual length independently so a shifted/missing trajectory is not silently used.
    with av.open(str(video)) as container:
        count = sum(1 for _ in container.decode(video=0))
    if count != expected or set(frames) != set(indices):
        raise ValueError(f"{video}: expected {expected} frames, found {count}")
    return frames


def save_views(path, views):
    data = {"count": np.array(len(views))}
    for i,v in enumerate(views):
        for key in ("depth","rgb","k","pose","frame"):
            data[f"{key}_{i}"] = np.asarray(getattr(v,key))
    np.savez_compressed(path,**data)


def load_views(path):
    with np.load(path,allow_pickle=False) as data:
        return [View(data[f"depth_{i}"],data[f"rgb_{i}"],data[f"k_{i}"],data[f"pose_{i}"],int(data[f"frame_{i}"])) for i in range(int(data["count"]))]


def infer(model,views):
    return model.infer(views,memory_efficient_inference=True,minibatch_size=1,
                       use_amp=True,amp_dtype="bf16",apply_mask=True,mask_edges=True)


def prediction_view(pred, k, pose, frame):
    depth = array(pred["depth_z"])[0,...,0]
    mask = array(pred["mask"])[0,...,0].astype(bool)
    depth = np.where(mask & np.isfinite(depth) & (depth>0),depth,np.nan)
    rgb = np.clip(np.rint(array(pred["img_no_norm"])[0]*255),0,255).astype(np.uint8)
    return View(depth,rgb,k,pose,frame)


def anchor_reconstruction(model, images, out):
    from mapanything.utils.image import load_images
    paths = sorted(p for p in images.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".webp"})
    if not paths: raise ValueError("no anchor images")
    preds = infer(model,load_images([str(p) for p in paths]))
    cams = np.stack([array(p["camera_poses"])[0] for p in preds]).astype(np.float64)
    first = np.linalg.inv(cams[0])
    poses = first @ cams
    pts,cols,views = [],[],[]
    for i,p in enumerate(preds):
        k = array(p["intrinsics"])[0]
        v = prediction_view(p,k,poses[i],i)
        views.append(v)
        xyz = array(p["pts3d"])[0]
        mask = array(p["mask"])[0,...,0].astype(bool) & np.isfinite(xyz).all(-1)
        pts.append((xyz[mask]@first[:3,:3].T+first[:3,3]).astype(np.float32))
        cols.append(v.rgb[mask])
    np.savez_compressed(out/"cloud.npz",points=np.concatenate(pts),colors=np.concatenate(cols),
                        camera_to_world=poses.astype(np.float32),intrinsics=np.stack([v.k for v in views]),
                        images=np.array([p.name for p in paths]))
    save_views(out/"views.npz",views)


def branch_reconstruction(model, video, path, out, nframes, face_size):
    import torch
    from mapanything.utils.image import preprocess_inputs
    poses = np.asarray(json.loads(path.read_text())["camera_to_world"],dtype=np.float64)
    indices = np.unique(np.rint(np.linspace(0,len(poses)-1,nframes)).astype(int)).tolist()
    if len(indices)<2: raise ValueError("need at least two panorama frames")
    frames = frames_at(video,indices,len(poses))
    raw,known,groups = [],[],[]
    for i in indices:
        for yaw,pitch in FACES:
            r = face_rotation(yaw,pitch)
            rgb,k = perspective(frames[i],r,size=face_size)
            pose = face_pose(poses[i],r).astype(np.float32)
            known.append(pose); groups.append(i)
            raw.append({"img":rgb,"intrinsics":k,"camera_poses":pose,
                        "is_metric_scale":torch.tensor([True])})
    processed = preprocess_inputs(raw,resize_mode="fixed_size",size=(face_size,face_size))
    ks = [array(v["intrinsics"])[0].copy() for v in processed]
    preds = infer(model,processed)
    if len(preds)!=len(known): raise RuntimeError("reconstructor view count mismatch")
    views = [prediction_view(p,k,pose,frame) for p,k,pose,frame in zip(preds,ks,known,groups,strict=True)]
    # Pose conditioning is not a guarantee. Report prediction discrepancy in the shared frame.
    predicted = np.stack([array(p["camera_poses"])[0] for p in preds])
    aligned = known[0] @ np.linalg.inv(predicted[0]) @ predicted
    known = np.stack(known)
    t = np.linalg.norm(aligned[:,:3,3]-known[:,:3,3],axis=1)
    rel = np.swapaxes(known[:,:3,:3],1,2) @ aligned[:,:3,:3]
    angle = np.degrees(np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)/2,-1,1)))
    report = {"frames":indices,"views":len(views),"pose_translation_m_median":float(np.median(t)),
              "pose_translation_m_max":float(t.max()),"pose_rotation_deg_median":float(np.median(angle)),
              "pose_rotation_deg_max":float(angle.max()),
              "note":"Predicted-vs-commanded pose diagnostic, not actual generated-camera ground truth."}
    (out/"pose_report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    save_views(out/"views.npz",views)


def main():
    import torch
    from mapanything.models import MapAnything
    p=argparse.ArgumentParser()
    p.add_argument("--images",type=Path)
    p.add_argument("--video",type=Path)
    p.add_argument("--path",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",default="facebook/map-anything")
    p.add_argument("--frames",type=int,default=3)
    p.add_argument("--face-size",type=int,default=392)
    a=p.parse_args()
    if bool(a.images)==bool(a.video) or (a.video and not a.path): p.error("choose --images or --video with --path")
    if a.face_size<28 or a.face_size%14: p.error("face size must be divisible by 14")
    if not torch.cuda.is_available(): raise RuntimeError("GPU required for MapAnything")
    a.output.mkdir(parents=True,exist_ok=True)
    model=MapAnything.from_pretrained(a.model).to("cuda").eval()
    with torch.inference_mode():
        if a.images: anchor_reconstruction(model,a.images,a.output)
        else: branch_reconstruction(model,a.video,a.path,a.output,a.frames,a.face_size)

if __name__=="__main__":
    main()
