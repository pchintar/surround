"""Run a two-branch, three-continuation WorldMerge pilot with stock SURROUND."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from .merge import merge
from .reconstruct import load_views, frames_at


def make_paths(path, output, offset=.25):
    """Demo has 81 poses. Fork over poses 0..24, then continue over 24..48."""
    data=json.loads(path.read_text())
    base=np.asarray(data["camera_to_world"],float)
    if len(base)<49: raise ValueError("pilot requires a path of at least 49 frames")
    # Normalize rounded rotations from path JSON to proper rotations.
    u,_,vh=np.linalg.svd(base[:,:3,:3])
    base[:,:3,:3]=u@vh
    a=base[:25].copy()
    b=a.copy()
    b[:,:3,3]+=offset*np.sin(np.linspace(0,np.pi,25))[:,None]*a[:,:3,0]
    b[[0,-1]]=a[[0,-1]]
    for name,poses in (("a",a),("b",b),("query",base[24:49])):
        (output/f"{name}.json").write_text(json.dumps({"fps":data["fps"],"camera_to_world":poses.tolist()}))


def run_step(module,args,expected,resume):
    if resume and all(p.is_file() for p in expected):
        print("Reusing",expected,flush=True)
        return
    cmd=[sys.executable,"-m",module,*map(str,args)]
    print("+", " ".join(cmd),flush=True)
    subprocess.run(cmd,check=True)
    if not all(p.is_file() for p in expected): raise RuntimeError(f"missing outputs: {expected}")


def psnr(a,b):
    if a.shape!=b.shape: raise ValueError("frame shape mismatch")
    y=(np.arange(a.shape[0])+.5)/a.shape[0]
    weights=np.sin(np.pi*y)
    mse=np.average(np.mean((a.astype(float)-b.astype(float))**2,axis=(1,2)),weights=weights)
    return float(10*np.log10(255**2/max(mse,1e-12)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",type=Path,default=Path("demo/nyc_living"))
    p.add_argument("--checkpoint",type=Path,default=Path("checkpoints/surround-ar-960"))
    p.add_argument("--output",type=Path,default=Path("outputs/worldmerge"))
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--offset",type=float,default=.25)
    p.add_argument("--reconstruction-frames",type=int,default=3)
    p.add_argument("--face-size",type=int,default=392)
    p.add_argument("--stride",type=int,default=3)
    p.add_argument("--voxel",type=float,default=.025)
    p.add_argument("--map-model",default="facebook/map-anything")
    p.add_argument("--resume",action="store_true",help="reuse outputs; requires identical settings")
    p.add_argument("--merge-only",action="store_true",help="CPU merge of already reconstructed branches")
    p.add_argument("--branches-only",action="store_true",help="stop after both branches and fusion; use --resume to continue")
    a=p.parse_args()
    root=a.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    scene=a.scene.resolve()
    anchor=root/"anchor"; ac=anchor/"cloud.npz"
    config={"scene":str(scene),"checkpoint":str(a.checkpoint.resolve()),"seed":a.seed,"offset":a.offset,
            "reconstruction_frames":a.reconstruction_frames,"face_size":a.face_size,"stride":a.stride,"voxel":a.voxel,"map_model":a.map_model}
    manifest=root/"settings.json"
    if not a.merge_only:
        if manifest.exists() and json.loads(manifest.read_text())!=config:
            raise ValueError("settings differ from existing experiment; choose a new --output")
        manifest.write_text(json.dumps(config,indent=2))
        make_paths(scene/"path.json",root,a.offset)
    def gen(name,cloud,path):
        folder=root/name
        dest=folder/f"seed{a.seed}"/"vision.mp4"
        run_step("surround.generate",["--images",scene/"images","--points",cloud,"--path",path,"--prompt",scene/"prompt.txt",
                                      "--checkpoint",a.checkpoint,"--output",folder,"--seed",a.seed],[dest],a.resume)
        return dest
    if not a.merge_only:
        run_step("surround.worldmerge.reconstruct",["--images",scene/"images","--output",anchor,"--model",a.map_model],
                 [ac,anchor/"views.npz"],a.resume)
        for branch in ("a","b"):
            video=gen(branch,ac,root/f"{branch}.json")
            out=root/f"recon_{branch}"
            run_step("surround.worldmerge.reconstruct",["--video",video,"--path",root/f"{branch}.json",
                        "--output",out,"--model",a.map_model,"--frames",a.reconstruction_frames,"--face-size",a.face_size],
                     [out/"views.npz",out/"pose_report.json"],a.resume)
    with np.load(ac,allow_pickle=False) as cloud:
        ap,ar=cloud["points"],cloud["colors"]
    merged,naive,stats=merge(ap,ar,load_views(anchor/"views.npz"),load_views(root/"recon_a/views.npz"),
                            load_views(root/"recon_b/views.npz"),stride=a.stride,voxel=a.voxel)
    for name,cloud in (("merged",merged),("naive",naive)):
        np.savez_compressed(root/f"{name}.npz",**cloud)
        assert np.array_equal(cloud["points"][:len(ap)],ap) and np.array_equal(cloud["colors"][:len(ar)],ar)
        stats[f"{name}_points"]=len(cloud["points"])
        stats[f"{name}_source_counts"]={str(i):int((cloud["source"]==i).sum()) for i in (0,1,2)}
    (root/"merge_report.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2),flush=True)
    if a.merge_only: return
    branch_frames=[frames_at(root/b/f"seed{a.seed}/vision.mp4",{24},25)[24] for b in ("a","b")]
    report={"branch_endpoint_psnr_db":psnr(*branch_frames),"note":"Shared-commanded-pose appearance agreement; not ground truth."}
    (root/"comparison.json").write_text(json.dumps(report,indent=2))
    if a.branches_only: return
    for name,cloud in (("anchor_only",ac),("naive",root/"naive.npz"),("merged",root/"merged.npz")):
        video=gen(f"query_{name}",cloud,root/"query.json")
        frame=frames_at(video,{0},25)[0]
        report[name]={"start_psnr_to_a_db":psnr(frame,branch_frames[0]),"start_psnr_to_b_db":psnr(frame,branch_frames[1])}
    (root/"comparison.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()
