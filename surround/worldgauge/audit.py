"""Exact quarter-yaw conditioning, paired inference, and error prediction audit."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.stats import rankdata, spearmanr
from .noise import ENV, yaw_shift


def frames(path):
    import av
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            yield f.to_ndarray(format="rgb24")


def rotate_render(source, target):
    """Lossless quarter-turn of the already decoded camera condition, no EGL."""
    target.parent.mkdir(parents=True, exist_ok=True)
    import av
    with av.open(str(source)) as container:
        stream=container.streams.video[0]
        w,h=stream.width,stream.height
        fps=stream.average_rate
        if fps is None: raise ValueError("missing render fps")
        shift=yaw_shift(w,1)
        cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24",
             "-video_size",f"{w}x{h}","-framerate",str(fps),"-i","-",
             "-an","-c:v","ffv1","-pix_fmt","bgr0",str(target)]
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
            for f in container.decode(video=0):
                rgb=f.to_ndarray(format="rgb24")
                proc.stdin.write(np.roll(rgb,shift,axis=1).tobytes())
            proc.stdin.close()
            if proc.wait(): raise RuntimeError("lossless rotation encoding failed")
    # Verify decoded RGB is exactly a yaw permutation, including the wrap seam.
    from itertools import zip_longest
    count=0
    for a,b in zip_longest(frames(source),frames(target)):
        if a is None or b is None or not np.array_equal(np.roll(a,yaw_shift(a.shape[1],1),axis=1),b):
            raise RuntimeError("render yaw rotation failed exact decoded-RGB equality")
        count+=1
    if count==0: raise ValueError("empty source")
    print(f"Verified {count} exact decoded-RGB render rotations",flush=True)


def angular_weights(h,w):
    return np.broadcast_to(np.sin(np.pi*(np.arange(h)+.5)/h)[:,None],(h,w))


def disagreement(a,b):
    return np.abs(a.astype(np.float32)-b.astype(np.float32)).mean(axis=-1)


def psnr(a,b):
    err=((a.astype(np.float32)-b.astype(np.float32))**2).mean(-1)
    mse=np.average(err,weights=angular_weights(*err.shape))
    return float(10*np.log10(255**2/max(mse,1e-12)))


def project_reference(erp,k,h,w):
    """Map ERP to the reference camera (same center and local orientation)."""
    yy,xx=np.indices((h,w))
    ray=np.stack((xx,yy,np.ones_like(xx)),-1)@np.linalg.inv(k).T
    yaw=np.arctan2(ray[...,0],ray[...,2])
    pitch=np.arctan2(-ray[...,1],np.hypot(ray[...,0],ray[...,2]))
    eh,ew=erp.shape[:2]
    x=(yaw/(2*np.pi)+.5)*ew-.5
    y=np.clip((.5-pitch/np.pi)*eh-.5,0,eh-1)
    x0,y0=np.floor(x).astype(int),np.floor(y).astype(int)
    a,b=(x-x0)[...,None],(y-y0)[...,None]
    x1,y1=(x0+1)%ew,np.minimum(y0+1,eh-1)
    x0%=ew
    return ((1-b)*((1-a)*erp[y0,x0]+a*erp[y0,x1])+b*((1-a)*erp[y1,x0]+a*erp[y1,x1])).astype(np.float32)


def patches(mask,size=16):
    h,w=mask.shape
    h,w=h//size*size,w//size*size
    return mask[:h,:w].reshape(h//size,size,w//size,size).mean((1,3)).reshape(-1)


def prediction_scores(score,error):
    if len(error)<4: raise ValueError("too few patches")
    bad=error>=np.quantile(error,.75)
    n1,n0=bad.sum(),(~bad).sum()
    auc=(rankdata(score)[bad].sum()-n1*(n1+1)/2)/(n1*n0) if n1*n0 else float("nan")
    order=np.argsort(score,kind="stable")
    corr=spearmanr(score,error).statistic if np.ptp(score)>0 and np.ptp(error)>0 else float("nan")
    risks={}
    # Fraction of patches retained after rejecting the most uncertain ones.
    for fraction in (.25,.5,.75,1.):
        keep=max(1,int(len(error)*fraction))
        risks[str(fraction)]=float(error[order[:keep]].mean())
    return {"spearman":float(corr) if np.isfinite(corr) else None,
            "auroc_top_quartile_error":float(auc) if np.isfinite(auc) else None,
            "retained_patch_mae":risks}


def compare(base,yaw,seed,output,reference=None,render=None):
    from itertools import zip_longest
    per=[]
    last=None
    for i,(a,b,c) in enumerate(zip_longest(frames(base),frames(yaw),frames(seed))):
        if any(x is None for x in (a,b,c)) or a.shape!=b.shape or a.shape!=c.shape:
            raise ValueError("video lengths or shapes differ")
        b=np.roll(b,-yaw_shift(b.shape[1],1),axis=1)
        g,s=disagreement(a,b),disagreement(a,c)
        weight=angular_weights(*g.shape)
        per.append({"frame":i,"yaw_psnr_db":psnr(a,b),"seed_psnr_db":psnr(a,c),
                    "yaw_mae":float(np.average(g,weights=weight)),
                    "seed_mae":float(np.average(s,weights=weight))})
        last=(a,b,c,g,s)
    if last is None: raise ValueError("empty videos")
    a,b,c,g,s=last
    summary={k:float(np.mean([row[k] for row in per])) for k in per[0] if k!="frame"}
    report={"mean":summary,"frames":per,"note":"Disagreement is not a hallucination certificate."}
    np.savez_compressed(output/"last_maps.npz",yaw_mae=g,seed_mae=s)
    if reference is not None:
        with np.load(reference,allow_pickle=False) as data:
            rgb,k=data["rgb"],data["intrinsics"]
        h,w=rgb.shape[:2]
        x,y,z=[project_reference(t,k,h,w) for t in (a,b,c)]
        err=patches(disagreement(x,rgb))
        scores={"yaw":patches(disagreement(x,y)),"seed":patches(disagreement(x,z))}
        if render is not None:
            raw=None
            for raw in frames(render): pass
            if raw is not None:
                rgb_render=project_reference(raw,k,h,w)
                scores["missing_geometry"]=patches(np.max(rgb_render,axis=-1)<=16)
        report["heldout"]={"patches":len(err),"baseline_mae":float(err.mean()),
                           "predictors":{name:prediction_scores(score,err) for name,score in scores.items()},
                           "note":"Estimated held-out pose/intrinsics; patch errors include residual calibration error."}
    (output/"audit.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!="frames"},indent=2),flush=True)


def run(a):
    root=a.output.resolve(); root.mkdir(parents=True,exist_ok=True)
    render=a.render.resolve(); rotated=root/"yaw_render.mkv"
    rotate_render(render,rotated)
    def gen(name,rd,seed,quarters):
        out=root/name
        cmd=[sys.executable,"-m","surround.generate","--images",str(a.images.resolve()),
             "--render",str(rd),"--prompt",str(a.prompt.resolve()),"--checkpoint",str(a.checkpoint.resolve()),
             "--output",str(out),"--seed",str(seed)]
        env=dict(os.environ); env[ENV]=str(quarters)
        print("+"," ".join(cmd),f"({ENV}={quarters})",flush=True)
        subprocess.run(cmd,env=env,check=True)
        return out/f"seed{seed}"/"vision.mp4"
    base=a.existing_baseline.resolve() if a.existing_baseline else gen("original",render,a.seed,0)
    yaw=gen("yaw",rotated,a.seed,1)
    seed=gen("different_seed",render,a.seed+1,0)
    compare(base,yaw,seed,root,a.reference,render)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--render",type=Path,required=True)
    p.add_argument("--images",type=Path,required=True)
    p.add_argument("--prompt",type=Path,default=Path("demo/nyc_living/prompt.txt"))
    p.add_argument("--checkpoint",type=Path,default=Path("checkpoints/surround-ar-960"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,default=1)
    p.add_argument("--existing-baseline",type=Path,help="Must match original render, inputs, checkpoint, seed and GPU")
    p.add_argument("--reference",type=Path,help="Optional real held-out RGB/intrinsics NPZ for final frame")
    a=p.parse_args()
    from surround.inference.checkpoint_contract import is_autoregressive_point_cloud_checkpoint
    if not is_autoregressive_point_cloud_checkpoint(a.checkpoint/"config.json"):
        p.error("WorldGauge noise coupling supports SURROUND AR only")
    run(a)

if __name__=="__main__":
    main()
