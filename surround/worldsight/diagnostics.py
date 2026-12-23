"""Locate the first shape-dependent difference without comparing invalid halos."""
from contextlib import contextmanager
import hashlib

import torch


def shrink(rect, size, k=1):
    a,b,c,d = rect
    h,w = size
    return (a+k if a else a, b-k if b<h else b,
            c+k if c else c, d-k if d<w else d)


def double(rect):
    return tuple(2*x for x in rect)


def contains(outer, inner):
    a,b,c,d = outer
    e,f,g,h = inner
    return a<=e<f<=b and c<=g<h<=d


def specs(decoder, crops, size):
    """Leaf hooks on valid regions of the original-sized feature coordinates.
    The ROI origin remains fixed inside each group until its output crop.
    """
    valid = crops[0]
    yield "middle", decoder.middle[-1], valid, (0,0)
    for i, group in enumerate(decoder.upsamples):
        origin = (crops[i][0], crops[i][2])
        valid = crops[i]
        prefix = f"up{i}"
        if group.avg_shortcut is not None:
            yield prefix+".shortcut", group.avg_shortcut, double(valid), tuple(2*x for x in origin)
        for j, block in enumerate(group.upsamples[:3]):
            p = prefix+f".res{j}"
            yield p+".shortcut", block.shortcut, valid, origin
            for k, layer in enumerate(block.residual):
                if type(layer).__name__ == "CausalConv3d":
                    assert layer._padding[:4] == (1,1,1,1)
                    valid = shrink(valid,size)
                yield p+f".{k}.{type(layer).__name__}", layer, valid, origin
            yield p, block, valid, origin
        if i<3:
            resample = group.upsamples[-1]
            if hasattr(resample,"time_conv"):
                yield prefix+".time_conv", resample.time_conv, valid, origin
            origin = tuple(2*x for x in origin)
            size = tuple(2*x for x in size)
            valid = double(valid)
            yield prefix+".nearest", resample.resample[0], valid, origin
            valid = shrink(valid,size)
            yield prefix+".spatial_conv", resample.resample[1], valid, origin
            yield prefix+".resample", resample, valid, origin
        if not contains(valid,crops[i+1]):
            raise RuntimeError(f"Invalid halo at {prefix}: {valid} vs {crops[i+1]}")
        yield prefix, group, crops[i+1], origin
    valid = crops[-1]
    origin = (valid[0],valid[2])
    for j, layer in enumerate(decoder.head):
        if type(layer).__name__ == "CausalConv3d":
            valid = shrink(valid,size)
        yield f"head{j}.{type(layer).__name__}", layer, valid, origin


def trace(decoder, crops, size, run, roi):
    """Hash exact tensor bytes, comparing only pixels independent of crop edges.
    Run on a short prefix so the diagnostic avoids retaining many feature maps.
    """
    results = []
    counts = {}
    handles = []
    def hook_for(name, rect, origin):
        def hook(module, args, out):
            oy,ox = origin if roi else (0,0)
            a,b,c,d = rect
            a,b,c,d = a-oy,b-oy,c-ox,d-ox
            if not (0<=a<b<=out.shape[-2] and 0<=c<d<=out.shape[-1]):
                raise RuntimeError(f"invalid trace region {name} {(a,b,c,d)} {out.shape}")
            z = out[...,a:b,c:d].detach().contiguous().cpu()
            raw = z.view(torch.uint8).numpy()
            digest = hashlib.sha256(raw).hexdigest()
            idx = counts.get(name,0)
            counts[name] = idx+1
            results.append((name,idx,tuple(z.shape),digest))
        return hook
    for name, module, rect, origin in specs(decoder,crops,size):
        handles.append(module.register_forward_hook(hook_for(name,rect,origin)))
    try:
        out = run()
    finally:
        for handle in handles:
            handle.remove()
    return out, results


@contextmanager
def full_precision_decoder(vae):
    """Use exactly the loaded BF16 weights converted to FP32, no TF32."""
    core = vae.model
    dtype = next(core.decoder.parameters()).dtype
    conv_dtype = next(core.conv2.parameters()).dtype
    tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        core.decoder.float()
        core.conv2.float()
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        with torch.autocast("cuda",enabled=False):
            yield lambda z: core.decode(z.float(),tuple(s.float() for s in vae.scale),True)
    finally:
        core.decoder.to(dtype)
        core.conv2.to(conv_dtype)
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        core.clear_decoder_cache()


@contextmanager
def capture_first_conv(decoder):
    target = decoder.upsamples[0].upsamples[0].residual[2]
    captured = {}
    def hook(module, args, output):
        if not captured:
            captured["x"] = args[0].detach().clone(memory_format=torch.preserve_format)
            captured["y"] = output.detach().clone(memory_format=torch.preserve_format)
            captured["stride"] = tuple(args[0].stride())
    handle = target.register_forward_hook(hook)
    try:
        yield captured
    finally:
        handle.remove()


def containing_extent(lo,hi,size,extent,alignment=8):
    """Centered containing interval, aligned if possible without losing support."""
    extent = min(size,max(hi-lo,extent))
    lower = max(0,hi-extent)
    upper = min(lo,size-extent)
    center = (lo+hi-extent)//2
    start = min(upper,max(lower,(center//alignment)*alignment))
    return start,start+extent


@torch.no_grad()
def screen_first_conv(decoder, captured, crop, report):
    """Screen on captured identical BF16 inputs against untouched full output.
    These tests are not an end-to-end exactness or speed claim.
    """
    target = decoder.upsamples[0].upsamples[0].residual[2]
    x,y = captured["x"],captured["y"]
    h,w = x.shape[-2:]
    a,b,c,d = crop
    v = shrink(crop,(h,w))
    y0,y1,x0,x1 = v
    ref = y[...,y0:y1,x0:x1]
    report(stage="conv_screen_start", input_shape=list(x.shape),
           input_stride=captured["stride"], dtype=str(x.dtype),
           cudnn_benchmark=torch.backends.cudnn.benchmark,
           cudnn_deterministic=torch.backends.cudnn.deterministic)
    regions = [crop]
    for hh,ww in [(b-a,64),(h,64),(h,80),(h,96),(h,112),(h,128),
                  (b-a,w),(h,w),(b-a,80),(b-a,96)]:
        yy=containing_extent(a,b,h,hh)
        xx=containing_extent(c,d,w,ww)
        regions.append((*yy,*xx))
    regions=list(dict.fromkeys(regions))
    flags=(torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark)
    results=[]
    try:
        for policy in ("default","deterministic"):
            if policy=="deterministic":
                torch.backends.cudnn.deterministic=True
                torch.backends.cudnn.benchmark=False
            for rect in regions:
                aa,bb,cc,dd=rect
                for layout in ("contiguous","channels_last_3d"):
                    z=x[...,aa:bb,cc:dd].contiguous(memory_format=(
                        torch.contiguous_format if layout=="contiguous" else torch.channels_last_3d))
                    out=target(z,None)[...,y0-aa:y1-aa,x0-cc:x1-cc]
                    mismatch=torch.count_nonzero(out!=ref).item()
                    err=(out.float()-ref.float()).abs().max().item()
                    row=dict(policy=policy,layout=layout,rect=rect,
                             area_fraction=(bb-aa)*(dd-cc)/(h*w),
                             mismatches=mismatch,max_abs=err)
                    results.append(row)
    finally:
        torch.backends.cudnn.deterministic,torch.backends.cudnn.benchmark=flags
    exact=sorted((r for r in results if r["mismatches"]==0),key=lambda r:r["area_fraction"])
    best=sorted(results,key=lambda r:(r["mismatches"],r["area_fraction"]))
    report(stage="conv_screen",compared_values=ref.numel(),variants=len(results),
           exact_variants=exact,best_variants=best[:8],
           tight_crop_variants=[r for r in results if r["rect"]==crop])


@torch.no_grad()
def profile_conv_kernels(decoder,captured,crop,report):
    """Identify CUDA kernels selected by full and cropped first convolutions."""
    from collections import Counter
    from torch.profiler import profile, ProfilerActivity
    target=decoder.upsamples[0].upsamples[0].residual[2]
    x=captured["x"]
    a,b,c,d=crop
    policies={"full":x,"roi":x[...,a:b,c:d].contiguous()}
    for name,z in policies.items():
        warm=target(z,None)
        del warm
        torch.cuda.synchronize()
        try:
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as p:
                out=target(z,None)
                torch.cuda.synchronize()
            kernels=Counter(event.name for event in p.events()
                            if str(event.device_type).upper().endswith("CUDA"))
            report(stage="kernel_profile",variant=name,input_shape=list(z.shape),
                   kernels=dict(kernels))
            del out
        except Exception as exc:
            # CUPTI may be restricted on the cluster; retain the actual
            # end-to-end correctness and timing experiment in that case.
            report(stage="kernel_profile_unavailable",variant=name,error=str(exc))
