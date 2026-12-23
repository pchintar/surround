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
