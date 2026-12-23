"""Measure the real checkpoint's decoder and compare a fixed viewport."""
from contextlib import contextmanager
import json
import statistics
import time

import torch

from .geometry import plan


def report(**fields):
    print("WORLDSIGHT " + json.dumps(fields), flush=True)


@contextmanager
def stage(name, enabled):
    if not enabled:
        yield
        return
    torch.cuda.synchronize()
    t = time.perf_counter()
    yield
    torch.cuda.synchronize()
    report(stage=name, ms=1000 * (time.perf_counter() - t))


def timed(fn):
    torch.cuda.synchronize()
    initial = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, 1000 * (time.perf_counter() - t), (
        torch.cuda.max_memory_allocated() - initial
    ) / 2**20


@torch.no_grad()
def probe(model, latent, full_decode):
    from surround.point_cloud_conditioning.erp_circular_vae import wrapped_latent_columns

    tok = model.tokenizer_vision_gen
    decoder = tok.model.model.decoder
    if tok._keep_decoder_cache:
        raise RuntimeError("WorldSight probe requires a fresh decoder cache")
    if tok.spatial_compression_factor != 16 or len(decoder.upsamples) != 4:
        raise RuntimeError("Unexpected decoder architecture")
    for i, group in enumerate(decoder.upsamples):
        layers = list(group.upsamples)
        if len(layers) != (4 if i < 3 else 3) or any(
            type(x).__name__ != "ResidualBlock" for x in layers[:3]
        ) or (i < 3 and getattr(layers[-1], "mode", "") not in ("upsample2d", "upsample3d")):
            raise RuntimeError("Unexpected decoder tail")
    h, w = latent.shape[-2:]
    pad = wrapped_latent_columns(w) if model._circular_erp else 0
    bounds, crop = plan(h, w, pad)
    y0, y1, x0, x1 = bounds
    a, b, c, d = crop
    report(latent_shape=list(latent.shape), circular_pad=pad, viewport=bounds,
           post_middle_crop=crop, tail_area_fraction=(b-a)*(d-c)/(h*(w+2*pad)))

    # Profile the original decode with CUDA events at module boundaries.
    pairs, pending, handles = [], {}, []
    modules = [("conv1", decoder.conv1)]
    modules += [(f"middle{i}", layer) for i, layer in enumerate(decoder.middle)]
    modules += [(f"up{i}", layer) for i, layer in enumerate(decoder.upsamples)]
    modules += [(f"head{i}", layer) for i, layer in enumerate(decoder.head)]
    def before(name):
        def hook(module, args):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            pending[name] = event
        return hook
    def after(name):
        def hook(module, args, out):
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            pairs.append((name, pending.pop(name), event))
        return hook
    for name, module in modules:
        handles.extend([module.register_forward_pre_hook(before(name)),
                        module.register_forward_hook(after(name))])
    try:
        full, first_ms, first_peak = timed(full_decode)
    finally:
        for handle in handles:
            handle.remove()
    totals = {}
    for name, begin, end in pairs:
        totals[name] = totals.get(name, 0) + begin.elapsed_time(end)
    report(stage="first_full_decode", ms=first_ms, incremental_peak_mib=first_peak,
           decoder_module_gpu_ms=totals)
    ref = full[..., y0:y1, x0-16*pad:x1-16*pad].float().cpu()

    # Crop only after full global attention and the entire middle. For all
    # temporal chunks, the tail uses the same spatial crop and fresh cache.
    def roi():
        def crop_hook(module, args, out):
            return out[..., a:b, c:d].contiguous()
        handle = decoder.middle[-1].register_forward_hook(crop_hook)
        try:
            wrapped = torch.cat((latent[..., -pad:], latent, latent[..., :pad]), -1) if pad else latent
            out = tok.decode(wrapped)
        finally:
            handle.remove()
        return out[..., y0-16*a:y1-16*a, x0-16*c:x1-16*c]

    # Warm up both variants, then alternate. The reference full video stays
    # resident in both cases; extra allocated peak is measured per call.
    warm = roi()
    if warm.shape != ref.shape:
        raise RuntimeError(f"ROI shape {warm.shape} != reference {ref.shape}")
    diff = warm.float().cpu() - ref
    report(stage="correctness", shape=list(ref.shape),
           mae=diff.abs().mean().item(), max_abs=diff.abs().max().item(),
           rmse=diff.square().mean().sqrt().item(),
           exact_fraction=(diff == 0).float().mean().item())
    del warm, diff, ref
    measurements = {"full": [], "roi": []}
    for i in range(2):
        order = [("full", full_decode), ("roi", roi)]
        if i % 2:
            order.reverse()
        for name, fn in order:
            out, ms, peak = timed(fn)
            del out
            measurements[name].append((ms, peak))
            report(stage=name, repeat=i, ms=ms, incremental_peak_mib=peak)
    fm = statistics.median(x[0] for x in measurements["full"])
    rm = statistics.median(x[0] for x in measurements["roi"])
    report(stage="summary", full_ms=fm, roi_ms=rm, decoder_speedup=fm/rm,
           full_peak_mib=max(x[1] for x in measurements["full"]),
           roi_peak_mib=max(x[1] for x in measurements["roi"]))
    return full
