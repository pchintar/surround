"""Measure the real checkpoint's decoder and compare a fixed viewport."""
from contextlib import contextmanager
import json
import os
import statistics
import time

import torch

from .geometry import plan, relative_crop, stage_crops, viewport_bounds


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
    rect = os.environ.get("SURROUND_WORLDSIGHT_BOX")
    if rect:
        bounds = viewport_bounds(h, w, pad, tuple(map(int, rect.split(","))))
    crops = stage_crops(h, w, pad, bounds)
    crop = crops[0]
    y0, y1, x0, x1 = bounds
    a, b, c, d = crop
    report(latent_shape=list(latent.shape), circular_pad=pad, viewport=bounds,
           post_middle_crop=crop, tail_area_fraction=(b-a)*(d-c)/(h*(w+2*pad)),
           progressive_crops=crops,
           progressive_boundary_area_fractions=[
               (bb-aa)*(dd-cc)/(h*(w+2*pad)*4**min(i, 3))
               for i, (aa, bb, cc, dd) in enumerate(crops)])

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

    def select(rect):
        aa, bb, cc, dd = rect
        def hook(module, args, out):
            return out[..., aa:bb, cc:dd].contiguous()
        return hook

    def roi(progressive=False, extra_halo=0):
        # Global front and temporal cache semantics are unchanged.
        initial = (max(0, a-extra_halo), min(h, b+extra_halo),
                   max(0, c-extra_halo), min(w+2*pad, d+extra_halo))
        handles = [decoder.middle[-1].register_forward_hook(select(initial))]
        final = (initial[0]*8, initial[1]*8, initial[2]*8, initial[3]*8)
        if progressive:
            for i, group in enumerate(decoder.upsamples):
                rect = relative_crop(crops[i], crops[i+1], 2 if i < 3 else 1)
                handles.append(group.register_forward_hook(select(rect)))
            final = crops[-1]
        try:
            wrapped = torch.cat((latent[..., -pad:], latent, latent[..., :pad]), -1) if pad else latent
            out = tok.decode(wrapped)
        finally:
            for handle in handles:
                handle.remove()
        aa, _, cc, _ = final
        return out[..., y0-2*aa:y1-2*aa, x0-2*cc:x1-2*cc]

    def compare(name, prediction, reference):
        if prediction.shape != reference.shape:
            raise RuntimeError(f"Shape mismatch: {prediction.shape} != {reference.shape}")
        diff = prediction - reference
        absolute = diff.abs()
        # Compare a 32-pixel edge band to the interior; this is a diagnostic,
        # not a proof of the source of any floating-point discrepancies.
        edge = min(32, (min(diff.shape[-2:])-1)//2)
        extra = {}
        if edge > 0:
            inner = absolute[..., edge:-edge, edge:-edge]
            extra = dict(interior_mae=inner.mean().item(),
                         edge_mae=((absolute.sum()-inner.sum())/
                                   (absolute.numel()-inner.numel())).item())
        # Illustrative integer quantization for normalized [-1,1] pixels,
        # not a substitute for checking the actual video encoder.
        q = lambda x: ((x.clamp(-1, 1)+1)*127.5).round()
        report(stage="correctness", variant=name, shape=list(reference.shape),
               mae=absolute.mean().item(), max_abs=absolute.max().item(),
               rmse=diff.square().mean().sqrt().item(),
               exact_fraction=(diff == 0).float().mean().item(),
               uint8_exact_fraction=(q(prediction)==q(reference)).float().mean().item(),
               **extra)

    # Check full-vs-full reproducibility and halo sensitivity, and warm all
    # timed variants. Keep the original full result resident throughout.
    rep = full_decode()
    compare("full_repeat", rep[..., y0:y1, x0-16*pad:x1-16*pad].float().cpu(), ref)
    del rep
    fixed = roi().float().cpu()
    compare("fixed", fixed, ref)
    wider = roi(extra_halo=4).float().cpu()
    compare("wider_halo", wider, ref)
    compare("fixed_vs_wider", fixed, wider)
    del wider
    prog = roi(progressive=True).float().cpu()
    compare("progressive", prog, ref)
    compare("progressive_vs_fixed", prog, fixed)
    del fixed, prog, ref
    variants = {"full": full_decode, "fixed": roi, "progressive": lambda: roi(progressive=True)}
    measurements = {name: [] for name in variants}
    repeats = int(os.environ.get("SURROUND_WORLDSIGHT_REPEATS", "3"))
    if repeats < 1:
        raise ValueError("repeats must be positive")
    for i in range(repeats):
        order = list(variants)
        order = order[i % len(order):] + order[:i % len(order)]
        for name in order:
            out, ms, peak = timed(variants[name])
            del out
            measurements[name].append((ms, peak))
            report(stage=name, repeat=i, ms=ms, incremental_peak_mib=peak)
    fm = statistics.median(x[0] for x in measurements["full"])
    for name in ("fixed", "progressive"):
        rm = statistics.median(x[0] for x in measurements[name])
        report(stage="summary", variant=name, full_ms=fm, roi_ms=rm, decoder_speedup=fm/rm,
               full_peak_mib=max(x[1] for x in measurements["full"]),
               roi_peak_mib=max(x[1] for x in measurements[name]))
    return full
