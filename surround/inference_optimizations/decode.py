"""Viewport decoding with full global attention and original temporal caches."""

from contextlib import ExitStack

import torch

from .geometry import relative_interval, viewport_plan


def _check_decoder(tokenizer):
    decoder = tokenizer.model.model.decoder
    if tokenizer.spatial_compression_factor != 16 or len(decoder.upsamples) != 4:
        raise ValueError("Viewport decoding supports the released Wan 4x16x16 decoder")
    if tokenizer._keep_decoder_cache:
        raise ValueError("Viewport decoding requires a fresh temporal decoder cache")
    for i, group in enumerate(decoder.upsamples):
        layers = list(group.upsamples)
        if (
            len(layers) != (4 if i < 3 else 3)
            or any(type(x).__name__ != "ResidualBlock" for x in layers[:3])
            or (i < 3 and getattr(layers[-1], "mode", "") not in ("upsample2d", "upsample3d"))
        ):
            raise ValueError("Unsupported decoder structure")
    return decoder


@torch.no_grad()
def decode_viewport(model, latent):
    from surround.point_cloud_conditioning.erp_circular_vae import wrapped_latent_columns

    tokenizer = model.tokenizer_vision_gen
    decoder = _check_decoder(tokenizer)
    h, w = latent.shape[-2:]
    if w != 2 * h:
        raise ValueError("Viewport decoding requires a 2:1 ERP")
    pad = wrapped_latent_columns(w) if model._circular_erp else 0
    bounds, crops = viewport_plan(h, w, pad)
    y0, y1, x0, x1 = bounds

    def crop(interval):
        lo, hi = interval

        def hook(module, args, out):
            return out[..., lo:hi].contiguous()

        return hook

    # Hooks preserve the original decoder operations and temporal cache indices.
    # Every temporal chunk uses the same spatial region.
    with ExitStack() as stack:
        stack.callback(decoder.middle[-1].register_forward_hook(crop(crops[0])).remove)
        for i, group in enumerate(decoder.upsamples):
            interval = relative_interval(crops[i], crops[i + 1], 2 if i < 3 else 1)
            stack.callback(group.register_forward_hook(crop(interval)).remove)
        wrapped = torch.cat((latent[..., -pad:], latent, latent[..., :pad]), -1) if pad else latent
        out = tokenizer.decode(wrapped)
    start = crops[-1][0] * 2
    # Copy the final crop so unused rows do not retain backing storage.
    viewport = out[..., y0:y1, x0 - start:x1 - start].contiguous()
    if viewport.shape[-2:] != (y1 - y0, x1 - x0):
        raise RuntimeError("Viewport decoding produced an unexpected viewport shape")
    metadata = {
        "projection": "equirectangular_crop",
        "full_height": 16 * h,
        "full_width": 16 * w,
        "pixel_bounds_y0_y1_x0_x1": [y0, y1, x0 - 16 * pad, x1 - 16 * pad],
        "height": y1 - y0,
        "width": x1 - x0,
    }
    return viewport, metadata
