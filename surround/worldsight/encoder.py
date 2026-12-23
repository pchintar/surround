"""Opt-in render encoder allocation experiment; unchanged convolution geometry."""
from contextlib import ExitStack
import hashlib
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from .metrics import report


def padded_input(x, cache, padding):
    """One padded allocation, with the cached frames copied into its left halo."""
    left = padding[4]
    if cache is not None and left:
        n = cache.shape[2]
        if not (0 < n <= left):
            raise ValueError("Unexpected causal cache extent")
        out = F.pad(x, padding)
        h, w = x.shape[-2:]
        out[:, :, left-n:left, padding[2]:padding[2]+h,
            padding[0]:padding[0]+w].copy_(cache)
        return out
    return F.pad(x, padding) if any(padding) or x.storage_offset() else x


def _optimized_conv(original):
    def forward(layer, x, cache_x=None):
        if (not x.is_contiguous() or
                (cache_x is not None and layer._padding[4] > 0 and
                 (cache_x.device != x.device or cache_x.dtype != x.dtype or
                  not 0 < cache_x.shape[2] <= layer._padding[4]))):
            return original(layer, x, cache_x)
        return torch.nn.Conv3d.forward(layer, padded_input(x, cache_x, layer._padding))
    return forward


def _optimized_norm(original):
    def forward(layer, x):
        # In-place only when ordinary PyTorch promotion keeps the same dtype.
        if (layer.gamma.dtype != x.dtype or
                (isinstance(layer.bias, torch.Tensor) and layer.bias.dtype != x.dtype)):
            return original(layer, x)
        y = F.normalize(x, dim=1 if layer.channel_first else -1)
        return y.mul_(layer.scale).mul_(layer.gamma).add_(layer.bias)
    return forward


def _owned_chunk(vae, x_chunk, feat_cache, scale):
    # Eager encode owns this list and never reads an earlier version.
    # Replacing entries releases old cache storage immediately.
    assert x_chunk.is_contiguous()
    assert all(c is None or c.is_contiguous() for c in feat_cache)
    out = vae.encoder(x_chunk, feat_cache=feat_cache)
    assert out.is_contiguous()
    assert all(c is None or c.is_contiguous() for c in feat_cache)
    mu, _log_var = vae.conv1(out).chunk(2, dim=1)
    return vae._normalize_latent(mu, scale), feat_cache


@torch.no_grad()
def render_encode(model, video, mode):
    """Measure a single real render; never reset the surrounding prepare peak."""
    from cosmos_framework.model.generator.tokenizers import wan2pt2_vae_4x16x16 as wan

    vae = model.tokenizer_vision_gen.model.model
    if mode not in ("baseline", "packed"):
        raise ValueError("SURROUND_RENDER_ENCODER must be baseline or packed")
    if mode == "packed" and (not isinstance(vae, wan.WanVAE_) or
                             getattr(vae, "_aot_chunk_fns", None)):
        raise ValueError("Packed render experiment requires the eager Wan VAE")
    with ExitStack() as stack:
        if mode == "packed":
            stack.enter_context(patch.object(wan.CausalConv3d, "forward",
                _optimized_conv(wan.CausalConv3d.forward)))
            stack.enter_context(patch.object(wan.RMS_norm, "forward",
                _optimized_norm(wan.RMS_norm.forward)))
            stack.enter_context(patch.object(wan.WanVAE_, "_encode_chunk_impl", _owned_chunk))
        torch.cuda.synchronize()
        initial = torch.cuda.memory_allocated()
        start = time.perf_counter()
        latent = model._encode_target(video)
        torch.cuda.synchronize()
        ms = (time.perf_counter()-start)*1000
    raw = latent.detach().contiguous().cpu().view(torch.uint8).numpy()
    report(stage="render_encode", variant=mode, ms=ms,
           shape=list(latent.shape), sha256=hashlib.sha256(raw).hexdigest(),
           initial_mib=initial/2**20,
           prepare_peak_so_far_mib=torch.cuda.max_memory_allocated()/2**20)
    return latent
