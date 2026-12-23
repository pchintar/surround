"""Opt-in, exact-latent preparation experiment and stage timing."""
from contextlib import ExitStack, contextmanager
import hashlib
import json
import os
import time
from unittest.mock import patch

import torch


def report(**fields):
    print("SURROUND_ACCEL " + json.dumps(fields), flush=True)


def timed(fn):
    torch.cuda.synchronize()
    t=time.perf_counter()
    result=fn()
    torch.cuda.synchronize()
    return result, 1000*(time.perf_counter()-t)


class Events:
    def __init__(self):
        self.events=[]

    def wrap(self,name,fn):
        def wrapped(*args,**kwargs):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            t=time.perf_counter()
            result=fn(*args,**kwargs)
            cpu=1000*(time.perf_counter()-t)
            end.record()
            shape=list(args[0].shape) if args and isinstance(args[0],torch.Tensor) else None
            self.events.append((name,start,end,cpu,shape))
            return result
        return wrapped

    def flush(self):
        torch.cuda.synchronize()
        totals={}
        for name,start,end,cpu,shape in self.events:
            ms=start.elapsed_time(end)
            row=totals.setdefault(name,{"calls":0,"gpu_interval_ms":0.0,"host_call_ms":0.0})
            row["calls"]+=1
            row["gpu_interval_ms"]+=ms
            row["host_call_ms"]+=cpu
            if name in ("encode","block_velocity","denoise"):
                report(stage="call",name=name,shape=shape,gpu_interval_ms=ms,host_call_ms=cpu)
        report(stage="detail",totals=totals)


@contextmanager
def detail(model, names):
    events=Events()
    with ExitStack() as stack:
        if os.environ.get("SURROUND_ACCEL_DETAIL")=="1":
            for name in names:
                method=getattr(model,name)
                stack.enter_context(patch.object(model,name,events.wrap(name.lstrip("_"),method)))
            if "denoise" in names:
                for name,module in model.net.named_modules():
                    leaf=name.rsplit(".",1)[-1]
                    if leaf in ("self_attn","mlp_moe_gen","input_generation_modulation","mlp_generation_modulation"):
                        stack.enter_context(patch.object(module,"forward",events.wrap(leaf,module.forward)))
        yield
    if events.events:
        events.flush()


def lean_vision_encode(model,raw,num_items,condition_indexes):
    """Replace only the unconditioned target's dead latent, not its render."""
    if (torch.is_grad_enabled() or num_items != [len(raw)] or len(raw)<2
            or condition_indexes != [[]]):
        raise ValueError("lean encode only supports one fully generated AR target with input photos")
    target=raw[-1]
    tok=model.tokenizer_vision_gen
    if target.ndim!=5 or target.shape[0]!=1 or target.shape[1]!=3:
        raise ValueError("unexpected target shape")
    _,_,t,h,w=target.shape
    s=tok.spatial_compression_factor
    if h%s or w%s or (t-1)%tok.temporal_compression_factor:
        raise ValueError("target shape must match VAE lattice")
    # All preceding items are ordinary, non-circular context encodes.
    ctx=[model.encode(state).contiguous().float() for state in raw[:-1]]
    placeholder=target.new_zeros((1,tok.latent_ch,tok.get_latent_num_frames(t),h//s,w//s),
                                 dtype=torch.float32)
    return [*ctx,placeholder]


def prepare(model,data_batch,seed,mode):
    from cosmos_framework.data.generator.sequence_packing import build_sequence_plans_from_data_batch

    if mode not in ("baseline","lean"):
        raise ValueError("SURROUND_ACCEL_MODE must be baseline or lean")
    def baseline():
        return model._prepare_inference_data(data_batch,seed)[:3]

    def lean():
        plans=build_sequence_plans_from_data_batch(data_batch=data_batch,
            input_video_key=model.input_video_key,input_image_key=model.input_image_key)
        conditions=[p.condition_frame_indexes_vision for p in plans]
        if (len(plans)!=1 or len(seed)!=1 or conditions != [[]] or
                model.config.action_gen or model.config.sound_gen):
            raise ValueError("lean preparation only supports one fully generated vision-only AR sample")
        # The generic sampler's unconditional tokens, packed masks, reference
        # and initial noise are unused by the AR sampler. Keep the original
        # conditional/unconditional tokenizer routine to minimize differences.
        def encoder(raw_state_vision,num_vision_items_per_sample,vision_condition_indexes):
            return lean_vision_encode(model,raw_state_vision,num_vision_items_per_sample,
                                      vision_condition_indexes)
        with patch.object(model,"_encode_vision_x0_tokens",encoder):
            clean=model.get_data_and_condition(data_batch,vision_condition_indexes=conditions)
        text,_=model._get_inference_text_tokens(data_batch,False)
        return plans,clean,text

    with detail(model,("encode","_encode_vision_x0_tokens","build_vision_patch_features",
                       "get_data_and_condition","_get_inference_text_tokens","_pack_input_sequence")):
        result,ms=timed(baseline if mode=="baseline" else lean)
    report(stage="prepare",mode=mode,ms=ms)
    return result


def rollout(model,mode,**kwargs):
    if os.environ.get("SURROUND_ACCEL_ATTN")=="1":
        from .attention_probe import attention_profile
        context=attention_profile(model,report)
    else:
        context=detail(model,("_prefill_kv_cache","_block_velocity","denoise"))
    with context:
        result,ms=timed(lambda:model._rollout(**kwargs))
    report(stage="rollout",mode=mode,ms=ms)
    # Exact bytes of actual generated latents, outside timing. Matching hashes
    # between identical-seed runs checks that the skipped preparation is dead.
    raw=result.detach().contiguous().cpu().view(torch.uint8).numpy()
    report(stage="latent_hash",mode=mode,dtype=str(result.dtype),shape=list(result.shape),
           sha256=hashlib.sha256(raw).hexdigest())
    return result
