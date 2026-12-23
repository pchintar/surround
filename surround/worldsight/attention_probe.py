"""Attention attribution and isolated candidate screens on actual model operands."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch
import statistics

import torch
import torch.nn.functional as F


def _bench(fn, repeats=5):
    for _ in range(2):
        out=fn()
        del out
    torch.cuda.synchronize()
    elapsed=[]
    for _ in range(repeats):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        out=fn()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
        del out
    return statistics.median(elapsed)


def _compare(ref,out):
    error=(ref.float()-out.float()).abs()
    return dict(equal=torch.equal(ref.contiguous().view(torch.uint8),
                                  out.contiguous().view(torch.uint8)),
                mae=error.mean().item(),max_abs=error.max().item())


def screen_attention(capture,report):
    if "qkv" not in capture:
        report(stage="attention_screen_skipped",reason="no denoising attention captured")
        return
    from cosmos_framework.model.attention import attention
    q,k,v,kwargs=capture["qkv"]
    report(stage="attention_operands",q=list(q.shape),k=list(k.shape),v=list(v.shape),
           dtype=str(q.dtype),strides=[list(x.stride()) for x in (q,k,v)])
    base=lambda:attention(q,k,v,**kwargs)
    ref=base()
    baseline=_bench(base)
    report(stage="attention_screen",variant="auto",ms=baseline,equal=True,mae=0,max_abs=0)
    variants={name:(lambda name=name:attention(q,k,v,**(kwargs|{"backend":name})))
              for name in ("cudnn","flash2","flash3","flash4")}
    def sdpa():
        from torch.nn.attention import SDPBackend,sdpa_kernel
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),
                   v.transpose(1,2),is_causal=False,enable_gqa=q.shape[2]!=k.shape[2]).transpose(1,2).contiguous()
    # This case is noncausal with default scaling, as used for AR denoising.
    if not kwargs.get("is_causal",False) and kwargs.get("scale") is None:
        variants["torch_flash_sdpa"]=sdpa
    for name,fn in variants.items():
        try:
            out=fn()
            stats=_compare(ref,out)
            del out
            ms=_bench(fn)
            report(stage="attention_screen",variant=name,ms=ms,speedup=baseline/ms,**stats)
        except (RuntimeError,ValueError,ImportError,NotImplementedError,AssertionError,TypeError) as exc:
            report(stage="attention_screen_unavailable",variant=name,error=str(exc)[:300])
    del ref


def screen_qkv(capture,report):
    if "projection" not in capture:
        return
    module,x=capture["projection"]
    layers=(module.q_proj_moe_gen,module.k_proj_moe_gen,module.v_proj_moe_gen)
    dims=[l.weight.shape[0] for l in layers]
    w=torch.cat([l.weight for l in layers])
    bias=None if all(l.bias is None for l in layers) else torch.cat([
        l.bias if l.bias is not None else l.weight.new_zeros(l.weight.shape[0]) for l in layers])
    def original():
        return tuple(l(x) for l in layers)
    def fused():
        return tuple(t.contiguous() for t in F.linear(x,w,bias).split(dims,dim=-1))
    ref=original()
    out=fused()
    stats=[_compare(a,b) for a,b in zip(ref,out)]
    del ref,out
    bm,om=_bench(original),_bench(fused)
    report(stage="qkv_screen",input_shape=list(x.shape),output_dims=dims,
           baseline_ms=bm,fused_ms=om,speedup=bm/om,outputs=stats,
           temporary_weight_mib=w.numel()*w.element_size()/2**20)


@contextmanager
def attention_profile(model,report):
    import surround.point_cloud_conditioning.kv_cache as kv
    from cosmos_framework.model.attention import frontend
    from cosmos_framework.model.generator.mot.unified_mot import PackedAttentionMoT
    entries=[]
    capture={}
    state={"kind":"other"}
    choices=Counter()

    def wrap(category,fn,capture_projection=None):
        def wrapped(*args,**kwargs):
            kind=state["kind"]
            if capture_projection is not None and kind=="denoise" and "projection" not in capture:
                capture["projection"]=(capture_projection,args[0].detach())
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            out=fn(*args,**kwargs)
            end.record()
            entries.append((kind,category,start,end))
            return out
        return wrapped

    def core(*args,**kwargs):
        if state["kind"]=="denoise" and "qkv" not in capture:
            capture["qkv"]=(*[x.detach() for x in args[:3]],dict(kwargs))
        return core_fn(*args,**kwargs)

    def choose(*args,**kwargs):
        result=choose_fn(*args,**kwargs)
        choices[(state["kind"],str(result))]+=1
        return result

    def outer(fn):
        def wrapped(*args,**kwargs):
            old=state["kind"]
            state["kind"]=getattr(kwargs.get("memory_value"),"kind","other")
            try:
                return wrap("self_attn",fn)(*args,**kwargs)
            finally:
                state["kind"]=old
        return wrapped

    core_fn=kv.attention
    choose_fn=frontend.choose_backend
    with ExitStack() as stack:
        stack.enter_context(patch.object(kv,"attention",wrap("attention_core",core)))
        stack.enter_context(patch.object(frontend,"choose_backend",choose))
        stack.enter_context(patch.object(kv,"_concat_kv",wrap("kv_concat",kv._concat_kv)))
        for module in model.net.modules():
            if not isinstance(module,PackedAttentionMoT):
                continue
            stack.enter_context(patch.object(module,"forward",outer(module.forward)))
            stack.enter_context(patch.object(module,"dispatch_attention_fn",
                                             wrap("dispatch",module.dispatch_attention_fn)))
            stack.enter_context(patch.object(module,"_apply_rotary_pos_emb",
                                             wrap("rope",module._apply_rotary_pos_emb)))
            for name in ("q_proj","k_proj","v_proj","o_proj","q_proj_moe_gen",
                         "k_proj_moe_gen","v_proj_moe_gen","o_proj_moe_gen","q_norm",
                         "k_norm","q_norm_moe_gen","k_norm_moe_gen","k_norm_und_for_gen"):
                component=getattr(module,name,None)
                if component is None:
                    continue
                stack.enter_context(patch.object(component,"forward",wrap(name,component.forward,
                    module if name=="q_proj_moe_gen" else None)))
        yield
    torch.cuda.synchronize()
    totals={}
    for kind,category,start,end in entries:
        row=totals.setdefault(kind,{}).setdefault(category,{"calls":0,"ms":0.0})
        row["calls"]+=1
        row["ms"]+=start.elapsed_time(end)
    report(stage="attention_breakdown",totals=totals,
           backend_choices=[dict(kind=k,backend=b,calls=n) for (k,b),n in choices.items()])
    screen_attention(capture,report)
    screen_qkv(capture,report)
