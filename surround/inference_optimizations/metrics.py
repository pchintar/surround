"""Optional stage timing and allocated/reserved GPU memory measurements."""
from contextlib import contextmanager
import hashlib
import json
import os
import time

import torch


def enabled():
    return os.environ.get("SURROUND_PROFILE")=="1"


def report(**fields):
    print("SURROUND_PERF "+json.dumps(fields),flush=True)


@contextmanager
def measure(name):
    if not enabled():
        yield
        return
    torch.cuda.synchronize()
    initial=torch.cuda.memory_allocated()
    initial_reserved=torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    yield
    torch.cuda.synchronize()
    ms=1000*(time.perf_counter()-t)
    peak=torch.cuda.max_memory_allocated()
    report(stage=name,ms=ms,initial_mib=initial/2**20,
           end_mib=torch.cuda.memory_allocated()/2**20,
           peak_mib=peak/2**20,incremental_peak_mib=(peak-initial)/2**20,
           initial_reserved_mib=initial_reserved/2**20,
           peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def latent_hash(latent):
    if enabled():
        raw=latent.detach().contiguous().cpu().view(torch.uint8).numpy()
        report(stage="latent_hash",shape=list(latent.shape),dtype=str(latent.dtype),
               sha256=hashlib.sha256(raw).hexdigest())

