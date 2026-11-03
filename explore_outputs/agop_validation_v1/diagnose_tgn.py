"""Reproduce native all-masked-row numerical diagnosis without permanent changes."""
from pathlib import Path
import numpy as np
import torch

from hosts import Host
from campaign import HERE, sha256_file, write_json


def diagnose():
    host=Host('reddit','tgn'); target=host.target(605202)
    events=sorted({r.event_id for r in host.trace(target)}); n=len(events)
    d=np.zeros(n); d[events.index(605150)]=1; ones=np.ones(n)
    native=host.logit(target)
    with host.gates(target,events) as gated:
        _,g=gated.gradient(ones)
        fd=(gated.value(ones+.001*d)-gated.value(ones-.001*d))/.002
    records=[]; handles=[]
    def recenter(module,args,kwargs):
        mask=kwargs['attn_mask']; all_masked=(mask < -1e9).all(dim=-1,keepdim=True)
        records.append({'rows':len(mask),'fully_masked_rows':int(all_masked.sum())})
        kwargs['attn_mask']=mask.masked_fill(all_masked.expand_as(mask),0)
        return args,kwargs
    try:
        for module in host.model.embedding_module.attention_models:
            handles.append(module.multi_head_target.register_forward_pre_hook(recenter,with_kwargs=True))
        changed=host.logit(target)
        with host.gates(target,events) as gated:
            _,recentered_g=gated.gradient(ones)
            recentered_fd=(gated.value(ones+.001*d)-gated.value(ones-.001*d))/.002
    finally:
        for handle in handles: handle.remove()
    restored=host.logit(target); host.check_state()
    if restored!=native: raise RuntimeError('Native prediction not restored')
    result={'query':605202,'coordinate_event':605150,'native_logit':native,'native_autograd':float(g@d),
        'native_fd':fd,'diagnostic_recentered_logit':changed,'diagnostic_recentered_autograd':float(recentered_g@d),
        'diagnostic_recentered_fd':recentered_fd,'mask_records':records,
        'native_restored_logit':restored,'permanent_model_changes':False,
        'code_sha256':sha256_file(Path(__file__)), 'checkpoint_sha256':host.checkpoint_sha256}
    write_json(HERE/'TGN_MASK_DIAGNOSTIC_REPLAY.json',result)
    print({k:v for k,v in result.items() if k!='mask_records'})


if __name__=='__main__': diagnose()
