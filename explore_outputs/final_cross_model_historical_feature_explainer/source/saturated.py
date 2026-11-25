"""VJP for legacy float32 additive masks that round away all query/key logits.

The unmodified native attention supplies every primal output. Only all-padded
heads (with ten identical float32 logits) need a different local derivative.
"""
from contextlib import contextmanager
from unittest.mock import patch
import torch
import torch.nn.functional as F

@contextmanager
def native_mask_gradient(layer):
    mha=layer.multi_head_target
    native=mha.forward
    def forward(query,key,value,attn_mask):
        out,weights=native(query,key,value,attn_mask=attn_mask)
        empty=(attn_mask==-1e10).all(dim=-1)
        if not empty.any() or not query.requires_grad and not key.requires_grad:
            return out,weights
        h=mha.num_heads
        L,B,D=query.shape
        assert L==1 and mha.dropout==0 and not mha.batch_first and key is value
        if mha.in_proj_weight is None:
            w=(mha.q_proj_weight,mha.k_proj_weight,mha.v_proj_weight)
        else:w=mha.in_proj_weight.chunk(3)
        bias=mha.in_proj_bias.chunk(3)
        def proj(x,i):
            return F.linear(x,w[i],bias[i]).reshape(len(x),B*h,D//h).transpose(0,1)
        q,k,v=proj(query,0),proj(key,1),proj(value,2)
        logits=(q*(D//h)**-.5)@k.transpose(-1,-2)+attn_mask
        assert ((logits.max(-1).values-logits.min(-1).values)[empty]==0).all()
        logits=torch.where(empty[:,:,None],logits.detach(),logits)
        result=(logits.softmax(-1)@v).transpose(0,1).reshape(L,B,D)
        result=F.linear(result,mha.out_proj.weight,mha.out_proj.bias)
        return out.detach()+(result-result.detach()),weights
    with patch.object(mha,'forward',forward):yield
