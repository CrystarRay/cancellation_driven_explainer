"""Synthetic checks of the finite-mask attribution adapter, outside pilot cases."""
import json
import torch
from mem_host import CustomMultiHeadAttention, patch_attention, HERE

torch.set_num_threads(1); torch.manual_seed(45); patch_attention()
rows=[]
with torch.no_grad():
    native=torch.nn.MultiheadAttention(8,2,kdim=12,vdim=12,dropout=0.)
    custom=CustomMultiHeadAttention(8,2,kdim=12,vdim=12,dropout=0.)
    custom.load_state_from_pytorch_mha(native); custom.double(); custom.eval()
    for name,mask in [('none',torch.zeros(4,1,3)),
                      ('partial',torch.tensor([[[0.,-1e10,-1e10]]]).repeat(4,1,1)),
                      ('full',torch.full((4,1,3),-1e10)),
                      ('mixed',torch.tensor([[[0.,0.,-1e10]],[[-1e10,-1e10,-1e10]]]).repeat(2,1,1))]:
        # Match the host's batch-first concatenation followed by permutation.
        q=torch.randn(2,1,8).permute(1,0,2); k=torch.randn(2,3,12).permute(1,0,2)
        reference,_=native(q,k,k,attn_mask=mask)
        value,_,cq,ck,cv=custom.forward_withcontribution(q,k,k,attn_mask=mask.reshape(2,2,1,3))
        total=(cq.sum((0,2))+ck.sum((0,2))+cv.sum((0,2)))
        error=float((value-reference).abs().max()); conservation=float((total-1).abs().max())
        assert error<1e-5 and conservation<1e-8,(name,error,conservation)
        rows.append({'mask':name,'forward_error':error,'column_conservation_error':conservation})
(HERE/'MEM_SYNTHETIC_CHECK.json').write_text(json.dumps(rows,indent=2)+'\n')
print(json.dumps(rows))
