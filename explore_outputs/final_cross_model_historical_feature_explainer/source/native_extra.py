"""Check pending-message transitions with vendor code and donor leakage by address."""
from hosts import *
def run(ds):
    h=Host(ds,'TGN',0 if ds=='reddit' else 7821);net=h.net;cc=h.cc
    # Replay the first updates using vendor message creation, storage, last aggregation and GRU.
    net.memory.__init_memory__();net.memory.to(dtype=net.edge_raw_features.dtype);diffs=[]
    with torch.no_grad():
        for j,b in enumerate(cc.groups[:5]):
            u,v,t,e=b
            for a,bp in [(u,v),(v,u)]:
                nodes,msg=net.get_raw_messages(a,None,bp,None,t,e)
                net.memory.store_raw_messages(nodes,msg)
            nodes=np.unique(np.r_[u,v]);net.update_memory(nodes,net.memory.messages)
            net.memory.clear_messages(nodes)
            diffs.append(float(abs(net.memory.memory-cc.memory(j+1)).max()))
    assert max(diffs)<(2e-5 if ds=='reddit' else 2e-8),diffs
    dump(ROOT/f'tables/native_pending_{ds}.json',dict(batch_size=200,max_memory_errors=diffs,starting_state='empty memory and pending queue',verified_batches=list(range(5))))
if __name__=='__main__':run(sys.argv[1])
