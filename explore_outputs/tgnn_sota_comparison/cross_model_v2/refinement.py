"""One predeclared candidate: native-corrected mechanism-guided search."""
from itertools import combinations
import time
import numpy as np
import torch
from selection import select


@torch.no_grad()
def corrected(model, case):
    started=time.monotonic()
    chosen,landscape,response,scores=select(model,case,50000,return_context=True)
    n,cap=len(response.events),case['qiea_budget']
    f0=chosen['original_logit']
    # Native exact singleton evaluations have already occurred. Reuse them.
    exact={():f0, **{(i,):float(v) for i,v in enumerate(chosen['singleton_logits'])}}
    assert len(exact)<=500
    trace=[]
    def evaluate(sets):
        for ids in sets:
            ids=tuple(sorted(ids))
            if ids not in exact and len(exact)<500:
                exact[ids]=response.native(response.events[list(ids)])
                trace.append({'deleted':response.events[list(ids)].tolist(),'native_logit':exact[ids]})
    old=tuple(np.flatnonzero(np.isin(response.events,chosen['methods']['mechanism_combination']['deleted'])))
    evaluate([old])
    # Native correction of 64 best mechanism-proposed sets (no baseline input).
    evaluate(scores.top(list(scores.values),64))
    scores.ceiling=60000
    while len(exact)<500:
        beam=sorted(exact,key=lambda s:(exact[s],len(s),s))[:4]
        proposals=set()
        for state in beam:
            remaining=[i for i in range(n) if i not in state]
            if len(state)<cap:
                proposals.update(tuple(sorted((*state,i))) for i in remaining)
            if len(state)+2<=cap:
                proposals.update(tuple(sorted((*state,*pair))) for pair in combinations(remaining,2))
            for drop in state:
                reduced=tuple(i for i in state if i!=drop)
                proposals.add(reduced)
                proposals.update(tuple(sorted((*reduced,i))) for i in remaining)
        available=scores.evaluate(proposals)
        candidates=[s for s in available if s not in exact]
        if not candidates:
            candidates=[s for s in scores.values if s not in exact and len(s)<=cap]
        if not candidates: break
        evaluate(scores.top(candidates,min(16,500-len(exact))))
    winner=min(exact,key=lambda s:(exact[s],len(s),s))
    assert exact[winner]<=exact[old]
    chosen['uncorrected_methods']=chosen['methods']
    chosen['methods']={'mechanism_combination':{'deleted':response.events[list(winner)].tolist(),
                        'selected_native_logit':exact[winner]}}
    chosen['refinement']={'native_query_ceiling':500,'native_unique_sets':len(exact),
        'native_extra_joint_evaluations':trace,'surrogate_unique_sets':len(scores.values),
        'surrogate_ceiling':60000,'surrogate_score_limit_reached':scores.truncated,
        'original_proposal_native_logit':exact[old]}
    chosen['native_full_calls']=response.native_full_calls
    chosen['surrogate_top_layer_instances']=response.surrogate_calls
    chosen['selection_seconds']=time.monotonic()-started
    assert response.native_full_calls==len(exact)<=500
    return chosen,landscape
