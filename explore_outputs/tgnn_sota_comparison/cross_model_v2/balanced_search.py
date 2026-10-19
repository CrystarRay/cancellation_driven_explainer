"""Cardinality-budgeted mechanism beam: avoid exhausting budget at size 2/3."""
from itertools import combinations
from search import greedy


def combination(scores, budget, width=4):
    old_best,path=greedy(scores,budget)
    global_limit=scores.ceiling
    singles={i:scores.values[(i,)] for i in range(scores.n)}
    beams={0:[()]}
    trace=[]
    def shortlist(state):
        remaining=[i for i in range(scores.n) if i not in state]
        if len(remaining)<=32: return remaining
        signed=sorted(remaining,key=lambda i:(-singles[i],i))
        magnitude=sorted(remaining,key=lambda i:(-abs(singles[i]),i))
        chosen=set(signed[:6]+magnitude[:6])
        for i in signed:
            if len(chosen)>=12: break
            chosen.add(i)
        return sorted(chosen)
    def bounded(proposals, limit):
        proposals=set(tuple(sorted(s)) for s in proposals)
        known=[s for s in proposals if s in scores.values]
        missing=[s for s in proposals if s not in scores.values]
        missing.sort(key=lambda s:(-sum(singles[i] for i in s),len(s),s))
        room=max(0,limit-len(scores.values))
        return scores.evaluate(known+missing[:room])
    for size in range(1,budget+1):
        start=len(scores.values)
        quota=(global_limit-start)//(budget-size+1)
        stage_limit=start+quota
        proposals={s for s in path if len(s)==size}
        for state in beams.get(size-1,[]):
            proposals.update(tuple(sorted((*state,i))) for i in range(scores.n) if i not in state)
        for state in beams.get(size-2,[]):
            proposals.update(tuple(sorted((*state,*pair))) for pair in combinations(shortlist(state),2))
        # Reserve 40% of this cardinality's remaining quota for swaps.
        available=bounded(proposals,start+int(.6*quota))
        if not available:
            available=[s for s in path if len(s)==size]
        beam=scores.top(available,width)
        swaps=set(beam)
        for state in beam:
            for drop in state:
                reduced=tuple(i for i in state if i!=drop)
                swaps.update(tuple(sorted((*reduced,i))) for i in shortlist(state))
        available=bounded(swaps,stage_limit)
        beams[size]=scores.top(set(beam)|set(available),width)
        trace.append({'size':size,'stage_unique_scored':len(scores.values)-start,
            'stage_quota':quota,'unique_scored':len(scores.values),'beam':[list(s) for s in beams[size]]})
    best=scores.top(list(scores.values),1)[0]
    assert scores.values[best]>=scores.values[old_best]
    return best,{'old_greedy':list(old_best),'greedy_path':[list(s) for s in path],
        'unique_scored':len(scores.values),'score_limit_reached':len(scores.values)>=global_limit,
        'predicted_effect':scores.values[best],'trace':trace,'search_variant':'cardinality_budgeted_v2'}
