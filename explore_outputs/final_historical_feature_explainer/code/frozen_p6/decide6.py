from bench6 import *
def means(d):return d[d.d>=576].groupby(['method','dataset']).mean(numeric_only=True)
def score(z,m,ref='ordinary'):
    return float((z.loc[m].panel/z.loc[ref].panel).mean())
def develop():
    z=means(data('dev'));chosen={}
    for prefix in 'ABCDEF':
        names=[n for n in TRIALS if n[0]==prefix];best=min(names,key=lambda n:score(z,n));chosen[prefix]=best
        node(prefix,'ADVANCE',f'{best} had the lowest dataset-normalized native panel loss in this family ({score(z,best):.3f} times ordinary).', ['tables/dev.csv','runs/dev'])
    methods={n:asdict(TRIALS[n]) for n in set(chosen.values())|{'A_signed','A_empty_mean','B_secant','B_current','D_trust','E_portfolio','F_stop'}}
    methods.update(dict.fromkeys(['P2','P4','ordinary']));methods['IG3_exchange']=asdict(replace(BASE,origin='ig3'))
    put('locks/select.json',dict(branches=chosen,methods=methods))
def tournament():
    z=means(data('select'));cats=catalog('select')
    roster=[m for m in cats if cats[m] is not None and m in TRIALS and z.loc[m].back.max()<=1 and z.loc[m].worlds.max()<=19]
    candidates=[m for m in roster if (z.loc[m].panel<z.loc['ordinary'].panel).all()] or [m for m in roster if (z.loc[m].panel<1.1*z.loc['ordinary'].panel).all()]
    if not candidates:best='A_signed'
    else:
        v=min(score(z,m) for m in candidates);best=min([m for m in candidates if score(z,m)<=v*1.01],key=lambda m:(sum(a!=b for a,b in zip(cats[m].values(),asdict(BASE).values())),score(z,m)))
    branches=get('locks/select.json')['branches'];initbest=min([m for m in cats if m.startswith('A_')],key=lambda n:score(z,n))
    # Single independently supported component in a different stage.
    src=Policy(**cats[best]);new={}
    for family,field in [('D','moves'),('B','calibration')]:
        n=branches[family];other=TRIALS[n]
        if score(z,n)<1 and getattr(src,field)!=getattr(other,field) and getattr(other,field)!=getattr(BASE,field):
            new['plus_'+n]=asdict(replace(src,**{field:getattr(other,field)}));break
    put('locks/combine.json',dict(best=best,initbest=initbest,methods={best:asdict(src),**new}))
    node('G2','ADVANCE',f'{best} selected using separate tournament links. Standalone alternatives retained.', ['locks/select.json','tables/select.csv','locks/combine.json'])
def acceptable(z,m,base):
    panel=z.loc[m].panel/z.loc[base].panel;unseen=z.loc[m].unseen/z.loc[base].unseen
    return panel.mean()<=.99 and panel.max()<=1.05 and unseen.mean()<=1.05
def combination():
    cats=catalog('combine');z=means(data('combine'));base=get('locks/combine.json')['best'];winner=base
    for m in cats:
        if m!=base and acceptable(z,m,base):winner=m
    src=Policy(**cats[winner]);node('G3','COMBINE' if winner!=base else 'REJECT',f'{winner} retained after comparison with standalone components; {list(cats)} tested.', ['tables/combine.csv','tables/select.csv'])
    # Test whether native budget spent on the redundant competing magnitude start could verify another exchange.
    put('locks/refine.json',dict(base=winner,methods={winner:asdict(src),'one_start':asdict(replace(src,only_primary=True))}))
def refine():
    cats=catalog('refine');z=means(data('refine'));base=get('locks/refine.json')['base']
    win='one_start' if acceptable(z,'one_start',base) else base
    node('G4','REFINE',f'One-start reallocation tested against incumbent. Retained {win}.',['tables/refine.csv','runs/refine'])
    put('locks/full.json',dict(winner=win,policy=cats[win]))
    prune_plan(cats[win],0,[])
def changes(src):
    parts=[]
    if src.origin=='empty_panel':parts.append(('single_slope',replace(src,origin='empty_mean')))
    if src.refresh!='never':parts.append(('no_refresh',replace(src,refresh='never')))
    if src.moves!='single':parts.append(('single_moves',replace(src,moves='single')))
    if src.calibration!='none':parts.append(('no_calibration',replace(src,calibration='none')))
    if src.portfolio or src.beam:parts.append(('no_portfolio',replace(src,portfolio=False,beam=False)))
    if not src.only_primary:parts.append(('one_start',replace(src,only_primary=True)))
    if src.rounds:parts.append(('less_depth',replace(src,rounds=src.rounds-1)))
    if src.start!='magnitude':parts.append(('magnitude',replace(src,start='magnitude')))
    if src.origin in ('empty_mean','empty_panel'):parts.append(('factual_origin',replace(src,origin='factual')))
    if src.target=='native' and src.origin=='factual':parts.append(('linear_target',replace(src,target='linear')))
    if src.anchor and src.rounds:parts.append(('no_feedback',replace(src,anchor=False)))
    return parts
def prune_plan(policy,i,history):
    src=Policy(**policy);ph='prune' if not i else 'prune'+str(i)
    put('locks/'+ph+'.json',dict(methods={'full':asdict(src),**{n:asdict(v) for n,v in changes(src)}},history=history))
def pruned(phase):
    config=get('locks/'+phase+'.json');z=means(data(phase));orig=z.loc['full'];pick=None
    fullz=means(data('prune')).loc['full']
    for m in config['methods']:
        if m=='full':continue
        a=z.loc[m];valid=all((a.panel-r.panel<=.001).all() and (a.unseen-r.unseen<=.002).all() for r in [orig,fullz])
        if valid:pick=m;break
    history=config['history']+[dict(phase=phase,removed=pick)]
    if pick:
        prune_plan(config['methods'][pick],len(history),history);return
    policy=config['methods']['full'];node('G5','PRUNE',f'Backward elimination completed on separate links. Decisions {history}.',['locks/full.json','tables/'+phase+'.csv'])
    put('locks/final.json',dict(policy=policy,pruning=history))
if __name__=='__main__':{'dev':develop,'select':tournament,'combine':combination,'refine':refine}.get(sys.argv[1],lambda:pruned(sys.argv[1]))()
