"""Data-dependent, bounded research controller. No confirmation data used for selection."""
from solver3 import *
def frame(phase):
    files=sorted((OUT/'runs'/phase).glob('*/metrics.csv'))
    expected=sum(r['split']=={'refine':'combine'}.get(phase,phase) for r in read('locks/cohorts.json'))
    if phase.startswith('prune_step_'):expected=8
    if phase=='test':expected=56
    if phase=='wide':expected=8
    assert len(files)==expected,(phase,len(files),expected)
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
def table(name,df):df.to_csv(OUT/f'tables/{name}.csv',index=False)
def summary(phase):
    d=frame(phase)
    a=d.groupby(['dataset','method'])[['in_mean','in_worst','out_mean','out_tail','suppression','attain','absolute','worlds','backwards','seconds']].mean().reset_index()
    table(phase+'_summary',a);return a
def cancellation():
    data=[]
    for file in sorted((OUT/'runs/dev').glob('*/singletons.npy')):
        si=np.load(file);f=file.parent;a=np.load(f/'native.npz');df=pd.read_csv(f/'metrics.csv')
        z=df[df.method.isin(['gradient','P2','A_hard','A_keep','E_mask'])].drop_duplicates(['k','index'])
        sg=np.sign(a['y']) or 1.
        for row in z.to_dict('records'):
            m=a['masks'][row['index']];y=a['y'];i=row['index']
            for j in range(3):
                mass=abs(si[j,~m]).sum();total=si[j,~m].sum();ret=y-a['keep'][i,j];rem=y-a['remove'][i,j]
                ms=abs(si[j,m]).sum();me=si[j,m].sum()
                data.append(dict(dataset=row['dataset'],query=row['query'],k=row['k'],method=row['method'],ref=j,selected=np.flatnonzero(m).tolist(),cancel=(mass-abs(total))/(mass+1e-14),selected_cancel=(ms-abs(me))/(ms+1e-14),mass=mass,rem_mass=ms,nonadd=abs(ret-total),rem_nonadd=abs(rem-me),distance=np.linalg.norm((a['x']-a['refs'][j])[a['cols']]),error=abs(ret),removal=sg*rem,unseen=row['out_mean']))
    d=pd.DataFrame(data);table('cancellation',d);res=[]
    for ds,g in d.groupby('dataset'):
        for outcome in ['unseen','removal','nonadd']:
            slopes=[]
            for q,z in g.groupby('query'):
                cov=['k','mass','distance']+([] if outcome=='nonadd' else ['nonadd'])
                X=np.column_stack([np.ones(len(z)),z[cov],pd.get_dummies(z.ref).to_numpy()]);xc=z.cancel-X@np.linalg.lstsq(X,z.cancel,rcond=None)[0]
                if xc@xc>1e-10:slopes.append(float(xc@z[outcome]/(xc@xc)))
            sims=np.random.default_rng(328).choice(slopes,(5000,len(slopes))).mean(1);lo,hi=np.quantile(sims,[.025,.975])
            res.append(dict(dataset=ds,outcome=outcome,beta=np.mean(slopes),low=lo,high=hi,n=len(slopes)))
    tab=pd.DataFrame(res);table('cancellation_slopes',tab)
    eligible=bool((tab[tab.outcome=='unseen'].low>0).all())
    write('locks/cancellation.json',dict(eligible=eligible,results=res))
    d['high_cancel']=d.groupby('dataset').cancel.transform(lambda x:x>x.median());d['good_retention']=d.groupby('dataset').error.transform(lambda x:x<=x.median());d['poor_removal']=d.removal<d.dataset.map(floor)
    table('cancellation_examples',d.groupby(['dataset','high_cancel','good_retention','poor_removal']).head(1))
    a=summary('dev')
    for node,prefix,desc in [('A','A_','Joint keep/remove selection'),('B','B_','Opposing signed singleton effects'),('C','C_','Empirical reference-risk transport'),('D','D_','Discrete search and local slope alternatives'),('E','E_','Projected balanced historical masks'),('F','F_','Batching and adaptive allocation')]:
        sub=a[a.method.str.startswith(prefix)]
        record(node,'ADVANCE' if node!='B' or eligible else 'REJECT',desc,'Signed singleton adjustment '+('passed' if eligible else 'failed')+' the prespecified replication criterion.' if node=='B' else f'{sub.method.nunique()} policies measured on identical development queries.','selection cohort',metrics=res if node=='B' else sub.to_dict('records'),cohorts='locks/cohorts.json / dev',calls='runs/dev/*/metrics.csv',numerics='tables/qualification.json',uncertainty='Exploratory across five links per dataset',retry=0,version='solver3.py')
def winner():
    a=summary('tournament');d=frame('tournament')
    valid=d.groupby('method').agg(w=('worlds','max'),b=('backwards','max'));eligible=set(valid.query('w<=40 and b<=3').index)
    candidates={**VAR}
    if read('locks/cancellation.json')['eligible']:candidates['B_penalty']=replace(BASE,cancel=.1)
    a=a[a.method.isin(eligible & candidates.keys())].copy()
    a['rank']=a.groupby('dataset').out_mean.rank()+a.groupby('dataset').in_mean.rank()+a.groupby('dataset').attain.rank(ascending=False)
    t=a.groupby('method')[['rank','worlds']].mean().sort_values(['rank','worlds']);table('tournament_ranking',t.reset_index())
    win=t.index[0];cfg=candidates[win]
    # Only test one different family's measured benefit. Use its best single-axis result.
    diffs=[('C_population','out_mean',False,'bank'),('D_pair','in_mean',False,'move'),('F_stop','worlds',False,'stop'),('A_retention_first','attain',True,'rule')]
    combo=None
    for alt,metric,larger,field in diffs:
        if alt==win or alt not in set(a.method):continue
        av=a.groupby('method')[metric].mean();v=getattr(candidates[alt],field)
        if getattr(cfg,field)!=v and (av[alt]>av[win] if larger else av[alt]<av[win]):
            combo=(alt,field,replace(cfg,**{field:v}));break
    variants={'winner':cfg}
    if combo:variants.update(component=candidates[combo[0]],combined=combo[2])
    write('locks/combine.json',dict(winner=win,rationale=combo[:2] if combo else None,variants={n:asdict(c) for n,c in variants.items()}))
    record('G1','COMBINE','Different search strategies improve distinct fidelity endpoints.',f'{win} ranked first among new eligible policies. Selected complement {combo[:2] if combo else None}.','component comparison',reference='PROTOCOL.md',metrics='tables/tournament_summary.csv',cost='tables/tournament_ranking.csv')
def accept(a,base,challenger):
    t=a.groupby('method')[['out_mean','in_mean','attain']].mean();d=t.loc[challenger]-t.loc[base]
    return bool(d.out_mean<=.001 and sum([d.out_mean<0,d.in_mean<0,d.attain>0])>=2)
def combine():
    a=summary('combine');lock=read('locks/combine.json');use='combined' if 'combined' in lock['variants'] and accept(a,'winner','combined') else 'winner';cfg=Policy(**lock['variants'][use])
    # If floor attainment is limited, steer one proposal toward the target-class extreme
    # by changing the second initialization. If already using magnitude, test retention-first.
    correction=replace(cfg,init='signed') if cfg.init!='signed' else replace(cfg,rule='retention')
    write('locks/refine.json',dict(choice=use,variants={'incumbent':asdict(cfg),'oriented_start':asdict(correction)}))
    record('G2','REFINE','Distinct single-component strengths transfer when combined.',f'Retained {use}. Test a signed suppression initialization on the same development links.','bounded refinement',metrics='tables/combine_summary.csv')
def refine():
    a=summary('refine');lock=read('locks/refine.json');choice='oriented_start' if accept(a,'incumbent','oriented_start') else 'incumbent'
    full=Policy(**lock['variants'][choice]);options=prunings(full)
    states={'full':full}
    for nm,change in options:states['minus_'+nm]=replace(full,**change)
    write('locks/prune.json',dict(choice=choice,options=options,variants={n:asdict(c) for n,c in states.items()}))
    record('G3','PRUNE','A target-oriented start addresses floor violations.',f'Retained {choice} after native development comparison. Registered {len(options)} ordered pruning operations.','backward elimination',metrics='tables/refine_summary.csv')
def prunings(full):
    ops=[('one_round',{'rounds':1}),('one_probe',{'second':False}),('smaller_panel',{'panel_size':2}),('no_feedback',{'feedback':False})]
    if full.rounds==0:ops=ops[1:]
    if full.bank:ops.append(('no_bank',{'bank':False}))
    if full.rule!='keep':ops.append(('no_constraint',{'rule':'keep'}))
    if full.move!='single':ops.append(('single_move',{'move':'single'}))
    if full.init!='greedy':ops.append(('greedy_start',{'init':'greedy'}))
    if full.stop:ops.append(('fixed_depth',{'stop':False}))
    if full.risk!='mean':ops.append(('mean_risk',{'risk':'mean'}))
    if full.fresh!='never':ops.append(('no_refresh',{'fresh':'never'}))
    if full.panel!='common':ops.append(('common_panel',{'panel':'common'}))
    return [(n,d) for n,d in ops if replace(full,**d)!=full]
def prune():
    a=summary('prune');lock=read('locks/prune.json');variants={n:Policy(**v) for n,v in lock['variants'].items()};lookup={v:k for k,v in variants.items()};cur='full';history=[]
    for name,change in lock['options']:
        trial=replace(variants[cur],**change)
        if trial not in lookup:
            alt=cur+'__'+name
            import run3
            stage='prune_step_'+str(len(history))
            write('locks/'+stage+'.json',dict(variants={alt:asdict(trial)}))
            run3.run(stage)
            extra=summary(stage);a=pd.concat([a,extra[extra.method==alt]],ignore_index=True)
            variants[alt]=trial;lookup[trial]=alt
        alt=lookup[trial];frame0=a.set_index(['method','dataset']);x=frame0.loc[alt]-frame0.loc[cur];xf=frame0.loc[alt]-frame0.loc['full']
        ok=all((f.in_mean<=.001+1e-12).all() and (f.out_mean<=.001+1e-12).all() and (f.attain>=-.03000001).all() for f in [x,xf])
        # Time variability alone does not justify removing a feature.
        ok=bool(ok and x.worlds.max()<=1e-10 and (x.worlds.min()<-1e-10 or name in ['no_bank','single_move','mean_risk','no_constraint','no_feedback','common_panel','greedy_start','fixed_depth']))
        history.append(dict(base=cur,trial=alt,operation=name,removed=ok,delta=x.reset_index().to_dict('records')))
        if ok:cur=alt
    table('prune_all',a)
    full=variants['full'];final=variants[cur];control=replace(final,rule='hard' if final.rule!='hard' else 'soft')
    write('locks/freeze.json',dict(chosen=cur,history=history,variants={'P3':asdict(final),'unpruned':asdict(full),'matched_policy':asdict(control)},code={f.name:digest(f) for f in (OUT/'source').glob('*.py')},cohort_hash=digest(OUT/'locks/cohorts.json'),protocol=digest(OUT/'PROTOCOL.md')))
    record('G4','PRUNE','Simpler candidates preserve the registered development tradeoff.',f'Final policy {cur}. Accepted {sum(x["removed"] for x in history)} of {len(history)} removals.','freeze',details=history)
    record('G5','FREEZE','No final labels enter implementation selection.','Policy, sources, references, budgets and outcomes locked before the first confirmation run.','independent confirmation',manifest='locks/freeze.json')
if __name__=='__main__':{'dev':cancellation,'tournament':winner,'combine':combine,'refine':refine,'prune':prune}[sys.argv[1]]()
