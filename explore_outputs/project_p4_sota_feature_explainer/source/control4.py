from runner4 import *
def frame(phase):
    files=sorted((OUT/'runs'/phase).glob('*/metrics.csv'));assert len(files)==len(get_jobs(phase)),(phase,len(files),len(get_jobs(phase)))
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
COLS=['panel','worst','unseen','tail','suppression','minimum','absolute','worlds','backwards','warm_s','total_s','select_s','rss_kib']
def summarize(phase):
    d=frame(phase);z=d[d.d!=8].groupby(['dataset','method'])[COLS].mean().reset_index();table(phase+'_summary.csv',z)
    if (d.d==8).any():table(phase+'_regret.csv',d[d.d==8].groupby(['dataset','method'])[['regret','worlds','backwards','panel','unseen']].mean().reset_index())
    return z
def development():
    z=summarize('dev')
    for key in 'ABCDEF':
        filter=z.method.str.startswith(key+'_') if key!='F' else z.method.str.startswith('wrap_')|z.method.isin(RANKS+['owen_panel'])
        node(key,'ADVANCE','Does the family improve historical subset selection?',f'{z[filter].method.nunique()} competing variants measured on fresh development games.','selection tournament',evidence=z[filter].to_dict('records'))
def selection():
    z=summarize('select').set_index(['method','dataset']);d=frame('select');d=d[d.d==72];candidates=[]
    for m,cfg in TRIALS.items():
        t=d[d.method==m]
        if t.worlds.max()>32 or t.backwards.max()>4:continue
        v=z.loc[m]-z.loc['control']
        if v.unseen.max()<=.002+1e-12:candidates.append((z.loc[m].panel.mean(),z.loc[m].worlds.mean(),z.loc[m].warm_s.mean(),m))
    candidates.sort();winner=candidates[0][-1];cfg=TRIALS[winner];opts=[('D_bank','start','unseen'),('A_double','move','panel'),('B_current','refresh','panel'),('E_stop','stop','worlds')]
    choice=None
    for name,field,metric in opts:
        if cfg.start in ['mask','prox','mask2'] or getattr(cfg,field)==getattr(TRIALS[name],field):continue
        if z.loc[name][metric].mean()<z.loc['control'][metric].mean():
            choice=(name,field);break
    vs={'incumbent':cfg}
    if choice:
        c,f=choice;vs.update(component=TRIALS[c],combined=replace(cfg,**{f:getattr(TRIALS[c],f)}))
    save('locks/combine.json',dict(winner=winner,alternative=candidates[1][-1] if len(candidates)>1 else 'control',component=choice,configs={n:asdict(v) for n,v in vs.items()},ranking=candidates))
    node('G2','COMBINE','Compare new alternatives with matched feature and replay budgets.',f'{winner} selected under the registered panel and unseen guardrails. Complement {choice}.','component trials',table='tables/select_summary.csv')
def passes(z,a,b):
    v=z.loc[b]-z.loc[a]
    return v.panel.mean()<-1e-10 and v.unseen.max()<=.002
def combination():
    z=summarize('combine').set_index(['method','dataset']);lock=read('locks/combine.json');name='combined' if 'combined' in lock['configs'] and passes(z,'incumbent','combined') else 'incumbent'
    cfg=Config(**lock['configs'][name]);gap=(z.loc[name].unseen-z.loc[name].panel).mean()
    # Refine the incumbent's start towards fitting-bank stability while preserving a native panel anchor.
    alt=replace(cfg,start='robust' if cfg.start!='robust' else 'bank')
    save('locks/refine.json',dict(accepted=name,configs={'base':asdict(cfg),'repair':asdict(alt)},observed_gap=gap))
    node('G3.combine','REFINE','Complementary gains survive integration.',f'Retained {name}. Mean unseen-minus-panel discrepancy {gap:.5f}; test a fitting-variation start.','targeted revision')
def refinement():
    z=summarize('refine').set_index(['method','dataset']);l=read('locks/refine.json');name='repair' if passes(z,'base','repair') else 'base';cfg=Config(**l['configs'][name])
    ops=[]
    if cfg.rounds>0:ops += [('shorter',{'rounds':cfg.rounds-1})]
    if cfg.probes>1:ops += [('one_probe',{'probes':1})]
    if cfg.move!='single':ops += [('single',{'move':'single'})]
    if cfg.refresh!='never':ops += [('no_refresh',{'refresh':'never'})]
    if cfg.refs>1:ops += [('two_refs',{'refs':cfg.refs-1})]
    if cfg.start!='linear':ops += [('simple_start',{'start':'linear'})]
    if cfg.calibrate:ops += [('no_anchor',{'calibrate':False})]
    if cfg.target:ops += [('no_empty_replay',{'target':False})]
    if cfg.stop:ops += [('no_stopping',{'stop':False})]
    if cfg.panel!='common':ops += [('common_donors',{'panel':'common'})]
    if cfg.risk!='mean':ops += [('mean_loss',{'risk':'mean'})]
    vs={'full':asdict(cfg),**{n:asdict(replace(cfg,**kw)) for n,kw in ops}}
    save('locks/prune.json',dict(choice=name,operations=ops,configs=vs))
    node('G3','PRUNE','A stability-oriented start improves search with no extra world.',f'Retained {name}. Registered {len(ops)} backward-elimination candidates.','pruning',table='tables/refine_summary.csv')
def paired(d,a,b,ds,metric):
    z=d[(d.dataset==ds)&d.method.isin([a,b])].groupby(['query','method'])[metric].mean().unstack().dropna()
    v=z[b]-z[a];rng=np.random.default_rng(4987);bs=rng.choice(v,(8192,len(v))).mean(1)
    return dict(mean=float(v.mean()),upper=float(np.quantile(bs,.95)),lo=float(np.quantile(bs,.025)),hi=float(np.quantile(bs,.975)),n=len(v))
def pruning():
    lock=read('locks/prune.json');cfgs={n:Config(**v) for n,v in lock['configs'].items()};d=frame('prune');summarize('prune');current='full';cache={v:k for k,v in cfgs.items()};trail=[]
    for j,(name,kw) in enumerate(lock['operations']):
        trial=replace(cfgs[current],**kw)
        if trial not in cache:
            stage='prune_more'+str(j);tag=current+'_'+name;save('locks/'+stage+'.json',dict(configs={tag:asdict(trial)}));run(stage)
            extra=frame(stage);d=pd.concat([d,extra[extra.method==tag]],ignore_index=True);cfgs[tag]=trial;cache[trial]=tag
        tag=cache[trial];ok=True;tests=[]
        for base in dict.fromkeys([current,'full']):
            for ds in ['wiki','reddit']:
                for m,tol in [('panel',.001),('unseen',.002),('worlds',0),('backwards',0)]:
                    diff=paired(d,base,tag,ds,m);ok=ok and (diff['upper']<=tol+1e-12 if m in ['panel','unseen'] else diff['mean']<=1e-12);tests.append(dict(ds=ds,metric=m,baseline=base,**diff))
        trail.append(dict(component=name,previous=current,candidate=tag,removed=bool(ok),comparisons=tests))
        if ok:current=tag
    table('prune_all.csv',d);cfg=cfgs[current];control=replace(cfg,move='single',start='linear',calibrate=True)
    # Alternative at equal structural cost when the retained policy already is ordinary single exchange.
    peer=control if cfg!=control else replace(cfg,calibrate=False)
    vs={'P4':cfg,'unpruned':cfgs['full'],'matched':peer,'runner_up':TRIALS[read('locks/combine.json')['alternative']]}
    save('locks/freeze.json',dict(configs={n:asdict(v) for n,v in vs.items()},choice=current,removals=trail,source={f.name:digest(f) for f in (OUT/'source').glob('*.py')},protocol=digest(OUT/'PROTOCOL.md'),cohorts=digest(OUT/'COHORT_MANIFEST.json'),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    node('G4','PRUNE','Remove parts preserving quality on both datasets.',f'{sum(r["removed"] for r in trail)} of {len(trail)} removal operations accepted. Final configuration {current}.','freeze',results=trail)
    node('G5','FREEZE','Confirmation remains separate.','Locked sources, policy, reference handling, evaluation and baseline definitions before final execution.','independent confirmation',file='locks/freeze.json')
if __name__=='__main__':{'dev':development,'select':selection,'combine':combination,'refine':refinement,'prune':pruning}[sys.argv[1]]()
