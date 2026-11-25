from search import *
def results(phase):
    return pd.concat([pd.read_csv(p) for p in sorted((ROOT/'runs'/phase).glob('*/metrics.csv'))],ignore_index=True)
def summarize(df):
    return df.groupby(['method','dataset']).agg(out=('out_mean','mean'),inside=('in_worst','mean'),feas=('feasible','mean'),worlds=('selection_worlds','mean'),maxworlds=('selection_worlds','max'),seconds=('seconds','mean')).reset_index()
MARGIN={'wiki':.001,'reddit':.003}
def admissible(s,reference):
    b=s[s.method==reference].set_index('dataset')
    rows=[]
    for m,g in s.groupby('method'):
        g=g.set_index('dataset');ok=((g.feas>=b.feas-.1000001)&(g.inside<=b.inside+pd.Series(MARGIN))&(g.maxworlds<=40)).all()
        rows.append(dict(method=m,eligible=bool(ok),relative_unseen=(g.out/b.out).mean(),mean_worlds=g.worlds.mean(),latency=g.seconds.mean()))
    return pd.DataFrame(rows)
def best(t):
    ok=t[t.eligible];v=ok.relative_unseen.min()
    return ok[ok.relative_unseen<=1.02*v].sort_values(['mean_worlds','latency']).iloc[0].method
def tournament():
    d=pd.concat([results('dev'),results('refine')]);s=summarize(d);scores=admissible(s,'project_p');winner=best(scores)
    scores.to_csv(ROOT/'tables/tournament.csv',index=False);s.to_csv(ROOT/'tables/development.csv',index=False)
    configs={**CONFIG,'B_challenger':replace(BASE,challenger=True),'project_p':BASE}
    w=configs[winner];opts={'starting':w,'stop_alone':replace(BASE,stop=True),'refresh_alone':replace(BASE,refresh='conditional'),'plus_stop':replace(w,stop=True),'plus_refresh':replace(w,refresh='conditional'),'plus_both':replace(w,stop=True,refresh='conditional')}
    dump('locks/combination.json',dict(winner=winner,configs={k:asdict(v) for k,v in opts.items()},order=['stop','conditional refresh'],criterion='Stop retained at acceptable quality and saved calls; refresh retained only with >2% unseen gain and acceptable inside/floor relative to previous accepted combination.'))
    for a in 'ABCDEF':
        g=s[s.method.str.startswith(a+'_')]
        state(a,'REFINE' if a=='B' else 'BRANCH',hypothesis={'A':'Constrain factual-class removal','B':'Use historical replacement diversity','C':'Spend probes adaptively','D':'Continuous optimization finds discrete sets','E':'Joint exchanges capture nonadditivity','F':'Cache/batch/stop saves replay'}[a],version='development '+(', '.join(g.method.unique())),dataset='5 Wikipedia and 5 Reddit links',candidates='3 × 24 original coordinates',k=list(BUDGETS),references='25 fit patterns; 3 common score references; 8 disjoint evaluation patterns',objective='Registered common retention and floor plus value-disjoint error',model_calls='tables/development.csv',runtime='tables/development.csv',numerical='per-context qualification.json',result=g.round(7).to_dict('records'),revision=int(a=='B'),diagnosis={'A':'Higher suppression often costs retention','B':'Global proxy sacrifices common-panel fidelity; near-tied challenger tested','C':'Refresh adds a backward computation','D':'Continuous mask incurs multiple gradients and rounding','E':'Exact interaction census and additive pair proposals compared','F':'Stopping saves calls on already small residuals'}[a],next='G1')
    state('G1','COMBINE',result=winner+' selected by registered feasibility and cost rule.',dataset='dev',algorithms='tables/tournament.csv',next='G2')
def close_enough(a,b,check_out=True):
    m=pd.Series(MARGIN).reindex(a.index);return bool(((a.inside-b.inside<=m)&(a.feas>=b.feas-.1000001)&((a.out-b.out<=m) if check_out else True)).all())
def combination():
    s=summarize(results('combine'));s.to_csv(ROOT/'tables/combination.csv',index=False)
    z=lambda n:s[s.method==n].set_index('dataset');opts=load('locks/combination.json')['configs']
    cur='starting';dec=[]
    use_stop=close_enough(z('plus_stop'),z(cur)) and z('plus_stop').worlds.mean()<z(cur).worlds.mean()
    if use_stop:cur='plus_stop'
    dec.append(dict(component='stop',accepted=bool(use_stop)))
    nxt='plus_both' if use_stop else 'plus_refresh'
    use_refresh=close_enough(z(nxt),z(cur),False) and (z(nxt).out/z(cur).out).mean()<.98
    if use_refresh:cur=nxt
    dec.append(dict(component='conditional refresh',accepted=bool(use_refresh)))
    full=Config(**opts[cur]);opts={'full':full,'no_feedback':replace(full,feedback=False),'no_alternate':replace(full,alternate_start=False),'no_stop':replace(full,stop=False),'no_refresh':replace(full,refresh='never'),'common_worst':replace(full,loss='worst'),'panel_one':replace(full,panel='one'),'panel_five':replace(full,panel='five'),'one_round':replace(full,rounds=1),'two_round':replace(full,rounds=2),'three_round':replace(full,rounds=3),'use_stop':replace(full,stop=True),'one_no_feedback':replace(full,rounds=1,feedback=False),'one_simple':replace(full,rounds=1,feedback=False,alternate_start=False),'initial_only':replace(full,rounds=0)}
    dump('locks/pruning.json',dict(chosen=cur,components=dec,configs={k:asdict(v) for k,v in opts.items()},criteria='backward elimination in PRUNING_PLAN.md'))
    state('G2','PRUNE',result=cur+' on separate combination targets. '+str(dec),next='G3',runtime='tables/combination.csv')
if __name__=='__main__':globals()[sys.argv[1]]()
