from controller import *
import runner_p2
def main():
    assert not list((ROOT/'runs/test').glob('*/metrics.csv'))
    spec=load('locks/pruning.json');known={Config(**v):n for n,v in reversed(list(spec['configs'].items()))}
    df=results('prune');assert df[['dataset','query']].drop_duplicates().shape[0]==8
    stats=summarize(df);full=Config(**spec['configs']['full']);cur=full
    def info(name):return stats[stats.method==name].set_index('dataset')
    records=[];data=[df];extra={}
    def measure(cfg):
        nonlocal stats
        if cfg not in known:
            name='step'+str(len(extra)+1);known[cfg]=name;extra[name]=asdict(cfg)
            suffix='prune_'+name
            runner_p2.methods=lambda phase:({name:cfg},[])
            for r in queries():
                if r['split']=='prune':runner_p2.one(r,11 if r['dataset']=='wiki' else 0,suffix)
            more=results(suffix);data.append(more);stats=pd.concat([stats,summarize(more)])
        return info(known[cfg])
    def attempt(component,cfg,save):
        nonlocal cur
        a=measure(cfg);b=measure(cur);base=info('full')
        keep=close_enough(a,b) and close_enough(a,base) and save(a,b)
        records.append(dict(component=component,before=known[cur],trial=known[cfg],accepted=bool(keep),metrics=a.reset_index().to_dict('records')))
        if keep:cur=cfg
        return keep
    cheaper=lambda a,b:a.worlds.mean()<b.worlds.mean()
    if cur.refresh!='never':attempt('remove gradient refresh',replace(cur,refresh='never'),lambda a,b:True)
    attempt('use only the fitting mean',replace(cur,panel='one'),cheaper)
    while cur.rounds and attempt('remove final search round',replace(cur,rounds=cur.rounds-1),cheaper):pass
    if cur.feedback and cur.rounds:attempt('remove residual correction',replace(cur,feedback=False),lambda a,b:True)
    if cur.alternate_start:attempt('replace signed descent by greedy initialization',replace(cur,alternate_start=False),lambda a,b:True)
    if cur.stop:attempt('remove conditional stopping',replace(cur,stop=False),lambda a,b:a.worlds.mean()<=b.worlds.mean()+1e-10)
    choice=known[cur];assert close_enough(info(choice),info('full'))
    stats.to_csv(ROOT/'tables/pruning.csv',index=False);dump('locks/elimination.json',records)
    opts={'final':asdict(cur),'full':asdict(full),'p_fixed40':asdict(CONFIG['P_fixed40']),'mask_optimizer':asdict(CONFIG['D_mask']),'cost_matched_fixed':asdict(replace(BASE,rounds=cur.rounds,panel=cur.panel))}
    dump('locks/freeze.json',dict(chosen=choice,development_winner=load('locks/combination.json')['winner'],extra_pruning=extra,configs=opts,query_hash=sha(ROOT/'locks/queries.json'),floors=sha(ROOT/'locks/floors.json'),source={f:sha(ROOT/'source'/f) for f in ('search.py','base.py','runner_p2.py')},protocol=sha(ROOT/'PROTOCOL.md'),budgets=list(BUDGETS),ceiling=40))
    state('G3','FREEZE',result=f'Frozen configuration {choice}, {cur}.',dataset='4 separate pruning links per dataset',candidate_pool='3 × 24',criteria='PRUNING_PLAN.md',attempts=records,next='G4 fresh targets')
    (ROOT/'FINAL_PRUNED_ALGORITHM.md').write_text('# Frozen P2 algorithm\n\n'+f'Tournament winner: {load("locks/combination.json")["winner"]}. Full candidate: {spec["chosen"]}. Backward elimination retained {choice}. The final configuration is printed verbatim below. It was locked before confirmation.\n\n```json\n'+json.dumps(asdict(cur),indent=2)+'\n```\n\n[Elimination history](locks/elimination.json) · [Source and cohort hashes](locks/freeze.json)\n')
if __name__=='__main__':main()
