from bench6 import *
def freeze():
    policy=get('locks/final.json')['policy'];initbest=get('locks/combine.json')['initbest']
    methods=dict(P6=policy,A_ordinary=asdict(replace(Policy(**catalog('select')[initbest]),moves='single',calibration='none',refresh='never',exchange_origin='factual')),
                 no_origin=asdict(replace(Policy(**policy),origin='factual')),IG3_exchange=asdict(replace(BASE,origin='ig3')),
                 panel_no_anchor=asdict(replace(Policy(**policy),anchor=False)),one_slope=asdict(replace(Policy(**policy),origin='empty_mean')),
                 slopes_only=asdict(replace(BASE,exchange_origin='empty_panel')),
                 ordinary_cap=asdict(replace(BASE,budget=policy['budget'])))
    methods.update(dict.fromkeys(['P2','P4','ordinary','always_release','ig','gradient','random']))
    put('locks/test.json',dict(methods=methods))
    put('locks/freeze.json',dict(policy=policy,sources={f.name:c.digest(f) for f in [ROOT/'source'/n for n in ['search6.py','common6.py','bench6.py','explainer6.py','final6.py']]},assets={n:c.digest(ROOT/n) for n in ['PROTOCOL.md','locks/test.json','locks/cohorts.json','locks/pools.json','locks/references.json','locks/models.json']},p4=c.read('locks/freeze.json')['source']))
    node('G6','FREEZE','Source, policy, native panels, comparisons, cohorts and statistical procedure locked before G7.', ['locks/freeze.json'])
def costly(job):
    r,sd,d=job;competitors5.OUT=ROOT;competitors5.pools=pools
    competitors5.load_game=lambda r,sd,pool:game(r,sd,len(pool['cols']),pool)
    competitors5.buildcost=lambda ds,q:0.
    competitors5.one((r,sd,d))
def cost():
    init();assert (ROOT/'locks/freeze.json').exists()
    jobs=[(next(r for r in get('locks/cohorts.json') if r['dataset']==ds and r['split']=='test'),11 if ds=='wiki' else 0,d) for ds in DS for d in [576,1152]]
    with ProcessPoolExecutor(4) as ex:list(ex.map(costly,jobs))
if __name__=='__main__':{'freeze':freeze,'cost':cost}[sys.argv[1]]()
