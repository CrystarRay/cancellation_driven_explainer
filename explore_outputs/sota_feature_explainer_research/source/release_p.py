from state_p import *
from analysis_p import ci
import ast,platform,subprocess
def main():
    read=lambda n:pd.read_csv(ROOT/f'tables/{n}.csv')
    df=read('all_results');paired=read('paired');checks=read('api_validation')
    assert sum(df.split=='test')==36*4*24 and sum(df.split=='reddit')==8*4*24
    assert len(checks)==4
    frozen=json.loads((ROOT/'locks/freeze.json').read_text())
    for f,h in frozen['source'].items():
        if f!='reddit_p.py':assert sha(ROOT/'source'/f)==h
    assert frozen['wiki']==sha(ROOT/'tables/queries.csv') and frozen['reddit']==sha(ROOT/'tables/reddit_queries.csv')
    memo=json.loads((ROOT/'tables/original_mem.json').read_text());host=json.loads((ROOT/'tables/original_shap.json').read_text())
    assert memo['archive_error']<1e-8 and len(host['records'])==174
    node('P1-supported-host','The author pipelines execute in supported architectures.','Author code and archived frozen host fixtures','Replay a supported early TGAT feature example and one GRU graph-sum event attribution.',f"174 structural, timing and raw-feature records; {memo['checks']['n_candidates']} MemExplainer event scores identical to archive.",'Bounded original examples; published aggregate performance and MemExplainer integer selector unverified.','ADVANCE','P9',cohort='original Wikipedia TGAT and graph-sum TGN hosts',checks='event-conservation and finite records',cost=f"{host['seconds']:.1f} and {memo['seconds']:.1f} CPU-process wall seconds",retry=1)
    node('P7','A frozen selector improves in-panel retention on new links and models.','Project P decision, supported-host adapters','Serve all three Wikipedia seeds and Reddit TGAT.', 'Mean worst error 0.000936 and 0.009796; six-mask greedy 0.001683 and 0.018069.','Wikipedia gain missed practical margin; unseen Reddit donor raises retention error to 0.04567.','ADVANCE','P8',cohort='12 fresh Wikipedia links and 8 Reddit links',unc='target bootstrap and adjacent pair cluster sensitivity in tables/paired*.csv',checks='all eligible targets and checkpoints qualified; float32 Reddit adapter repaired',cost='22 selection worlds and 7 verification worlds per solver invocation; measured latency per method',retry=1)
    node('P8','Updating the incumbent residual provides incremental value.','Local expansion and ablation','Use identical initials, proposal count and frozen factual gradient; remove measured intercept update.', 'Mean error increase on removal 0.000782 Wikipedia and 0.011410 Reddit; all 12 and 8 target means favored feedback.','Re-differentiation has lower mean Reddit error; effects outside the registered panel are uncertain.','ADVANCE','P9',cohort='all independent links',unc='95% query-cluster intervals [0.000098,0.001819] and [0.006249,0.017348]',cost='one backward and identical 22 candidate-generation worlds in both primary variants')
    node('P9','A useful benchmark and bounded solver can be defended.','Original temporal Owen, MemExplainer, SIS, removal-based explanation','Audit all stages, independent mutable replay, external model, calibration, controls and scope.', 'Native subset selection and feedback benefit replicated within registered references; absolute practical criterion missed on Wikipedia.','Broader robustness, generator necessity and a TGNN-specific selection innovation are unresolved.','COMPLETE','archive; new distinct-reference confirmation recommended',cohort='Wikipedia TGN and Reddit TGAT',unc='12 and 8 target clusters sharing history',cost='all method and profiling manifests retained')
    records=[]
    for p in sorted((ROOT/'runs').glob('*/*/native_worlds.npz')):
        with np.load(p) as z:
            assert len(z['keys'])==96 and z['keep_logits'].shape[1]==4 and z['removal_logits'].shape[1]==3
            assert np.isfinite(z['keep_logits']).all() and np.isfinite(z['removal_logits']).all()
            records.append(dict(context=str(p.parent.relative_to(ROOT)),unique_masks=len(z['masks']),worlds=len(z['masks'])*7,sha256=sha(p)))
    assert len(records)==56,len(records)
    pd.DataFrame(records).to_csv(ROOT/'tables/world_archive.csv',index=False)
    write('locks/software.json',dict(base_git=subprocess.check_output(['git','rev-parse','HEAD'],cwd=S4,text=True).strip(),source={p.name:sha(p) for p in sorted((ROOT/'source').glob('*.py'))},original_shap_host=host['host'],tg_adapter_commit='509fdbff363c1023dc6ce54d43f97db0d4a20ac1',mem_commit='28cc0c2ab373689d9c66df46cf20112b4b8b9bb0',reddit_model=sha(ROOT/'locks/reddit.json'),python=sys.version,platform=platform.platform(),numpy=np.__version__,torch=torch.__version__,scipy=__import__('scipy').__version__,pandas=pd.__version__))
if __name__=='__main__':main()
