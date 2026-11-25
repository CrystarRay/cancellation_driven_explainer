from base import *
import platform,subprocess
def release():
    prior=json.loads((P/'locks/runtime_manifest.json').read_text())
    ck={}
    for s in (11,29,47):
        net,entry=native.net_record(s);h=sha(entry['path']);assert h==prior['weights'][str(s)]['sha256'] and all(not p.requires_grad for p in net.parameters())
        ck[str(s)]={'path':entry['path'],'sha256':h,'precision':entry['precision'],'step':entry['step']}
    rr=load(P/'locks/reddit.json');weight=MODEL/'checkpoints/tgat_reddit_best.pth';assert sha(weight)==rr['model']
    dump('locks/models.json',dict(wikipedia=ck,reddit=dict(path=str(weight),sha256=rr['model'],native_precision='float32',source_commit='8793d95bacd39881ca66ca45cdea90b1c272968f',dataset_hashes=rr),main_repo_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),shared_cache='scalable_joint_feature_h1/contexts',host=platform.platform(),python=sys.version,torch=torch.__version__,numpy=np.__version__))
    s=pd.read_csv(ROOT/'tables/test_summary.csv');rows=s[s.method=='final'].to_dict('records')
    checked=pd.concat([pd.read_csv(p) for p in (ROOT/'tables').glob('live_*.csv')])
    state('G4','ADVANCE',hypothesis='Frozen selection improves balanced or reference-transfer fidelity.',version=load('locks/freeze.json')['chosen'],dataset='18 Wikipedia links × 3 seeds; 14 Reddit links',candidates='three events × 24 columns',k=list(BUDGETS),reference='3 shared in-panel, 8 value-disjoint unseen',objective='primary balanced and secondary transfer criteria',result=rows,uncertainty='tables/paired_intervals.csv; tables/matched_intervals.csv',numerical={'mutable_keep_max_error':checked.keep_error.max(),'mutable_remove_max_error':checked.remove_error.max()},diagnosis='Reddit unseen advantage; Wikipedia missed registered margins. No confirmation-driven revision.',revision=0,next='G5')
    state('G5','COMPLETE',result='Verified historical explanations and a Reddit-specific external-reference benefit; no shared primary win.',version='locks/freeze.json',dataset='both frozen model families',model_calls='tables/test_summary.csv',runtime='tables/throughput_{wiki,reddit}.csv',numerics='source/check.py',next='archived class-project release')
    ledger=load('RESEARCH_STATE.json')
    for key,entry in ledger.items():
        entry.setdefault('hypothesis',{'G0':'The original solver and native histories reproduce.','G1':'At least one complete development variant satisfies the prespecified screen.','G2':'Stopping and conditional slopes are complementary to the tournament winner.','G3':'A simpler operating point can preserve measured fidelity and floor attainment.','G5':'The confirmed evidence supports a scoped class-project contribution.'}.get(key,'See registered design.'))
        entry.setdefault('version',entry.get('chosen',key))
        entry.setdefault('dataset','Both frozen temporal graphs, cohorts in locks/queries.json')
        entry.setdefault('candidate_pool','Three chronological donors, 24 raw coordinates per donor')
        entry.setdefault('feature_budget',list(BUDGETS))
        entry.setdefault('reference_panel','Common three fitting references and eight value-distinct assessment patterns')
        entry.setdefault('objective','Worst-panel retention, observed suppression floor, unseen mean and end-to-end cost')
        entry.setdefault('model_calls','tables/pilot_cost.csv' if key=='G0' else 'tables/all_metrics.csv')
        entry.setdefault('runtime','tables/all_metrics.csv')
        entry.setdefault('numerical_checks','tables/numerics.csv and tables/live_{wiki,reddit}.csv')
        entry.setdefault('failure_diagnosis',entry.get('diagnosis','See branch, tournament and pruning decisions; no excluded failed target.'))
        entry.setdefault('revision_attempt',entry.get('revision',0))
    dump('RESEARCH_STATE.json',ledger)
    # Keep the human tree readable; the JSON controller retains every measurement.
    (ROOT/'RESEARCH_TREE.md').write_text("""# Research tree and decisions

| Node | Decision | Evidence and next step |
|---|---|---|
| G0 | Advance | Reproduced Project P and qualified native gradients. Registered new cohorts, reference partitions and floors. |
| A | Branch | Better suppression and worse retention prompted separate reporting. |
| B | Refine | Restricted a poor global tail proxy to a near-tied second proposal; average-reference exchange led the tournament. |
| C | Branch; test component at G2 | Conditional refresh improved in-panel performance with extra derivatives. |
| D | Branch | Tested projected masks and one discrete refinement. Both lost the development selection. |
| E | Branch | Exact pairs fell below the materiality gate. Double exchanges were tested; no interaction fit was authorized. |
| F | Branch; test component at G2 | Native batching passed parity; early stopping offered a small call saving. |
| G1 | Combine | B_average selected by the registered cross-dataset feasibility and quality rule. |
| G2 | Prune | Added stopping, then conditional refresh on separate links. |
| G3 | Freeze | None of six removals preserved the registered tolerances and cost conditions. Full candidate retained. |
| G4 | Advance | 68 held-out model/query contexts evaluated. Reddit reference transfer improved; no primary balanced win. |
| G5 | Complete | Callable, raw evidence, controls, figures, reproducibility and limitations released. |

[Full machine-readable decisions](RESEARCH_STATE.json) · [Immutable algorithm lock](locks/freeze.json) · [Pruning decisions](locks/elimination.json)
""")
    meta=[]
    for p in sorted((ROOT/'runs').glob('*/*/metrics.csv')):
        meta.append(dict(context=str(p.parent.relative_to(ROOT)),scores=sha(p.parent/'attributions.npz'),native=sha(p.parent/'native.npz'),selections=sha(p.parent/'selections.json'),metrics=sha(p)))
    pd.DataFrame(meta).to_csv(ROOT/'tables/archive.csv',index=False)
    dump('locks/software.json',dict(source={p.name:sha(p) for p in (ROOT/'source').glob('*.py')},freeze_sha256=sha(ROOT/'locks/freeze.json'),workload='one agent, CPU process parallelism, one BLAS thread per worker'))
if __name__=='__main__':release()
