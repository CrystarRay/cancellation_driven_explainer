"""Independent raw-algebra, selection and provenance audit (no channel imports)."""
from pathlib import Path
import hashlib
import json
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_channels'

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()

def load(path):
    return json.loads(path.read_text())

def rate(values):
    if not values:
        return {'mean':None,'bootstrap_95_interval':None,'context_count':0}
    a=np.asarray(values,dtype=float)
    rng=np.random.default_rng(20261015)
    draws=rng.integers(0,len(a),size=(10000,len(a)))
    ci=np.percentile(a[draws].mean(1),[2.5,97.5]).tolist()
    return {'mean':float(a.mean()),'bootstrap_95_interval':ci,'context_count':len(a)}

def verify_record(c,eligible):
    d0,dp,dc,da=(c[x] for x in ('d0','dp','dc','da'))
    ep,ec,ea=dp-d0,dc-d0,da-d0
    rg=max(abs(ep),abs(ec))-abs(ea)
    tg=max(abs(dp),abs(dc))-abs(da)
    j=ea-ep-ec
    meaningful=ep*ec<0 and min(abs(ep),abs(ec))>=.01
    qualified=bool(eligible and meaningful and rg>=.01 and tg>=.01)
    for key,value in dict(ep=ep,ec=ec,ea=ea,recursive_gain=rg,total_gain=tg,interaction=j).items():
        assert abs(c[key]-value)<1e-12,(key,c[key],value)
    assert c['eligible']==eligible
    assert c['qualified']==qualified
    assert c['opposed_meaningful']==meaningful
    assert c['approximately_additive']==(abs(j)<=.25*(abs(ep)+abs(ec)))


def main():
    locked=load(RESULTS/'tgat_cancellation_channels_lock.json')
    analysis=load(RESULTS/'tgat_cancellation_channels_analysis.json')
    assert analysis['lock_sha256']==digest(RESULTS/'tgat_cancellation_channels_lock.json')
    assert locked['protocol_sha256']==digest(BASE/'PREREG_TGAT_CANCELLATION_CHANNELS.md')
    audit={'status':'PASS','datasets':{},'script_sha256':digest(__file__)}
    for dataset in ('wikipedia','reddit'):
        p=RESULTS/f'{dataset}_cancellation_channels_plans.json'
        plans=load(p)
        assert digest(p)==locked['plans_sha256'][dataset]
        for relative,sha in plans['provenance'].items():
            assert digest(ROOT/relative)==sha,relative
        with tarfile.open(str(p)+'.sources.tar.gz') as archive:
            archive_files=0
            for relative,sha in plans['provenance'].items():
                if Path(relative).suffix not in ('.csv','.npy','.pth'):
                    assert hashlib.sha256(archive.extractfile(relative).read()).hexdigest()==sha,relative
                    archive_files+=1
        # Check ALL explicitly declared source/asset hashes of the preceding study.
        for filename in (f'{dataset}_exact_cancellation_plans.json',f'{dataset}_cancellation_condition_features.json'):
            for relative,sha in load(RESULTS/filename)['provenance'].items():
                assert digest(ROOT/relative)==sha,relative
        selection=load(RESULTS/f'{dataset}_cancellation_channels_selection.json')
        exclusions_c,exclusions_t=set(selection['excluded_contexts']),set(selection['excluded_targets'])
        for relative,sha in selection['previous_selection_hashes'].items():
            assert digest(ROOT/relative)==sha
            old=load(ROOT/relative)
            assert set(old.get('excluded_contexts',[]))<=exclusions_c
            assert set(old.get('excluded_targets',[]))<=exclusions_t
            for key in ('selected','cases','development','holdout','probes'):
                for row in old.get(key,[]):
                    probe=row.get('probe',row)
                    target=probe.get('target',{}).get('event_id',probe.get('target_event_id'))
                    if 'context_node' in probe and target is not None:
                        assert probe['context_node'] in exclusions_c and target in exclusions_t
        selected=selection['probes']
        assert len(selected)==100
        assert len({p['context_node'] for p in selected})==100
        assert all(p['context_node'] not in exclusions_c and p['target']['event_id'] not in exclusions_t for p in selected)
        assert [p['probe'] for p in plans['replication']]==selected
        # Independently reconstruct the complete original selector and priority/exclusion order.
        from sampling_cliff.history_prediction import _load
        from sampling_cliff.selection import select_boundary_probes
        config,data,frozen=_load(dataset)
        all_probes,_=select_boundary_probes(data.events,frozen.neighbor_finder,dataset=dataset,
            seed=int(config['seed']),test_start_ratio=.85,target_count=len(data.events),k=10)
        expected=[p.to_dict() for p in all_probes if p.context_node not in exclusions_c and p.target.event_id not in exclusions_t][:100]
        assert selected==expected
        old_plans=load(RESULTS/f'{dataset}_cancellation_condition_features.json')
        old_out=load(RESULTS/f'{dataset}_cancellation_condition_outcomes.json')
        assert plans['development']==old_plans['cases']
        dataset_record={'source_archive_files':archive_files,'excluded_contexts':len(exclusions_c),
                        'excluded_targets':len(exclusions_t),'splits':{}}
        for split in ('development','replication'):
            path=RESULTS/f'{dataset}_cancellation_channels_{split}_outcomes.json'
            out=load(path)
            smoke=load(RESULTS/f'{dataset}_cancellation_channels_{split}_smoke2.json')
            assert len(out['cases'])==100 and smoke['cases']==out['cases'][:2]
            assert out['lock_sha256']==analysis['lock_sha256']
            assert path.stat().st_mtime >= (RESULTS/'tgat_cancellation_channels_lock.json').stat().st_mtime
            records=0
            for index,(plan,case) in enumerate(zip(plans[split],out['cases'])):
                assert case['target_event_id']==plan['probe']['target']['event_id']
                assert sorted(case['contexts']['old'],key=int)==list(map(str,plan['panel']))
                retained=set(np.asarray(plan['windows'][0]).ravel())&set(np.asarray(plan['windows'][1]).ravel())
                retained-={0,plan['probe']['retimed_event_id'],plan['probe']['displaced_event_id']}
                for event in plan['panel']:
                    feature=plan['events'][str(event)]
                    stable=[p for p in feature['paths'] if p['group']%2==0 or p['root_event_id'] in retained]
                    expected_focal=min(stable,key=lambda p:(-p['delta_norm'],p['group'],p['row']))['name'] if stable else None
                    assert feature['focal_name']==expected_focal
                for context in ('old','new'):
                    for key,row in case['contexts'][context].items():
                        feature=plan['events'][key]
                        paths=feature['paths'] if context=='old' else feature['new_paths']
                        eligible=len(paths)>=2 and any(p['name']==feature['focal_name'] for p in paths)
                        assert row['eligible']==eligible
                        assert row['path_count']==len(paths) and row['focal_name']==feature['focal_name']
                        assert row['root_paths']==sum(p['group']%2==0 for p in paths)
                        assert row['neighbor_paths']==sum(p['group']%2==1 for p in paths)
                        for bits,cell in row['cells'].items():
                            verify_record(cell,eligible);records+=1
                            assert cell['d0']==row['cells']['0']['d0']
                        assert max(abs(row['cells']['0'][x]) for x in ('ep','ec','ea'))<1e-5
                        if split=='development':
                            prior=old_out['cases'][index]['contexts'][context][key]['physical']
                            for name in ('dp','dc','da','d0','ep','ec','ea'):
                                assert abs(prior[name]-row['cells']['7'][name])<1e-5
                            assert prior['qualified']==row['cells']['7']['qualified']
                        # Invert stored factorial terms independently.
                        for bits in range(8):
                            reconstructed=row['cells']['0']['ea']+sum(v for k,v in row['factorial_ea'].items() if int(k)&bits==int(k))
                            assert abs(reconstructed-row['cells'][str(bits)]['ea'])<1e-10
                for key,value in case['maximum_errors'].items():
                    assert value <= (1e-6 if key=='unmasked_identity' else 1e-5)
            for context in ('old','new'):
                summary=analysis['datasets'][dataset][split][context]
                for arm,bits in dict(full=7,fixed_attention=6,attention_only=1,value_only=2,root_only=4,
                                     attention_value=3,attention_root=5,direct_only=0).items():
                    rates,ret,opp=[],[],[]
                    total,queries,eligible,retained_events=0,0,0,0
                    for c in out['cases']:
                        rows=[r for r in c['contexts'][context].values() if r['eligible']]
                        positives=[r for r in rows if r['cells']['7']['qualified']]
                        labels=[r['cells'][str(bits)]['qualified'] for r in rows]
                        if rows:
                            rates.append(np.mean(labels))
                            opp.append(np.mean([r['cells'][str(bits)]['opposed_meaningful'] for r in rows]))
                        if positives:
                            ret.append(np.mean([r['cells'][str(bits)]['qualified'] for r in positives]))
                        total+=sum(labels);queries+=int(any(labels));eligible+=len(rows)
                        retained_events+=sum(r['cells'][str(bits)]['qualified'] for r in positives)
                    stored=summary['arms'][arm]
                    assert stored['qualified_events']==total and stored['qualified_queries']==queries
                    assert stored['eligible_events']==eligible and stored['retained_full_positive_events']==retained_events
                    assert stored['existence_gate']==(queries>=10)
                    for key,values in dict(rate=rates,retention=ret,meaningful_opposition_rate=opp).items():
                        actual=rate(values)
                        assert actual['context_count']==stored[key]['context_count']
                        if values:
                            assert abs(actual['mean']-stored[key]['mean'])<1e-12
                            np.testing.assert_allclose(actual['bootstrap_95_interval'],stored[key]['bootstrap_95_interval'],atol=1e-12,rtol=0)
                    if bits==0: assert total==0
                pair=[]
                for c in out['cases']:
                    rows=[r for r in c['contexts'][context].values() if r['eligible'] and r['cells']['7']['qualified']]
                    if rows:pair.append(np.mean([int(r['cells']['6']['qualified'])-int(r['cells']['1']['qualified']) for r in rows]))
                assert rate(pair)==summary['fixed_attention_minus_attention_only_retention']
                retention=summary['arms']['fixed_attention']['retention']
                substantial=bool(len(pair)>=30 and retention['mean'] is not None and retention['mean']>=.5 and retention['bootstrap_95_interval'][0]>.3)
                assert summary['substantial_fixed_attention_retention_gate']==substantial
                for arm in summary['arms']:
                    bits=str(summary['arms'][arm]['bits'])
                    events,queries=0,0
                    for c in out['cases']:
                        n=0
                        for key,r in c['contexts']['old'].items():
                            a,b=r['cells'][bits],c['contexts']['new'][key]['cells'][bits]
                            n+=int(a['qualified']!=b['qualified'] and abs(a['recursive_gain']-b['recursive_gain'])>=.01)
                        queries+=int(n>0);events+=n
                    assert summary['sampling_modulation'][arm]==dict(queries=queries,events=events)
            dataset_record['splits'][split]={'algebra_records_checked':records,'outcomes_sha256':digest(path),'smoke_exact_repeat':True}
        del frozen,data
        audit['datasets'][dataset]=dataset_record
    for arm,gate in analysis['replicated_existence_gates'].items():
        assert gate==all(analysis['datasets'][d][s]['old']['arms'][arm]['existence_gate'] for d in ('wikipedia','reddit') for s in ('development','replication'))
    assert analysis['replicated_substantial_fixed_attention_retention']==all(analysis['datasets'][d][s]['old']['substantial_fixed_attention_retention_gate'] for d in ('wikipedia','reddit') for s in ('development','replication'))
    audit['analysis_sha256']=digest(RESULTS/'tgat_cancellation_channels_analysis.json')
    (RESULTS/'tgat_cancellation_channels_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))

if __name__=='__main__':main()
