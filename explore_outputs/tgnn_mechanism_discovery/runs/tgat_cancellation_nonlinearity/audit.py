"""Independent audit of all raw finite differences, labels, CIs and provenance."""
from pathlib import Path
import hashlib
import json
import tarfile

import numpy as np

ROOT=Path(__file__).resolve().parents[4]
BASE=ROOT/'explore_outputs/tgnn_mechanism_discovery'
RESULTS=BASE/'results'
RUN=BASE/'runs/tgat_cancellation_nonlinearity'
ARMS={'native':0,'freeze_ln':1,'freeze_merger_relu':2,'freeze_decoder_relu':4,
      'freeze_ln_merger':3,'freeze_ln_decoder':5,'freeze_both_relus':6,'freeze_all':7}
MODES={'dynamic_attention':7,'fixed_attention':6}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def load(path):return json.loads(path.read_text())

def rate(values):
    if not values:return {'mean':None,'bootstrap_95_interval':None,'context_count':0}
    a=np.asarray(values,dtype=float);rng=np.random.default_rng(20261015)
    ci=np.percentile(a[rng.integers(0,len(a),(10000,len(a)))].mean(1),[2.5,97.5]).tolist()
    return {'mean':float(a.mean()),'bootstrap_95_interval':ci,'context_count':len(a)}

def same(a,b):return bool(b['qualified'] and a['ep']*b['ep']>0 and a['ec']*b['ec']>0)

def verify(c,eligible):
    d0,dp,dc,da=(c[k] for k in ('d0','dp','dc','da'))
    ep,ec,ea=dp-d0,dc-d0,da-d0
    rg=max(abs(ep),abs(ec))-abs(ea);tg=max(abs(dp),abs(dc))-abs(da)
    meaningful=ep*ec<0 and min(abs(ep),abs(ec))>=.01
    qualified=bool(eligible and meaningful and rg>=.01 and tg>=.01)
    for key,value in dict(ep=ep,ec=ec,ea=ea,recursive_gain=rg,total_gain=tg,interaction=ea-ep-ec).items():
        assert abs(c[key]-value)<1e-12
    assert c['eligible']==eligible and c['qualified']==qualified
    assert c['opposed_meaningful']==meaningful
    assert c['approximately_additive']==(abs(ea-ep-ec)<=.25*(abs(ep)+abs(ec)))


def main():
    lock=load(RESULTS/'tgat_cancellation_nonlinearity_lock.json')
    analysis=load(RESULTS/'tgat_cancellation_nonlinearity_analysis.json')
    assert sha(BASE/'PREREG_TGAT_CANCELLATION_NONLINEARITY.md')==lock['protocol_sha256']
    result={'status':'PASS','datasets':{},'script_sha256':sha(__file__)}
    for dataset in ('wikipedia','reddit'):
        for relative,digest in lock['datasets'][dataset]['provenance'].items():assert sha(ROOT/relative)==digest,relative
        archive_path=RESULTS/f'{dataset}_cancellation_nonlinearity_sources.tar.gz'
        with tarfile.open(archive_path) as archive:
            n=0
            for relative,digest in lock['datasets'][dataset]['provenance'].items():
                if Path(relative).suffix not in ('.npy','.csv','.pth'):
                    assert hashlib.sha256(archive.extractfile(relative).read()).hexdigest()==digest
                    n+=1
        plans=load(RESULTS/f'{dataset}_cancellation_channels_plans.json')
        dataset_result={'source_archive_files':n,'splits':{}}
        for split in ('development','replication'):
            path=RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_outcomes.json'
            out=load(path);smoke=load(RESULTS/f'{dataset}_cancellation_nonlinearity_{split}_smoke2.json')
            prior=load(RESULTS/f'{dataset}_cancellation_channels_{split}_outcomes.json')
            assert len(out['cases'])==100 and smoke['cases']==out['cases'][:2]
            assert out['lock_sha256']==sha(RESULTS/'tgat_cancellation_nonlinearity_lock.json')
            assert path.stat().st_mtime >= (RESULTS/'tgat_cancellation_nonlinearity_lock.json').stat().st_mtime
            records=0
            for index,(plan,case) in enumerate(zip(plans[split],out['cases'])):
                assert case['target_event_id']==plan['probe']['target']['event_id']==prior['cases'][index]['target_event_id']
                for context in ('old','new'):
                    assert sorted(case['contexts'][context],key=int)==list(map(str,plan['panel']))
                    for key,row in case['contexts'][context].items():
                        feature=plan['events'][key]
                        paths=feature['paths'] if context=='old' else feature['new_paths']
                        eligible=len(paths)>=2 and any(p['name']==feature['focal_name'] for p in paths)
                        assert row['eligible']==eligible and row['path_count']==len(paths) and row['focal_name']==feature['focal_name']
                        for mode,channel_bits in MODES.items():
                            r=row['modes'][mode]
                            old=prior['cases'][index]['contexts'][context][key]['cells'][str(channel_bits)]
                            for bits,c in r['cells'].items():
                                verify(c,eligible);records+=1
                                assert c['d0']==r['cells']['0']['d0']
                                if bits=='0':
                                    for name in ('d0','dp','dc','da','ep','ec','ea'):assert abs(c[name]-old[name])<1e-5
                                    assert c['qualified']==old['qualified']
                                reconstructed=r['cells']['0']['ea']+sum(v for k,v in r['freeze_factorial_ea'].items() if int(k)&int(bits)==int(k))
                                assert abs(reconstructed-c['ea'])<1e-10
                            for subset,value in r['affine_projected_effects'].items():
                                assert abs(r['cells']['7']['e'+subset]-value)<=1e-5
                            if mode=='fixed_attention':
                                assert abs(r['cells']['7']['interaction'])<=1e-5
                                assert abs(r['affine_projected_effects']['a']-r['affine_projected_effects']['p']-r['affine_projected_effects']['c'])<=1e-5
                            assert r['coefficient_norm']>=0
                            assert r['boundary_cosine'] is None or -1.000001<=r['boundary_cosine']<=1.000001
                            for monitor in r['native_monitors'].values():
                                for item in monitor['ln']:assert item['std_ratio']>=0 and abs(item['mean_shift'])<float('inf')
                                for item in [*monitor['merger'],monitor['decoder']]:
                                    assert 0<=item['flips']<=item['units']
                                    assert item['fraction']==item['flips']/item['units']
                for name,error in case['maximum_errors'].items():assert error<=(1e-6 if name=='unmasked_identity' else 1e-5)
            for context in ('old','new'):
                for mode in MODES:
                    s=analysis['datasets'][dataset][split][context][mode]
                    for arm,bits in ARMS.items():
                        rates,ret,ori,full=[],[],[],[]
                        total,queries,eligible,retained,oriented,created=0,0,0,0,0,0
                        for c in out['cases']:
                            rows=[r for r in c['contexts'][context].values() if r['eligible']]
                            positives=[r for r in rows if r['modes'][mode]['cells']['0']['qualified']]
                            originals=[r for r in rows if r['modes']['dynamic_attention']['cells']['0']['qualified']]
                            labels=[r['modes'][mode]['cells'][str(bits)]['qualified'] for r in rows]
                            if rows:rates.append(float(np.mean(labels)))
                            if positives:
                                ret.append(float(np.mean([r['modes'][mode]['cells'][str(bits)]['qualified'] for r in positives])))
                                ori.append(float(np.mean([same(r['modes'][mode]['cells']['0'],r['modes'][mode]['cells'][str(bits)]) for r in positives])))
                            if originals:full.append(float(np.mean([same(r['modes']['dynamic_attention']['cells']['0'],r['modes'][mode]['cells'][str(bits)]) for r in originals])))
                            total+=sum(labels);queries+=int(any(labels));eligible+=len(rows)
                            retained+=sum(r['modes'][mode]['cells'][str(bits)]['qualified'] for r in positives)
                            oriented+=sum(same(r['modes'][mode]['cells']['0'],r['modes'][mode]['cells'][str(bits)]) for r in positives)
                            created+=sum(r['modes'][mode]['cells'][str(bits)]['qualified'] and not r['modes'][mode]['cells']['0']['qualified'] for r in rows)
                        stored=s['arms'][arm]
                        for key,value in dict(qualified_events=total,qualified_queries=queries,eligible_events=eligible,
                                              retained_events=retained,oriented_retained_events=oriented,created_events=created).items():assert stored[key]==value
                        for key,values in dict(rate=rates,retention=ret,oriented_retention=ori,original_full_oriented_retention_descriptive=full).items():
                            expected=rate(values)
                            assert stored[key]['context_count']==expected['context_count']
                            if values:
                                assert abs(stored[key]['mean']-expected['mean'])<1e-12
                                np.testing.assert_allclose(stored[key]['bootstrap_95_interval'],expected['bootstrap_95_interval'],atol=1e-12,rtol=0)
                        rr=rate(ori)
                        assert stored['existence_gate']==(queries>=10)
                        assert stored['substantial_retention_gate']==bool(len(ori)>=30 and rr['mean'] is not None and rr['mean']>=.5 and rr['bootstrap_95_interval'][0]>.3)
                        assert stored['substantially_required_gate']==bool(rr['mean'] is not None and rr['mean']<=.5 and rr['bootstrap_95_interval'][1]<.7)
                        values=[r['modes'][mode]['cells'][str(bits)]['interaction'] for c in out['cases'] for r in c['contexts'][context].values() if r['eligible']]
                        stats=s['nonlinear_interaction_logit_descriptive'][arm]
                        for key,value in dict(median_absolute=np.median(np.abs(values)),absolute_p90=np.percentile(np.abs(values),90),maximum_absolute=np.max(np.abs(values))).items():assert abs(stats[key]-value)<1e-12
            dataset_result['splits'][split]={'raw_cells_audited':records,'outcomes_sha256':sha(path),'smoke_exact_repeat':True}
        result['datasets'][dataset]=dataset_result
    for mode in MODES:
        summaries=[analysis['datasets'][d][s]['old'][mode] for d in ('wikipedia','reddit') for s in ('development','replication')]
        g=analysis['replicated_gates'][mode]
        for arm in ARMS:assert g['existence'][arm]==all(x['arms'][arm]['existence_gate'] for x in summaries)
        assert g['substantial_all_frozen_oriented_retention']==all(x['arms']['freeze_all']['substantial_retention_gate'] for x in summaries)
        for arm in ('freeze_ln','freeze_merger_relu','freeze_decoder_relu'):
            assert g['substantially_required'][arm]==all(x['arms'][arm]['substantially_required_gate'] for x in summaries)
    previous=load(BASE/'runs/tgat_cancellation_channels/run_summary.json')
    for relative,digest in previous['artifacts_sha256'].items():assert sha(ROOT/relative)==digest,relative
    result['analysis_sha256']=sha(RESULTS/'tgat_cancellation_nonlinearity_analysis.json')
    (RESULTS/'tgat_cancellation_nonlinearity_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
