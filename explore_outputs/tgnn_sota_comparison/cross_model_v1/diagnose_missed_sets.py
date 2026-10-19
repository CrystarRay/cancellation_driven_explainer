"""Posthoc distinction between missed search proposals and wrong surrogate ranks."""
import json
import numpy as np
import torch
from engine import HERE,load,response_for,write_json,sha256

ROOT=HERE.parent/'runs/qiea_cross_model_v1'
torch.set_num_threads(1)
rows=[]
with torch.no_grad():
    for cell in ['tgat_wikipedia','tgat_reddit','tgn_wikipedia','tgn_reddit']:
        plan=json.loads((ROOT/cell/'confirmation_plan.json').read_text())
        ours=json.loads((ROOT/cell/'confirmation/corrected/manifest.json').read_text())['results']
        qiea=json.loads((ROOT/cell/'confirmation/qiea/manifest.json').read_text())['results']
        j=min(range(10),key=lambda i:ours[i]['fidelity_pp']-qiea[i]['fidelity_pp'])
        backbone,dataset=cell.split('_')
        _,_,model,_,_=load(dataset,backbone)
        case=plan['cases'][j]
        chosen=json.loads((ROOT/cell/f'confirmation/corrected/selection_{j:02d}.json').read_text())
        response=response_for(model,case)
        response.base=response.lower(())
        response.deltas=torch.stack([response.lower([event])-response.base for event in response.events])
        g0=float(response.predict(np.zeros((1,len(response.events)),bool))[0])
        gs=response.predict(np.eye(len(response.events),dtype=bool))
        f0=chosen['original_logit'];singletons=np.asarray(chosen['singleton_logits'])
        correction=(singletons-f0)-(gs-g0)
        qmask=np.isin(response.events,qiea[j]['deleted'])[None]
        predicted=float((response.predict(qmask)+(f0-g0)+qmask@correction)[0])
        original=chosen['uncorrected_methods']['mechanism_combination']
        landscape=json.loads((ROOT/cell/f'confirmation/corrected/landscape_{j:02d}.json').read_text())
        native_trace=chosen['refinement']['native_extra_joint_evaluations']
        rows.append({'cell':cell,'row_index':j,'event_id':ours[j]['event_id'],
            'qiea_fidelity_pp':qiea[j]['fidelity_pp'],'ours_fidelity_pp':ours[j]['fidelity_pp'],
            'qiea_set_predicted_logit':predicted,'original_proposal_predicted_logit':original['predicted_logit'],
            'surrogate_prefers_qiea_set':predicted<original['predicted_logit'],
            'qiea_set_in_initial_search':any(set(r['deleted'])==set(qiea[j]['deleted']) for r in landscape),
            'qiea_set_native_scored_by_refinement':any(set(r['deleted'])==set(qiea[j]['deleted']) for r in native_trace)})
write_json(ROOT/'missed_sets_diagnostic.json',{'posthoc_only':True,'used_for_selection':False,'script_sha256':sha256(__file__),'rows':rows})
print(json.dumps(rows),flush=True)
