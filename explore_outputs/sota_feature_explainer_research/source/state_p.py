from p_core import *
def node(i,h,lit,experiment,result,diagnosis,decision,nxt,cohort='Wikipedia development',metric='native logit effects',base='matched native feature replacements',unc='descriptive development measurements',checks='qualified native replay',cost='per-query measurement files',retry=0):
    p=ROOT/'RESEARCH_STATE.json';a=json.loads(p.read_text()) if p.exists() else {}
    a[i]=dict(node=i,hypothesis=h,literature_basis=lit,experiment=experiment,dataset=cohort,frozen_predictor='Final1985 seeds 11/29/47 unless scoped to official components or Reddit TGAT',candidate_feature_set='2 historical donors × 32 eligible raw coordinates; 8-cell exact subgames where indicated',metric=metric,baseline=base,result=result,statistical_uncertainty=unc,numerical_status=checks,failure_diagnosis=diagnosis,retry_count=retry,compute_consumed=cost,decision=decision,next=nxt)
    write(p,a)
    (ROOT/'RESEARCH_TREE.md').write_text('# Project P decisions\n\n'+'\n\n'.join(f"**{k} · {v['decision']}**  {v['experiment']} {v['result']} {v['failure_diagnosis']} Next is {v['next']}." for k,v in a.items())+'\n')
