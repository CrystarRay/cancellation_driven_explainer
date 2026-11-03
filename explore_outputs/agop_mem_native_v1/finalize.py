"""Post-evaluation interpretation/audit only; never changes a selection."""
import json
import subprocess
import numpy as np
import pandas as pd
from native import HERE, SOURCE, sha, write


def main():
    table=pd.read_csv(HERE/'full_table.csv')
    native={int(p.stem):json.loads(p.read_text()) for p in (HERE/'native').glob('*.json')}
    padding={c for c,v in native.items() if abs(v['checks']['padding_contribution'])>1e-8}
    sensitivity=[];paired=[]
    for protocol in ('strict','official_memory_only'):
        pivot=table[(table.protocol==protocol)&(table.budget==3)].pivot(index='case',columns='method',values='probability_difference')
        for method in ('agop_full','agop_rank8','mean_gradient'):
            d=pivot[method]-pivot.memexplainer_native
            paired.append({'protocol':protocol,'method':method,'wins':int((d<-1e-12).sum()),
                'ties':int((abs(d)<=1e-12).sum()),'losses':int((d>1e-12).sum()),
                'median_difference':float(d.median()),'mean_difference':float(d.mean())})
        for name,group in [('all20_primary',pivot),('nonpadding18_posthoc',pivot.loc[~pivot.index.isin(padding)])]:
            sensitivity.append({'protocol':protocol,'group':name,'n':len(group),'means':group.mean().to_dict()})
    write(HERE/'POSTHOC_SENSITIVITY.json',{'reason':'Two native attribution outputs discard nonzero padding-event contribution.',
        'excluded_in_sensitivity_only':sorted(padding),'primary_queries_unchanged':20,
        'groups':sensitivity,'paired_comparisons':paired})
    write(HERE/'RUN_RECORD.json',{'commands':['prepare.py','official train_link_prediction.py --config train_config.json',
        'qualify.py (failed post-padding conservation assertion; preserved)','prepare_cases.py','native_stage.py',
        'structural_candidates.py','fit.py','evaluate.py','report.py','finalize.py'],
        'python':'/home/chenruizhang/.conda/envs/TemGX/bin/python',
        'environment':{'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'},
        'source_rules':'Original native LRP/topology/backtracking code unchanged. Exact objective solver substitution and qualified execution caching disclosed.',
        'candidate_generation':'History-only independent candidate construction exactly matches all20 native supports.',
        'analysis_timing':'Posthoc padding sensitivity calculated after primary fidelity tables; does not alter any selector, query or primary result.'})
    interpretation='''# 原版 MemExplainer 与独立 AGOP：本轮结论

这次使用官方 MemExplainer 的一层 graph-sum TGN，并保持 topology attribution、memory backtracking、归一化和 decoder 归因规则不变。原版的 KL 事件选择目标用精确子集搜索求解，替代缺失的 MOSEK。AGOP 是独立算法，不使用 LRP 贡献值；共同候选集合从历史结构单独生成，20例均与原版归因支持集一致。

主评估保留3个事件、其余历史从 memory 和邻居查询同时移除。平均概率误差：full AGOP 0.277226，rank8 0.284181，平均梯度0.297731，原版 MemExplainer 0.301959。Full AGOP 对 MemExplainer 为9胜、1平、10负；均值改善不等于逐例稳定获胜。误差绝对值仍然较大。

按官方脚本保留原邻居索引、只重放被选事件的第二种评估：full AGOP 0.117930，rank8 0.119190，平均梯度0.102587，MemExplainer 0.134030。相同选集下，评估干预定义明显影响结果，不能混成一张无说明的排行榜。

Full AGOP 在主设置优于 rank8，但并非所有预算都更好。主评估保留2个或5个事件时，平均梯度更好。现有结果仍不足以证明 AGOP geometry 相比一阶平均信息具有稳定的额外价值。

20个新的正链接查询、20个不同源节点，候选数10–67（平均24.35），预算1–5。普通 autograd 的60/60方向差分检查通过；340个不同选集均通过完整原生模型更新重放。原版前向/归因预测误差最大1.14e-13，包含padding贡献时守恒残差最大3.82e-13。原代码排除padding事件0后，有2例存在非零残差；所有20例均保留在主表中。事后单列另外18例，均值趋势未改变。

这是原生归因算法在共同协议下的小规模比较，不是整篇论文复现。官方配置每轮只训练100个batch；训练后期退化，通过验证集选取第4轮模型（验证AP0.786711，官方脚本测试AP0.755716）。只涉及一个checkpoint、数据集和随机种子，不能声称已稳定超过 MemExplainer。

完整数值见 REPORT.md / full_table.csv；候选独立性见 CANDIDATE_PROVENANCE.md / CANDIDATE_AUDIT.json；执行等价检查见 EXECUTION_NOTES.md / NATIVE_AUDIT.json。
'''
    (HERE/'INTERPRETATION.md').write_text(interpretation)
    report=(HERE/'REPORT.md').read_text()
    note='''
## Independent candidate provenance and posthoc audit

`structural_candidates.py` builds the common candidate sets using event endpoints, timestamps and the last-message dependency structure only, without a checkpoint or any attribution. All20 supports exactly match native MemExplainer (CANDIDATE_AUDIT.json); AGOP reads this independently generated CANDIDATES.json. Candidate scope remains matched to the native method, but AGOP does not require running its attribution algorithm. See CANDIDATE_PROVENANCE.md.

At keep3 under strict removal, full AGOP versus native MemExplainer has9 wins,1 tie,10 losses; the mean probability-error improvement is0.024733 while the median difference is+0.011860 (positive favors MemExplainer). Mean gains therefore do not establish consistent per-query superiority. Under official-memory-only evaluation full AGOP has11 wins,1 tie,8 losses; mean gradient has the lowest keep3 mean error.

Two queries have nonzero discarded padding relevance. A posthoc sensitivity table over the other18 cases preserves the mean-error ordering of full AGOP versus MemExplainer, but does not change the20-query primary table. See POSTHOC_SENSITIVITY.json. This is descriptive, not a significance test.

Inference timing in COSTS.json separates shared native tracing/topology setup from per-query backtracking/decoder attribution. AGOP timing includes all three variants, finite-difference diagnostics and fit-artifact serialization. These timings are not a matched-compute benchmark.
'''
    if '## Independent candidate provenance and posthoc audit' not in report:
        (HERE/'REPORT.md').write_text(report+note)
    costs=json.loads((HERE/'COSTS.json').read_text())
    costs['native_shared_stage_including_warmup_tracing_topology_and_per_query_seconds']=json.loads((HERE/'NATIVE_AUDIT.json').read_text())['seconds']
    costs['native_attribution_seconds_scope']='Per-query memory backtracking and decoder attribution only; excludes shared topology/tracing. Not total native inference cost.'
    costs['agop_timing_scope']='Shared fit and selection of full/rank8/mean, including finite-difference checks and fit artifact serialization; excludes full-history warmup.'
    write(HERE/'COSTS.json',costs)
    lock=json.loads((HERE/'SELECTION_LOCK.json').read_text())
    assert all(sha(HERE/name)==digest for name,digest in lock['sources'].items())
    assert all(sha(HERE/'selections'/name)==digest for name,digest in lock['selections'].items())
    assert sha(HERE/'CANDIDATES.json')==lock['candidates_sha256']
    source_lock=json.loads((HERE/'SOURCE_LOCK.json').read_text())
    assert all(sha(SOURCE/name)==digest for name,digest in source_lock['files'].items())
    assert all(sha(path)==digest for path,digest in source_lock['data'].items())
    audit=json.loads((HERE/'FINAL_AUDIT.json').read_text())
    audit.update(selection_sources_unchanged=len(lock['sources']),independent_candidate_support_matches=20,
        native_histories=json.loads((HERE/'EVALUATION_AUDIT.json').read_text())['native_histories'],
        source_data_hashes_unchanged=True,tracked_worktree_status=subprocess.check_output(
            ['git','status','--short','--untracked-files=no'],cwd=HERE,text=True),costs=costs)
    write(HERE/'FINAL_AUDIT.json',audit)
    write(HERE/'MANIFEST.json',{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*'))
        if p.is_file() and not p.is_symlink() and p.name!='MANIFEST.json' and '__pycache__' not in p.parts})
    print(json.dumps({'rows':len(table),'native_histories':audit['native_histories'],
        'source_rules_unchanged':True,'selection_sources_unchanged':audit['selection_sources_unchanged'],
        'independent_candidate_matches':20,'tracked_worktree_status':audit['tracked_worktree_status']}))

if __name__=='__main__':main()
