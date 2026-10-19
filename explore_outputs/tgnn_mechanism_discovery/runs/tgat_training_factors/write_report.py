"""Render the frozen factor/hybrid results; no metric or gate selection."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('factors',RUN/'experiment.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
a=json.loads((RUN/'analysis.json').read_text());audit=json.loads((RUN/'audit.json').read_text())
assert audit['status']=='PASS'
out={ds:json.loads((RUN/f'{ds}_outcomes.json').read_text()) for ds in ('wikipedia','reddit')}


def state_values(ds,metric):
    return np.array([[np.mean([r['hybrids'][f'{s}/{s}']['physical']['qualified'] if metric=='qualified' else r['hybrids'][f'{s}/{s}']['C_native'] for r in rows]) for s in e.STATES] for rows in out[ds]['seeds'].values()])


fig,axes=plt.subplots(2,4,figsize=(18,8),layout='constrained')
colors=['#2378ad','#d88023','#399366']
for i,ds in enumerate(('wikipedia','reddit')):
    for j,metric in enumerate(('qualified','C_native')):
        ax=axes[i,j];values=state_values(ds,metric)
        for seed,row in zip(e.SEEDS,values):ax.plot(range(3),row,'o--',alpha=.5,label=str(seed))
        ax.plot(range(3),values.mean(0),'o-',color='black',linewidth=2.2,label='3-seed mean')
        ax.set_xticks(range(3),['Initial','Task final','Shuffled final'])
        ax.set_title(f'{ds.title()}: '+('exact qualified rate' if j==0 else 'scale-invariant native C'))
        ax.set_ylim((-.02,.46) if j==0 else (0,.4));ax.grid(axis='y',alpha=.2)
        if i==0 and j==0:ax.legend(fontsize=8)
    ax=axes[i,2]
    for k,ref in enumerate(('I','S')):
        values=np.array([s['factor_shapley']['C'] for s in a['datasets'][ds][ref]['seeds'].values()])
        x=np.arange(3)+(k-.5)*.32
        ax.bar(x,values.mean(0),width=.3,alpha=.65,color=['#5375ae','#cc9059'][k],label=f'{ref} -> N')
        for row in values:ax.scatter(x,row,color=['#244b8a','#9b531d'][k],s=16,zorder=3)
    ax.axhline(0,color='black',linewidth=.8);ax.set_xticks(range(3),['Direction','Magnitude','History'])
    ax.set_title('Conditional attribution to C');ax.set_ylabel('Signed Shapley contribution');ax.legend(fontsize=8)
    ax=axes[i,3]
    matrix=np.array([[np.mean([r['hybrids'][f'{d}/{t}']['physical']['qualified'] for rows in out[ds]['seeds'].values() for r in rows]) for t in e.STATES] for d in e.STATES])
    ax.imshow(matrix,vmin=0,vmax=.45,cmap='Blues')
    for y,x in np.ndindex(matrix.shape):ax.text(x,y,f'{100*matrix[y,x]:.1f}%',ha='center',va='center',color='white' if matrix[y,x]>.25 else 'black')
    ax.set_xticks(range(3),e.STATES);ax.set_yticks(range(3),e.STATES)
    ax.set_xlabel('Upper module receiver');ax.set_ylabel('History/interface donor');ax.set_title('Nonlinear hybrid qualified rate')
fig.suptitle('Saved TGAT states: functional thresholds, angular factors and nonlinear module swaps\nFixed32 probes/dataset, three paired training seeds; exploratory follow-up',fontsize=14)
for ext in ('png','pdf'):fig.savefig(e.BASE/f'TGAT_TRAINING_FACTORS.{ext}',dpi=180)
plt.close(fig)

lines=['# 训练后抵消增强：方向、幅度与历史表示的受控拆分',
       '', '2026-10-15。仅复用已保存模型，未新增训练。候选研究记录；原来的失败判据保持不变。',
       '', '**结果要求收紧之前的解释：训练后强抵消率增加，不能稳定归因于读出方向更相反。条件分析中的读出幅度贡献，以及完整非线性模型中的历史表示接口贡献，通过了各自的预定门槛。二者不是同一分解，也不能相加成为一个训练因果解释。**',
       '', '跨端点、相同role的有效读出cosine变负是先前观察；本轮考察固定焦点packet与其余packet的功能抵消。二者不是同一指标。读出之间的夹角还需要结合历史变化方向和各路径量级，才能决定投影是否抵消。',
       '', '## 判据结果', '', '| 验证项 | 相对初始化 I→N | 相对打乱监督 S→N | 总体 |', '|---|---|---|---|']
for name,label in (('direction','条件方向 → 归一化C'),('magnitude','条件幅度 → 强递归抵消率'),('history','条件历史变化 → 归一化C')):
    g=a['gates']['factors'][name]
    lines.append('| '+label+' | '+' | '.join('PASS' if g['contrasts'][r]['pass'] else 'FAIL' for r in ('I','S'))+' | '+('PASS' if g['pass'] else 'FAIL')+' |')
for name,label in (('interface','完整模型：历史表示接口'),('upper','完整模型：上层模块')):
    for metric,suffix in (('qualified','合格强抵消率'),('C_native','归一化C_native')):
        g=a['gates']['native_modules'][name][metric]
        lines.append('| '+label+' → '+suffix+' | '+' | '.join('PASS' if g['contrasts'][r]['pass'] else 'FAIL' for r in ('I','S'))+' | '+('PASS' if g['pass'] else 'FAIL')+' |')
lines += ['', '所有稳定性判据均要求两个数据集各3个seed贡献都>0，且每个数据集均值>=.05；条件分解还要求每seed至少24个定义案例，实际全部32/32。总体要求两个参照对比均通过。它们是事先锁定的内部探索判据，不是总体显著性检验。',
          '', '## 完整模型：强抵消率与归一化抵消不是同步增加', '',
          '| 数据集 | 强抵消率 I / N / S | C_native I / N / S |', '|---|---|---|']
for ds in out:
    q=state_values(ds,'qualified').mean(0);c=state_values(ds,'C_native').mean(0)
    lines.append(f'| {ds} | '+ ' / '.join(f'{100*v:.2f}%' for v in q)+' | '+' / '.join(f'{v:.4f}' for v in c)+' |')
lines += ['', '原始强抵消定义要求固定焦点/补集相反、二者绝对效应>=.01，递归与完整效应的blocking gain都>=.01。它对logit量级敏感。C_native=(|ep|+|ec|-|ea|)/(|ep|+|ec|)，对所有logit统一正比例缩放不变；非线性时允许负值，未截断，也不把它称为纯方向指标。Wikipedia强抵消率上升而平均C_native下降，因此不能把跨过固定幅度门槛当成几何抵消比例必然增强。',
          '', '## 条件读出分解', '',
          '每条物理路径的条件效应为 t_j=w_j·d_j。把w_j拆成单位方向u_j与范数n_j，在I→N及S→N分别评估u、n、整条历史删除变化d的全部8种组合。固定packet身份及焦点；沿用同seed坐标，不拟合旋转对齐。有效w依赖直接B屏蔽、attention及LayerNorm/ReLU的条件钳制，因而不是独立模型参数。',
          '', '采用全部替换顺序的Shapley平均，避免选择某一种顺序。下表是三seed平均的有符号贡献；归一化C与辅助强递归率是不同指标，不能直接比较大小。强递归率不包含直接B效应，不能替代原始完整模型qualified率。', '',
          '| 数据集 / 对比 | 方向对C | 幅度对C | 历史变化对C | 幅度对强递归率 |', '|---|---:|---:|---:|---:|']
for ds,contrasts in a['datasets'].items():
    for ref,record in contrasts.items():
        values=np.array([s['factor_shapley']['C'] for s in record['seeds'].values()]).mean(0)
        magnitude=np.mean([s['factor_shapley']['strong'][1] for s in record['seeds'].values()])
        lines.append(f'| {ds} / {ref}→N | {values[0]:+.4f} | {values[1]:+.4f} | {values[2]:+.4f} | {100*magnitude:+.2f} pp |')
lines += ['', '幅度对强递归率的贡献在所有12个seed/参照对比中为正，完整门槛PASS。方向对C在Wikipedia跨seed有正有负，Reddit虽为正但平均不足预定.05，完整门槛FAIL。不能把这个结果改写成方向完全无作用，也不能因先前cosine变负而将其记为PASS。',
          '', '幅度替换同时包含全局增益与packet之间的相对范数变化；本轮不能认定只是整体logit放大。将整个w矩阵统一归一化不改变C，全部控制通过。Shapley依赖这里规定的因素、坐标与参照，只是这组有限干预的记账，不是唯一因果份额。',
          '', '## 完整非线性接口与上层模块交换', '',
          '评估I/N/S全部3×3组合：供体提供顶层输入接口，包含第一层root/邻居隐藏表示、顶层时间与边特征、padding及局部B删除变化；受体提供顶层attention、LayerNorm、merger、decoder权重。所有非线性与attention动态重算。该接口比“仅历史删除向量”更广，不能将其结果等同于上述条件d因素。',
          '', '| 数据集 / 对比 | 接口对qualified率的贡献 | 上层对qualified率的贡献 |', '|---|---:|---:|']
for ds,contrasts in a['datasets'].items():
    for ref,record in contrasts.items():
        values=np.array([s['native_shapley']['qualified'] for s in record['seeds'].values()]).mean(0)
        lines.append(f'| {ds} / {ref}→N | {100*values[0]:+.2f} pp | {100*values[1]:+.2f} pp |')
lines += ['', '训练后的接口对qualified率的贡献在两个参照、所有seed上稳定为正；上层模块相对初始化的Reddit seed101贡献为−4.69 pp，因此总体上层门槛FAIL。相对打乱监督时上层门槛单独PASS。接口与上层在归一化C_native上的总体门槛均FAIL。所有逐seed数值、9种组合的logit和交互均保留，不用均值遮盖负例。',
          '', '这是内部激活混合，不保证对应自然可达历史；跨训练状态的表示与上层模块可能不兼容。没有测试混合模型的任务AUC，不将它们称为功能良好的替代模型。结果识别该干预接口下的计算贡献，不能解释损失函数为什么偏好某种几何，更不能证明唯一参数介导。',
          '', '## 验证与证据边界', '',
          f'- 6项专门代数/尺度/零向量检查及92项既有回归通过。',
          f'- 独立审计重算{audit["counts"]["factor_cells"]}个条件因素组合、{audit["counts"]["native_cells"]}个非线性模块组合及全部标签/贡献/判据。',
          f'- 全部{audit["counts"]["stored_native_logits"]}个logit有原生模型独立执行路径重放；另固定前2案例、所有seed/模块组合新鲜重放{audit["counts"]["fresh_native_logits"]}次。最大误差分别{audit["max_stored_native_error"]:.3g} / {audit["max_fresh_native_error"]:.3g}，界限1e-5未放宽。',
          f'- {audit["counts"]["diagonals"]}个原模型对角组合复现原始效应/标签，有效读出和历史变化向量也重新验证。固定小规模检查与全量前2案例逐值相同。',
          '- 18个使用的已有检查点及来源锁全部校验；未修改模型/vendor/src、旧协议、旧结果及旧报告。实际资源、源码快照和运行清单保留。',
          '- 使用原先看过的32个定向案例/数据集；3个seed是训练重复单位。这里没有新的独立人群验证、收敛训练、TGNN架构推广或新颖性证明。原先比例门槛及When预测失败仍为失败。',
          '', '**目前可写的训练结论：在这些固定案例与早期训练预算内，任务训练提高了达到绝对效应门槛的强抵消率。条件分析支持读出幅度的稳定贡献，完整非线性干预支持历史表示接口的稳定贡献；尚不支持把增益主要解释为方向更相反。**',
          '', '- [预先冻结协议](PREREG_TGAT_TRAINING_FACTORS.md)',
          '- [来源锁](runs/tgat_training_factors/lock.json)、[实验源码](runs/tgat_training_factors/experiment.py)',
          '- [完整分析](runs/tgat_training_factors/analysis.json)、[独立审计](runs/tgat_training_factors/audit.json)',
          '- [Wikipedia全部结果](runs/tgat_training_factors/wikipedia_outcomes.json)、[Reddit全部结果](runs/tgat_training_factors/reddit_outcomes.json)',
          '- [运行清单](runs/tgat_training_factors/run_summary.json)、[PNG图](TGAT_TRAINING_FACTORS.png)、[PDF图](TGAT_TRAINING_FACTORS.pdf)',
          '- [上一轮早期训练报告](TGAT_TRAINING_ORIGIN_REPORT.md)', '']
(e.BASE/'TGAT_TRAINING_FACTORS_REPORT.md').write_text('\n'.join(lines))
print('Report and standalone PNG/PDF written')
