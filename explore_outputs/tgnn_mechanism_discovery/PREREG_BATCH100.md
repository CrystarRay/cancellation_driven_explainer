# Preregistration: Wikipedia Sampling Boundary Batch-100

冻结时间：2026-10-13，正式 batch 运行之前。

## Scope and estimand

本实验只讨论 frozen TGAT 对 **observed positive-event queries** 的历史利用行为，不外推到
negative link queries。分析单位是 target，不是 occurrence、历史事件或 deletion operation。

Estimand：Wikipedia test frame 中满足严格单局部 Top-k crossing 条件、且 context-node-diverse 的
positive-event targets。

## Frozen selection

1. 遍历最后 15% 时间段中的全部 target events；
2. source/destination 两侧分别进行 structure-only admission，不读取任何模型输出；
3. 若同一 target 两侧均有效，用
   `SHA256(seed:dataset:target_event_id:root_side)` 较小者选择一侧；
4. 每个 context node 只保留 SHA256 priority 最小的一个 target；
5. 在剩余案例中按同一 hash 排序，选择前 100 个；
6. selection manifest 在结果中保存 target、side、context、retimed/displaced event IDs 和 hash。

Admission 排除：历史不足、边界 tie cluster、controls 改变 membership、target 另一 root 同时变化、
candidate/displaced 平行边、candidate 另一端点在干预时间区间存在碰撞、非精确一换一 crossing。

运行后不得替换失败或“不漂亮”的 target；pipeline failure 必须修复后对同一 manifest 重跑。

## Frozen intervention and measurements

- TGAT：2 layers，recent K=10，dropout=0，checkpoint 与数据 hashes 写入结果；
- treatment：同一 event 从 `b-h` 移到 `b+h`；
- controls：`b-3h→b-h` 与 `b+h→b+3h`，三组 float32 时间差相等；
- 全部 100 cases 计算 logit 与 structural sampler occurrence/path；
- 全部 100 cases 计算 20-event historical intervention-response panel；
- panel 强制包含 retimed 和 displaced events，其余按四条件 trace occurrence multiplicity 选择；
- 单事件删除在 recent-K 截断前发生，并允许真实历史 backfill；
- panel 是受控诊断读数，不称为完整模型解释。

## Primary outcome

每个 target：

`E_dep = NL1_cross - max(NL1_out_control, NL1_in_control)`。

唯一 primary continuation gate 同时要求：

1. `median(E_dep)` 的 10,000 次 fixed-seed bootstrap 95% CI 下界大于 0；
2. `Pr(E_dep > 0) >= 0.60`；
3. `median(E_dep) >= 0.10`。

Wilson 区间作为 context-node-diverse sample 的描述性区间，不解释为完整数据生成过程的 iid 推断。

## Secondary outcomes

- `E_logit = |Δz_cross| - max(|Δz_out|, |Δz_in|)`；
- structural occurrence symmetric difference；
- cosine distance、Top-5 Jaccard；
- abs deletion-effect 排名的 `RBO@10, p=0.9`；
- source/destination side 分层仅作描述。

Decoupling candidate 必须同时满足：

- `|Δz_cross| <= 0.1`；
- crossing 两侧 logit 不变号；
- `1-RBO_cross >= 0.5`；
- RBO switch 相对最大 control 的 excess `>=0.25`；
- crossing 两侧 panel absolute-effect L1 norm 均 `>=1e-3`。

达到 20/100 才认为 decoupling 值得作为后续主要现象；否则最多保留为少数 regime。

## Decision rule

- Primary gate 失败：停止把 general dependency switching 作为 H1 主张，保留条件性/负结果；
- Primary gate 通过但 decoupling 少于 20%：只继续 sampling sensitivity/dependency switching；
- 两者均通过：才进入 Reddit checkpoint 复现。

本轮不做 novelty、论文贡献或跨数据集普遍性声明。

