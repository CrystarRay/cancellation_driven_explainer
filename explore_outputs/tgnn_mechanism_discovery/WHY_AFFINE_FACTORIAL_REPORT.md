# Why 第二轮：packet × query 交互已经在顶层 root module 内形成

日期：2026-10-16。两轮均为探索性诊断；相同的 Wikipedia/Reddit 各 20 个既有
冻结案例，不是新增 40 个独立确认样本。本轮在第一轮结果之后设计，在新 affine
factorial 输出前冻结[单独协议](PREREG_WHY_AFFINE_FACTORIAL.md)。

## 当前最具体的结论

在这两个 TGAT 设置中，candidate 历史 packet 与 root 历史状态对保留事件删除响应的
非加性交互，至少部分已经发生在最终 decoder 之前的顶层 root-attention module。
它不能全部由最终 decoder 的非线性解释。

结合[第一轮路径诊断](WHY_QUERY_PATHS_REPORT.md)，当前有证据支持的计算过程是：

```text
一个事件跨过 recent-K 边界
    ├─ 换入不同的 candidate 历史 packet（历史表示、edge、lag）
    └─ 可经 lower source self-recursion 改变 root 历史状态 h
             ↓
packet 与 h 在顶层 softmax / LayerNorm / merger 计算中非加性结合
             ↓
删除同一个保留事件时，得到的表示响应依赖于当前历史上下文
             ↓
最终 decoder 进一步改变删除效应的幅度与方向
```

上图中具体哪项顶层非线性占主导尚未识别。root h 参与 projected-query routing、
pre-LayerNorm residual 和 merger skip 三条路径；不能把已有完整 query 恢复直接
解释成 attention-score 竞争。第一轮 merger skip 的恢复在两个 setting 中为正，
但单一路径相对其他路径的跨 setting 优胜标准未通过。

## 这轮如何区分最终 decoder 与顶层交互

每个 case 只在自然 outside、未删除的 decoder 输入处建立一次 affine map，后续
全部历史、mask、packet/query hybrids 共用这张 map。另一端 decoder embedding
始终使用对应 recipient 状态。计算逐事件删除效应 E，再做：

```text
I_e = E_packet+query(e) - E_packet(e) - E_query(e) + E_inside(e)
```

如果顶层 root module 对这两个切换输入联合为 affine，则每个 baseline/deletion
条件下的 packet×query factorial 都为零；它们的差，也就是上述 I_e，同样为零。
在最终 decoder 已被固定 affine map 替代时观察到非零 I_e，便把至少一部分非加性
定位到被重算的顶层 root module，而不是仅仅定位到任意上游部分。

这个定位针对当前人工构造的输入组合。它不证明自然历史中存在唯一中介，也不把
upstream nonadditivity 自动等同于 sampling-specific 或 temporal-specific 新机制。

## 结果

读数为 signed interaction vector 的 L1 范数，单位来自 logit deletion effects。
区间为固定 seed、10,000 次 target bootstrap 的描述性中位数区间。

| Setting | 自然 decoder 的 interaction L1 | 固定 affine decoder 的 interaction L1 [区间] | 超过预定 1e-4 floor |
|---|---:|---:|---:|
| Wikipedia | 0.32193 | 0.12038 [0.06448, 0.20869] | 20/20 |
| Reddit | 1.45854 | 0.52648 [0.33604, 0.75005] | 20/20 |

两个 setting 都通过“至少 16/20 例超过 1e-4”的预定数值判断标准。
最小 affine interaction L1 分别为 0.00176、0.11278。

自然交互与 affine 交互之差的 L1 中位数为 0.30388、1.35058；两者向量 cosine
中位数为 0.38079、0.44591。最终 decoder 也明显改变这项交互，不能据此忽略它。
不同向量范数不可相加；不要把 0.12038/0.32193 或两个中位数之比当作贡献百分比。
L1 非负不代表 signed synergy 一致为正。

## 验证与复现

- 完全复用第一轮的 5,075 个 event masks，non-boundary、完整 panel、no-backfill。
- 自然 replay/self-transplant 最大误差为零；对照第一轮所有对应实际 hybrid
  effects、自然 affine effects 和自然 factorial 的最大误差也为零。
- 独立算术脚本重算 signed factorial、residual、数值 gate、bootstrap 区间，全部通过。
- 完整回归测试 39/39 通过，保留[测试日志](runs/why_query_paths20/REGRESSION_TESTS.txt)。
- 新结果与源码/协议快照单独保存，未覆盖第一轮输出。运行耗时约 55 秒、130 秒。

原始结果：[Wikipedia](results/why_affine_factorial_wikipedia20.json)、
[Reddit](results/why_affine_factorial_reddit20.json)；
[算术复核](results/why_affine_factorial20_audit.json)、
[复核脚本](runs/why_query_paths20/audit_affine.py)、
[执行命令](runs/why_query_paths20/COMMANDS.md)、
[本轮源码快照](runs/why_query_paths20/followup_source_manifest.json)。

## 对研究路线的含义

这两轮把 why 从“恢复很多输入就能恢复输出”推进到两个可检验的限制：

1. root 历史状态的作用包括直接参与表示变换，而不只是 attention-score routing。
2. packet×query 对保留事件响应的交互至少部分在顶层 root module 中生成，最终
   decoder 单独不足以解释它。

下一步优先区分 softmax 的 key/value 交互、LayerNorm 状态依赖和 merger gating，
并设计能够产生/消除交互的受控历史，检验事前预测。与 ordinary neighbor replacement
的比较仍必需，以判断哪些部分具有 temporal specificity。

现在可以把“上下文如何改变一个事件的作用”作为 explainer 候选对象；尚不能声称
现有 explainer 已失败、已有新方法贡献、机制已唯一确定，或抑制重组会改善预测。
