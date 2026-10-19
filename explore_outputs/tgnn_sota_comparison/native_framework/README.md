# 原生解释器比较框架

**当前主框架已切换为用户指定的QIEA-TGX native独立副本。** 见
[新框架与10样本结果](../qiea_native/README.md)。本目录保留此前TGNNSHAP宿主实验，
不与新的QIEA原生权重、目标和删除协议混表。

**此前“beat 原版/SOTA”的结论已撤回。** 固定版本TGNNSHAP框架的文件未改、
输出可复算，不代表比较设计已经对齐。此前用删除式指标评价保留式解释，
且未复现对应原版协议，不能用那些低分宣称原版方法弱。

对相同10目标、冻结解释与权重，重新调用原生评测器计算三方法×两种扰动，
共3120点。按论文保留式fidelity，TGNNSHAP优于Ours：清零模式下保留概率误差
分别3.0711与10.0397个百分点；均值替换下分别1.8421与7.1441个百分点。
QIEA宿主实现运行在factual模式，尚未验证其原生counterfactual分支。

见[完整协议审计](../runs/native_pilot10_protocol_audit/REPORT.md)与
[结论状态](../COMPARISON_CLAIM_STATUS.json)。历史报告保留原文副本，并已添加
撤回提示。以下为接入与运行状态，不应视为基线复现成功或SOTA优越性证据。

## 原生来源与接入状态

| 方法 | 主框架中的实现来源 | 本轮验证 | 尚需完成 |
|---|---|---|---|
| TGNNSHAP | 作者自己的 event KernelSHAP | 最终 backbone 上10个真实目标完成，520点独立重放通过 | 全量/多seed尚未运行，按用户要求暂不扩展 |
| TempME | TGNNSHAP 作者自带的移植版 | 导入通过；TempME 官方独立 CLI 通过 | motif 预处理、兼容解释器权重、端到端验证 |
| T-GNNExplainer | TGNNSHAP 作者自带的移植版 | 导入通过 | navigator 权重、端到端验证 |
| QIEA-TGX（可选） | TGNNSHAP 作者自带的移植版 | 最终 backbone 上10个目标完成，520点独立重放通过 | 全量/多seed尚未运行，按用户要求暂不扩展 |
| CoDy | 单独的 CoDy 官方源码及精确 submodule 版本 | 官方独立 CLI 通过 | 同一 host 的模型接口接入与等价性验证 |
| TemGX | 单独的 TemGX 官方源码 | 官方独立 CLI 通过 | 同一 host 的模型接口接入与等价性验证 |
| Ours | 两层 TGAT 第一层响应与原生顶层重算；全候选贪心搜索 | 完整训练 checkpoint 上10个真实时间测试目标通过，60–324候选事件 | 其余原生基线比较 |

框架作者的移植版必须以此名称披露，不能称为各方法作者完全未改的原版。
独立 official 路径可以在对方环境中复核；不同 host 的原始分数不能混入一张比较表。
当前框架保留官方方法，不使用旧 unified_benchmark 的简化适配器。

## 固定的 fidelity 定义

直接调用作者的 `Evaluation/explain_and_evaluate.py:evaluate_file`，不重写评分函数。
主列是作者原生 `fidelity_plus_logit = abs(z_without_selected - z_full)`，越大越好。
这是**绝对 logit 变化**，没有方向和概率范围限制，不等同于截图里的概率差。
原生 retained-coalition 与 complement masking、52 点预算网格均保留；默认
`--threshold-index 20`，具体浮点预算写入每次 manifest，不事后挑最优点。
这是按计算子图事件数计的比例预算，不是固定 k；正式比较前可以另行冻结统一点。

默认沿用作者不启用 `--use_default_events` 的评测路径。SHAP 生成时作者采用默认值
填补，其生成与评测的不同语义也保留并披露。所有方法必须共用 checkpoint、数据、
样本清单和评测参数。样本来自作者的 `select_test_edges`：有标签且不在训练边中的
候选，**不能直接描述成严格时间切分后的 test-only 集合**。

`run.py` 逐样本写 ledger；失败保留，完整表格拒绝按方法筛掉失败样本。
`table.py` 检查共同目标、完整性、原始预测一致性、checkpoint 与协议、方法版本，
只接受 seed 0..4 完整的五次运行，报告五个查询均值的 mean ± sample std。
本轮未做方法调参或结果驱动的预算选择。

## 环境与命令

从主项目根目录运行。`.venv-native` 基于既有 TemGX 环境，新增依赖隔离安装；
`environment.freeze.txt` 记录实际版本。CPU 合成测试无需 GPU。

```bash
explore_outputs/tgnn_sota_comparison/.venv-native/bin/python \
  explore_outputs/tgnn_sota_comparison/native_framework/smoke.py

explore_outputs/tgnn_sota_comparison/.venv-native/bin/python -m unittest discover \
  -s explore_outputs/tgnn_sota_comparison/native_framework -p test_contract.py -v
```

正式运行前，指定 **TGNNSHAP/DyGLib 对应的** checkpoint 和数据目录；旧 TGAT 权重
不能通过改文件名冒充兼容权重。下面是命令模板，路径需替换为真实资产。

```bash
explore_outputs/tgnn_sota_comparison/.venv-native/bin/python \
  explore_outputs/tgnn_sota_comparison/native_framework/run.py \
  --method shapley_event --dataset Wikipedia --device cpu \
  --checkpoint /absolute/path/to/DyGLib_TGAT.pkl \
  --data-folder /absolute/path/to/wikipedia \
  --targets /absolute/path/to/locked_targets.json \
  --output /absolute/path/to/new_run_seed0 --seed 0 --preflight
```

去掉 `--preflight` 才执行；输出目录必须不存在，避免覆盖旧结果。
首次生成共同 targets 文件，其他方法/seed 复用同一文件。
TempME/T-GNNExplainer 的作者 factory 会在权重缺失时训练；本轮未触发这些训练。
依赖的解释器权重会被记录 hash；不能在不同 backbone 间复用未核验的缓存权重。

独立官方入口（`--` 后面的参数原样转交）：

```bash
explore_outputs/tgnn_sota_comparison/.venv-native/bin/python \
  explore_outputs/tgnn_sota_comparison/native_framework/official.py \
  cody --output /absolute/path/to/new_cody_run -- --help
```

`temgx`、`tempme` 同样可用。独立入口从隔离输出目录启动，运行参数中的数据和
模型路径须为绝对路径；各官方脚本自己的训练/预处理前置条件仍适用。

## Ours 插件契约

`--method ours --plugin /absolute/path/to/plugin.py` 加载：

```python
def make_explainer(model, full_sampler, train_sampler, full_data,
                   train_data, full_random_sampler, edge_features):
    # 返回实现以下接口的候选对象；保持当前 model/checkpoint。
    ...
```

对象提供 `initialize()`、`explain_instance(src, dst, timestamp, silent=True)` 和
`build_coalitions(explanation)`。最后一个返回 `(coalitions, sg_src, sg_dst)`：
二维事件 ID 矩阵、0 为 padding，每行是一组解释事件；子图可为 None，交由原生
sampler 重建。可以为每个预算返回不同组合，不要求把相反作用压成单一事件排名。
没有提供插件时 Ours 明确失败；不会用随机、单事件分数或穷举 oracle 顶替。

旧方法依赖 released-TGAT 的第一层删除响应和顶层重算。`ours.py` 已完成对应
DyGLib 接口的移植：捕获原生第一层输出，叠加单事件删除响应，重新计算原生顶层。
单事件与空删除核对通过。新变体取消六事件限制，为每个大小贪心选取组合，并按
原生 absolute-logit fidelity 调整选择目标；这些属于明确的方法扩展。
本轮使用的代码冻结在 `../runs/ours_native_v1_locked/ours.py`。

输入审计发现原生训练/解释的数据切分不一致，最初10目标有7个属于实际训练集。
原流程诊断保留；效果报告采用另行预先锁定的实际时间测试集目标，10个目标均无
训练重叠。这是公开披露的目标筛选修正，掩码与评测仍调用原生实现。参见
`../PREREG_OURS_NATIVE_HELDOUT.md`。

## 兼容修复与证据边界

作者代码向 SHAP `KernelExplainer.__call__` 传 `nsamples=4400`，而其要求的
SHAP 0.47.2 不支持该参数。`shap_compat.py` 将同样参数转交官方 `shap_values`，
再封装为 Explanation；不改变采样算法、预算、正则或绝对值排序。与官方接口同
随机种子的数值等价检查通过。源仓库 Python 文件未改，兼容层单独 hash 并披露。

合成 smoke 使用随机权重，8 个事件，52 点评测；检查空删除、全保留和重放一致性。
8 项契约测试通过，包含五 seed 汇总、混 checkpoint/失败/缺 seed/改 ledger/
改方法/原始预测不同的拒绝检查及 SHAP API 等价性。
官方 CLI 的 `--help` 通过仅证明入口与导入可用，**不证明解释器运行或论文复现成功**。
最初默认 Wikipedia preflight 报告资产缺失；现在运行通过显式数据与 checkpoint
路径进行。正式六方法表尚无数值。更新后的9项契约检查还会拒绝将 provisional
checkpoint 的结果放入最终表格。
