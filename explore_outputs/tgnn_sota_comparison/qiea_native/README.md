# QIEA 原生 deletion-only 框架

后续候选已按用户要求完成第一条“机制引导组合搜索”，原评分器及本目录代码保持
冻结。见[新候选及配对验证](../combination_v1/README.md)。下文是迁移先导的历史结果。

当前主框架是从旧项目复制的 **QIEA-TGX native**，不是 TGNNSHAP 中的 QIEA
移植版。源码、已存在的本地运行脚本、Wikipedia/Reddit 数据、TGAT/TGN 权重和
原生目标列表都已复制到 `../sources/QIEA-TGX-native/`。原项目保持不变；数据链接
已展开为独立文件。没有 addition，也没有迁入旧 operation-aware 研究方法。

本轮实际验证的是 Wikipedia / TGAT / counterfactual / existing-link，10个目标，
10%原生删除预算。TGN和Reddit权重虽已复制，本轮没有运行这两个扩展。

结果和核验见 [10样本报告](../runs/qiea_native_deletion_pilot10_v2/REPORT.md)。
Ours尚未超过原生QIEA和GreeDy；不能把此次迁移描述成已beat SOTA。

## 文件与来源

- `COPY_MANIFEST.json`：1,751个复制文件的来源、大小和SHA256，约1.26GB。
- `DEPENDENCY_MANIFEST.json`：另外复制的5个TGN模块。原生QIEA的导入依赖旧
  T-GNNExplainer目录，即使本轮跑TGAT也需要解析这些类；这里单独记录来源。
- `common.py`：旧包名的本地映射、原生配置和严格权重加载，没有修改搜索器。
- `prepare.py`：预先固定原生CF-existing列表前10行，验证输入和候选集一致性。
- `run.py`：直接调用官方EA、greedy_run、random_run_sp；记录并重放删除集合。
- `ours.py`：将联合响应解释器接到原生TGAT；按(node,time)对齐第一层响应，
  再经原模型顶层和读出，最大化削弱原预测的方向性变化。联合集合在选择后评分。
- `cody_bridge.py`：官方CoDy树搜索，使用QIEA模型/候选集和明确的删除上限适配；
  temporal策略、max_steps=200。它不是CoDy论文原框架的完全复现。
- `audit.py`：新建模型独立重放所有解释、核对来源与预算，并检查CoDy在上限不
  生效时与原生temporal搜索的轨迹相同。
- `PROTOCOL.md`：运行前的协议；此前失败输出保留，不覆盖历史实验。

## 指标与方法边界

Fidelity为 `100*(p_full-p_deleted)`，单位是概率百分点；越大越好，不取绝对值、
不截断负值。这10个目标原预测均为存在。删除遵循QIEA原生preserve-list行为：
recent-K之后过滤、保留项压紧、空位padding、不回填旧事件。

QIEA、GreeDy、Random搜索核心保持原样。Random原生实现是500次随机搜索取最好，
不是单次随机删除。GreeDy的预算取round，QIEA取floor；**这10个样本上两者相同**，
跨目标扩展时必须重新核对。CoDy可能更早找到较小的翻转集合，因此保留实际数量。

TGNNSHAP(Event)仍在比较名单，但其原生feature/timing均值填补尚未接到QIEA模型。
不能用普通KernelSHAP替代并称其为TGNNSHAP native；旧宿主分数也不能搬进本表。

## 运行

在项目根目录，使用已验证环境
`/home/chenruizhang/.conda/envs/TemGX/bin/python`，并设置
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1`。
输入输出目录必须新建，防止覆盖实验。示例（以新目录替换占位符）：

```bash
python explore_outputs/tgnn_sota_comparison/qiea_native/prepare.py --output NEW_RUN
python explore_outputs/tgnn_sota_comparison/qiea_native/run.py --method qiea --plan NEW_RUN/plan.json --output NEW_RUN/qiea
```

`--method`还支持`ours`、`greedy`、`random`。CoDy入口为`cody_bridge.py`，同样接受
`--plan`和`--output`。本次完整命令见`pilot10.sh`、`cody10.sh`和`execution.json`；
没有后台训练。旧的native_framework及所有撤回报告保持原样，供审计。
