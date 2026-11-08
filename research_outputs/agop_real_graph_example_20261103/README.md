# 用真实 Wikipedia 数据理解 graph 与 memory

本目录使用 NetworkX + Matplotlib，不使用生成式图像。第一张图的所有节点、事件 ID、时间均来自实验使用的 `ml_wikipedia.csv`；第二张图是依据实际模型源码绘制的计算示意，不是测得的 memory 数值或完整执行轨迹。

## 图与数据

- `real_graph_and_events.png` / `.svg` / `.pdf`：真实局部二部图与时间排序的源事件行。
- `memory_update_schematic.png` / `.svg` / `.pdf`：真实事件 141933 对应的消息生成、暂存、GRU 更新路径示意。
- `history_events.csv`：19 条历史事件，保留源文件全部 6 列及数值。
- `target_event.csv`：目标事件 142017，单独存放，不进入历史图。
- `history_multigraph.graphml`：NetworkX 多重图，每条历史事件对应一条 edge，保留重复交互、事件 ID、时间。
- `provenance.json`：完整本地源文件路径、SHA-256、抽取规则。
- `draw_example.py`：可复现绘图脚本。

这里“源数据”是本项目实际使用的预处理数据，包含匿名 ID，不是带 Wikipedia 用户名和文章标题的原始日志。完整文件有 157474 条事件，8227 个用户、1000 个页面。memory 是训练模型维护的状态，不是 CSV 中自带的一列；本图不虚构 memory 数值。

复现：安装 `networkx matplotlib pandas`，然后运行 `python draw_example.py`，即可用附带的真实行重画。要从完整数据重新抽取，运行 `python draw_example.py --source-csv /path/to/ml_wikipedia.csv`。

抽取固定实验中的第一个 case：用户 500、页面 8735、目标时间 2346411 秒；历史固定为前 142000 行。分别取两端最后 10 次历史交互，按 event ID 去重后得到 19 行。历史图有 8 个用户和 3 个页面。图中为了可读性，把相同节点对画成一条标有事件数量的线；GraphML 和 CSV 保留全部重复事件。这是直接邻域展示，不是完整的 depth-5 候选集。

例如：141933 是用户 500 与页面 8735 的交互；141997 是用户 7662 与同一页面的交互；随后预测目标 142017（500, 8735）。页面自己的 memory 使不同用户的交互可能通过共享页面影响后续预测，但仅凭图不能判断影响的符号和大小。

## 两种导数回答不同问题

现有 AGOP：`g = d target_logit / d current_node_memory`。它测量预测如何读取当前状态。固定其他状态，在不同 partner 查询上平均 `g g^T`，得到该节点的 172×172 矩阵。当前 memory 被 detach，因此不穿过历史更新链。这个定义对“预测敏感方向”是合理的，但不能单独说明长期信息保留、传播和遗忘。

用户提出的导数：`J = d output_memory / d input_memory`，测量状态转移。这适合研究哪些输入扰动被传递、衰减或放大。对一个完整的、把消息生成也纳入的更新映射，还应区分自身输入块 `d m_u_new / d m_u_old` 与伙伴输入块 `d m_u_new / d m_v_old`。只把 message 固定而计算 GRU 的 hidden-to-hidden Jacobian，得到的是一个局部偏导，不包含 message 内 memory 的路径。

当前原生实现按 100 条全局事件分批、使用 last-message 聚合、在 batch 开始应用待处理消息。一个节点同一批可能发生多次交互，不能把每条原始事件当成一次独立 GRU 更新。消息生成时的 memory 与消费消息时 GRU 的 hidden state 是不同计算位置，必须明确干预点及哪些输入固定。

对跨 batch 的精确传播，可定义完整状态 S（包括 memory、pending messages 等）及固定事件输入下的转移 `S_(b+1)=F_b(S_b)`。于是 `d z / d S_a = (d z / d S_B) J_(B-1)...J_a`。如果只跟踪一个节点，必须纳入跨节点路径，不能只连乘该节点的自身 Jacobian。实现时还需绕开原生 `.data`/detach 对计算图的截断，并保持原生前向数值与 batch 边界不变。

对 memory-output Jacobian 构造 `E[J^T J]`，研究的是输入方向上的平均局部状态敏感性。大的状态响应不保证 target 预测也敏感；若目标是解释预测，应再接上 prediction readout 梯度。它也不自动等于自然历史上的信息量或可恢复性。

建议的最小后续诊断（本次未运行新的 Jacobian 实验）：先在固定 checkpoint 的真实状态上检查一个实际更新，分别算自身、伙伴、固定 message 的 GRU hidden Jacobian，以等范数扰动和中心差分验证；再按真实更新依赖延伸到 1/2/5 层，并测对 target logit 的影响。这样能区分状态保留与预测使用，不先扩大成大规模研究。

## 对之前 past 说法的澄清

5 是构造解释候选时的 memory 依赖回溯深度，不是模型只记住 5 次更新；2000 是最后一段全局事件的追踪窗口，不是模型历史的总长度，也不是所有候选事件 ID 的硬截断。原生记录可含窗口开始时已暂存的旧消息，直接邻域从整个 prefix 查询，所以本图中有早于最后 2000 行的事件。完整参考 memory 来自历史 prefix 的 replay。最新 geometry-only 实验用前 140000 行，事件解释实验用 142000/146000/150000 三个 cutoff。

## 证据与验证

本地参考提交：`6e411f1`（在相邻 `old-camel` 工作目录）。参考文件：

- `explore_outputs/agop_geometry_explainer_v1/CASES.json`：目标事件。
- `explore_outputs/agop_geometry_explainer_v1/core.py`：邻域、depth-5 候选构造、memory 梯度。
- `explore_outputs/agop_mem_native_v1/native.py`：模型维度、批次重放。
- 原生 MemExplainer `model/tgn.py:get_raw_messages`：消息拼接自身/伙伴 memory、边特征、时间编码。
- 原生 `modules/message_aggregator.py` 与 `modules/memory_updater.py`：last 聚合与 GRU 更新。

绘图导出时逐行核对 CSV 与源文件的数值完全一致，检查 target 未进入历史、所有历史时间早于 target、NetworkX 图满足二部图且 edge 数等于事件数；另存 audit.json。无需训练或模型推理。

概念参考：[TGN 作者说明](https://emanuelerossi.co.uk/tgn/)，[原论文](https://arxiv.org/abs/2006.10637)。上述对本实验的判断以实际本地代码为准。
