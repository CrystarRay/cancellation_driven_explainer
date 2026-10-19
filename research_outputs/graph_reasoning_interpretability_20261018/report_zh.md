# Graph Reasoning 与 Graph Interpretability：研究版图、证据与开放问题

调研截止：2026 年 10 月 18 日。面向正在了解研究方向、希望做模型与论文创新的研究者。

配套：[77 篇分类文献导读](https://chatgpt.com/space/page_4ca26fdc63cc81919d69038311cd01be)。本次对 16 篇额外核读了正文相关部分，其余以摘要与出版信息核查为主。

这份报告分别梳理两个领域，再讨论已经存在的交叉研究。不会把 graph、RL、latent reasoning、interpretability 自动拼成一个选题，也不把所有图预测任务都称为 reasoning。

**阅读方式：**先读第 1、2、5、8 节建立地图；想了解具体工作，读第 3、4、6、7 节；准备判断论文或形成研究问题，读第 9—12 节；第 13 节用数学例子解释关键区别。配套文献导读提供论文入口、阅读深度和需要核查的限制。

**证据范围：**优先使用论文原文、正式会议论文集、作者项目与代码页面。对一部分关键论文核读了方法、假设、实验或附录；其他论文用于定位路线，主要核对摘要与出版信息。下载全文不等于逐页精读。本次没有复现实验，没有开展穷尽式系统综述，也没有进行引用量或投稿量统计。“活跃”“成熟”“值得关注”均为基于所列工作的定性判断，不是量化热度排名。近期预印本与 workshop 工作会单独标明。

## 1. 首先建立正确的地图

### 1.1 Graph reasoning 不是一个统一任务

同样是“给模型一个图，让它推理”，至少存在以下六种不同研究目标。

| 路线 | 实际希望模型做什么 | 常见输出 | 关键成功标准 |
|---|---|---|---|
| Neural algorithmic reasoning，NAR | 学会执行、组合或迁移算法步骤 | 距离、前驱、访问状态、算法轨迹 | 更大、更深、不同结构上仍正确 |
| Neural combinatorial optimization，NCO | 找高质量解，或改善求解器决策 | 路线、匹配、独立集、分支选择 | 可行性、最优差距、总运行时间 |
| Knowledge graph reasoning | 在不完整关系知识上推断、回答逻辑查询 | 缺失关系、答案实体集合 | 排序/查询质量、组合与跨图迁移 |
| LLM graph reasoning | 理解图描述，执行或设计图算法 | 答案、路径、证明、程序 | 结构理解、计算正确性、分布外泛化 |
| Graph-supported retrieval and QA | 用关系结构组织和检索回答所需证据 | 文档、子图、引用与自然语言答案 | 检索质量、回答质量、成本与溯源 |
| Relational planning / RL | 利用对象关系或状态转移结构作决策 | 动作、计划、搜索启发式 | 成功率、规划深度、交互与搜索成本 |

这六条线相互借鉴，但研究动机不同。最短路已有高效精确算法，训练一个网络模仿它的意义，通常在于研究泛化、把算法知识接入感知模型或迁移到未知环境。组合优化则常面对昂贵求解、实时约束、反复出现的实例分布，近似策略也有直接价值。知识图谱中的缺失信息又使“在已知图上运行精确查询”不再足够。

代表入口：[CLRS](https://proceedings.mlr.press/v162/velickovic22a.html)、[学习组合优化](https://arxiv.org/abs/1704.01665)、[NBFNet](https://arxiv.org/abs/2106.06935)、[G1](https://arxiv.org/abs/2505.18499)、[GFM-RAG](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33ca0b1102b54c191a9a45a05adafaf4-Abstract-Conference.html)、[XLVIN](https://arxiv.org/abs/2110.05442)。

### 1.2 “Graph”在论文中也有不同角色

阅读新论文时，先判断图究竟是什么。

- **输入图：**道路、分子、知识图谱、算法实例。
- **模型计算图：**神经元、attention head、消息传递模块之间的计算依赖。
- **环境或搜索图：**状态、动作及转移，可能只部分可观测。
- **推理过程图：**把候选思路和它们的组合关系画成图。

这四者不能互换。Graph of Thoughts 把思路组织成图，并不因此证明模型能理解任意输入图；一个 GNN 的输入边解释，也不等于找到了它内部实现算法的神经电路。[Graph of Thoughts](https://arxiv.org/abs/2308.09687)、[MINAR](https://arxiv.org/abs/2602.21442)。

### 1.3 Graph interpretability 的核心问题是“解释什么”

| 解释对象 | 问题 | 典型结果 |
|---|---|---|
| 输入依据 | 哪些节点、边、特征影响了这次预测？ | 子图或重要性分数 |
| 结构交互 | 哪些组合共同起作用，是否存在冗余或协同？ | 路径、walk、高阶 interaction |
| 可读概念 | 模型是否依赖环、官能团、社区、结构角色？ | 概念、原型、规则 |
| 决策变化 | 改变什么可以让模型改变答案？ | 反事实图编辑 |
| 内部机制 | 模型实际用哪些中间量和运算得到答案？ | 表示假说、计算电路、可执行算法 |

这张表意味着：**“做 interpretable graph learning”不必等于再做一个子图 explainer。**解释也可以是一个被干预实验支持的算法机制、一套可验证的规则，或一项揭示现有解释指标失效条件的研究。

## 2. 截至 2026 年，哪些方向在发生实质变化？

这里用“近年出现了什么新研究对象”判断活跃性，而不是按标题中的 LLM 或 RL 数量排序。

| 方向 | 近年的明显变化 | 当前最值得追问的地方 | 我的判断 |
|---|---|---|---|
| NAR 泛化 | 从平均 benchmark 分数，走向离散状态、可学习条件和验证 | 学到稳定算法，还是只拟合训练轨迹？ | 延续性强，技术问题深 |
| LLM 图推理 | 从编码/prompt/SFT，扩展到可验证奖励 RL、主动访问图和代码工具 | 能力来自模型、训练分布还是外部求解器？ | 快速发展，评测非常重要 |
| 跨知识图谱推理 | 从固定实体/关系表，走向新关系词表与跨图迁移 | 哪些关系结构可以迁移，语义差异如何处理？ | 明确的模型研究主线 |
| 图检索与 QA | 图从预处理组件变为可训练、可迁移的检索结构 | 图结构相对于文本检索的独立增益在哪里？ | 应用牵引强，系统因素多 |
| 解释的可靠评测 | 从一个 fidelity 数值，走向扰动语义、分布偏移、充分性/必要性 | 我们究竟在测模型依赖还是输入破坏？ | 基础问题仍未解决 |
| 规则与交互解释 | 从独立边分数，走向组合贡献、可落地概念和全局规则 | 解释是否真正对应数据中的结构？ | 有清晰的数学与建模空间 |
| Graph mechanistic interpretability | 从 attention/embedding 可视化，走向电路、干预和算法重建 | 机制是否可证伪，是否解释 OOD 行为？ | 较早期，证据标准尚在形成 |

这些判断的近期锚点包括 [Discrete NAR，ICML 2025](https://proceedings.mlr.press/v267/rodionov25a.html)、[Which Algorithms Can GNNs Learn?，ICML 2026](https://proceedings.mlr.press/v306/wittig26a.html)、[G1，NeurIPS 2025](https://arxiv.org/abs/2505.18499)、[GRASP，ICML 2026](https://proceedings.mlr.press/v306/guo26t.html)、[GraphSHAP-IQ，ICLR 2025](https://arxiv.org/abs/2501.16944)、[LogicXGNN，ICLR 2026](https://arxiv.org/abs/2503.19476)，以及目前以预印本形式公开的 [MINAR，2026](https://arxiv.org/abs/2602.21442)。

“已经成熟”也不等于不值得研究。例如局部子图解释已经有丰富的方法库，新工作需要更具体的增量：新的解释对象、真实限制、可验证性质，或能够改变后续决策的用途。单纯再换一个 mask 优化器，通常很难说明它为什么重要。这是研究判断，不是对整个路线的否定。

## 3. Graph reasoning：六条研究路线逐一拆开

### 3.1 Neural algorithmic reasoning：模型学到了什么算法？

**基本设定。**把算法状态表示为节点、边或全局变量；encoder 将状态编码，processor 反复执行消息传递，decoder 输出下一步状态或最终答案。训练可以提供算法中间状态，即 hints，也可以只有输入输出。典型任务有 BFS、Bellman–Ford、DFS、最小生成树及其他动态规划任务。[Neural Execution of Graph Algorithms](https://arxiv.org/abs/1910.10593)、[CLRS](https://proceedings.mlr.press/v162/velickovic22a.html)。

为什么偏爱 GNN？节点置换等变、共享局部更新、可变大小输入，确实与不少算法结构相符。但“结构上能够表示某个算法”“有限样本可以学到它”“优化真的找到了它”“任意长执行仍正确”是四个不同命题。GIN/Weisfeiler–Lehman 一类表达能力分析主要解决其中一部分问题，不能直接替代训练与泛化分析。[How Powerful are GNNs?](https://arxiv.org/abs/1810.00826)、[Graph Neural Networks are Dynamic Programmers](https://arxiv.org/abs/2203.15544)。

**大家主要在研究五件事。**

1. **算法对齐。**聚合运算、消息方向、更新顺序是否匹配目标计算？例如 min/max 与最短路更新的关系，以及 flood/echo 式调度。
2. **稳定执行。**连续隐状态经过更多轮迭代后会不会漂移、饱和、进入训练时没见过的范围？
3. **跨任务共享。**一个 processor 是否能复用搜索、比较、更新等基本计算，而不只是记住任务相关性？
4. **监督与学习条件。**哪些 hints 有帮助；需要怎样的训练实例覆盖；哪些算法根本超出当前架构？
5. **从算法沙盒迁移。**学到的 processor 能否进入语言、感知、规划流程并带来独立价值？

代表路线分别可看 [Flood and Echo Net](https://arxiv.org/abs/2310.06970)、[Latent Space Representations of NAR](https://proceedings.mlr.press/v231/mirjanic24a.html)、[A Generalist Neural Algorithmic Learner](https://proceedings.mlr.press/v198/ibarz22a.html)、[Which Algorithms Can GNNs Learn?](https://proceedings.mlr.press/v306/wittig26a.html)、[TransNAR](https://arxiv.org/abs/2406.09308)。

**真正困难的泛化不是一个“更大图”按钮。**节点数、直径、最大度数、权重范围、需要的执行轮数、分支数、结构分布可以独立变化。更多节点可能只是增加与答案无关的部分；一个较小但深链或高分支的图反而更难。必须知道测试究竟改变了哪个因素。

**CLRS 后还能研究什么？**CLRS 提供了共享任务接口，但稠密表示、特定生成器和平均分并不覆盖所有算法行为。SALSA-CLRS 明确把稀疏性与可扩展执行纳入 benchmark。一个模型在 CLRS 表格上提高，并不能自动回答它是否学会了正确不变量、是否可验证，以及在别的图分布上是否有效。[SALSA-CLRS](https://arxiv.org/abs/2309.12253)。

还要关注训练数据的结构约束：Hint-ReLIC 构造不改变目标算法下一步的输入变化，并要求模型保持对应不变性。这说明“让模型学到算法”可以从数据与训练目标切入，不只有更换网络结构。[Neural Algorithmic Reasoning with Causal Regularisation，ICML 2023](https://proceedings.mlr.press/v202/bevilacqua23a.html)。

### 3.2 Neural combinatorial optimization：学会求解，或者学会帮助求解

这条线通常不要求模型逐步复现指定算法。主要形式是：直接构造解；反复改进已有解；预测边/节点的选择概率后解码；或者学习搜索、分支、切割等求解器组件。RL、模仿学习和生成模型都能参与。

早期图嵌入加 RL 工作展示了学习贪心选择的路径；Gasse 等将 MILP 表示为变量—约束二部图，用 GNN 模仿强分支决策；DIFUSCO 则把组合解表示为离散变量并使用扩散生成。[Learning Combinatorial Optimization Algorithms over Graphs](https://arxiv.org/abs/1704.01665)、[Exact Combinatorial Optimization with GCNs](https://arxiv.org/abs/1906.01629)、[DIFUSCO](https://arxiv.org/abs/2302.08224)。

这里要区分两种“正确”：学习模块可能只是提供启发式，而最终精确性来自完整求解器的搜索与证明机制；直接生成的解则需要单独检查约束可行性。比较时必须把预处理、采样次数、解码、局部搜索和硬件时间算进去。只报神经网络 forward 时间，无法说明它比传统求解器更有用。

**当前持续成立的问题：**跨规模/跨约束迁移；训练分布与实际实例不匹配；质量与延迟权衡；如何与成熟求解器协作。这条路线与工业优化连接直接，但需要理解具体优化问题与强基线，不能仅靠替换一个 GNN backbone。

NAR 与优化也有已存在的交叉：Primal-Dual NAR 以原始—对偶变量的二部图对齐近似算法，说明算法学习的研究对象已经超出精确的多项式时间算法。[Primal-Dual Neural Algorithmic Reasoning，ICML 2025](https://arxiv.org/abs/2505.24067)。

### 3.3 Knowledge graph reasoning：关系推理、逻辑查询与跨图迁移

知识图谱推理至少要拆成三类：预测一条缺失关系；回答含多个关系和逻辑操作的查询；在新实体甚至新关系词表上迁移。

**几何查询表示。**Query2Box 用区域表达答案集合，BetaE 用分布表示并扩展逻辑操作。这里的研究对象是如何让关系投影、交集、并集或否定在表示空间中可组合。论文使用“逻辑操作”不代表模型已成为对所有一阶逻辑语句都可靠的定理证明器；要看实际查询模板与训练/测试划分。[Query2Box](https://arxiv.org/abs/2002.05969)、[BetaE](https://arxiv.org/abs/2010.11465)。

**图上的可微关系传播。**NBFNet 从路径聚合视角构造关系推理网络；GNN-QE 将神经关系投影与模糊逻辑操作组合，允许观察中间答案集合。输出一条高分路径是有价值的证据，但路径是否充分解释预测，仍需额外干预验证。[NBFNet](https://arxiv.org/abs/2106.06935)、[GNN-QE](https://proceedings.mlr.press/v162/zhu22c.html)。

**跨图模型。**ULTRA 用关系之间的交互结构构造可迁移表示，面向未见实体与关系词表；UltraQuery 把这种迁移能力进一步用于逻辑查询。这比只在同一个 KG 上随机留出三元组更接近基础模型问题。[ULTRA](https://arxiv.org/abs/2310.04562)、[UltraQuery](https://arxiv.org/abs/2404.07198)。

**真正的难点。**同样的结构模式在不同领域可能有不同语义；不完整图中的否定和“没有观察到”不能简单等同；inverse-relation 泄漏、查询模板重合、负样本与 filtered ranking 协议会影响结论。要分别测试新实体、新关系、新查询组合和新领域，不能把它们统一称为 zero-shot。

**另一支重要传统是规则归纳与系统性关系推理。**Neural LP 学习可组合逻辑操作与规则；CLUTRR 通过关系故事测试未见规则组合；When No Paths Lead to Rome 进一步指出，仅靠关系路径组合的 benchmark 会遗漏更复杂的关系推理。这条线关注变量绑定、组合规则与跨结构系统泛化，不宜缩减成 shortest path 或普通 link prediction。[Neural LP](https://arxiv.org/abs/1702.08367)、[CLUTRR](https://aclanthology.org/D19-1458/)、[When No Paths Lead to Rome，NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/167856a2bb094d44872c4a992bad49d0-Abstract-Datasets_and_Benchmarks_Track.html)。

### 3.4 LLM graph reasoning：读图、计算、设计算法与调用工具

这条路线内部也有四种不同能力：

| 能力 | 示例 | 最容易混入的因素 |
|---|---|---|
| 结构解析 | 从边列表识别邻居与方向 | 编码格式、节点名、位置偏差 |
| 内部执行 | 在上下文中完成多跳路径搜索 | token 预算、重复计算、训练中的捷径 |
| 算法设计 | 理解新问题，构造可执行解决方案 | 竞赛题记忆、代码能力、测试覆盖 |
| 工具策略 | 决定访问哪些邻居、运行什么程序 | 工具提供的计算能力、访问预算 |

Talk like a Graph 说明图编码本身会影响表现；GraphWiz 探索指令与偏好训练；G1 利用可程序验证的图任务做 RL；GRASP 进一步把邻域查询和代码执行纳入交互流程。[Talk like a Graph](https://arxiv.org/abs/2310.04560)、[GraphWiz](https://arxiv.org/abs/2402.16029)、[G1](https://arxiv.org/abs/2505.18499)、[GRASP](https://proceedings.mlr.press/v306/guo26t.html)。

**RL 在这里为何有吸引力？**图任务容易生成大量不同实例，路径、匹配或集合答案可以用程序检查，也容易控制问题结构。但这些优点不自动保证训练目标正确：结果奖励可能偏爱容易获得成功的任务，非唯一答案不能用单一字符串匹配，优化过程也可能主要改善格式或工具使用。

**另一条变化是从“算一道给定图题”转向“设计图算法”。**GraphAlgorithm 使用程序竞赛式问题和测试用例，Simple-RTC 将算法思考与程序执行分开；GraphEval36K 也通过程序测试评估图问题求解。这类任务有意义，但应明确结论是“模型和执行环境组成的系统能解决问题”，而不是“网络内部实现了同一个算法”。[GraphAlgorithm，2025 预印本](https://arxiv.org/abs/2509.24260)、[GraphEval36K，Findings NAACL 2025](https://aclanthology.org/2025.findings-naacl.452/)。

**尚未解决的核心问题：**结构改变后的稳健性；真正需要深搜索的训练分布；工具访问的效率；对新算法组合的泛化；RL 提升背后的具体机制。报告后面会给出有区别力的评测方法。

### 3.5 GraphRAG 与 graph-grounded QA：图帮助系统找到什么证据？

原始 GraphRAG 的重要设定是对文档集合做全局、面向查询的总结：实体图、社区与社区摘要帮助回答跨文档主题问题。它并不是通用“图算法求解模型”。G-Retriever 研究文本属性图上的检索与问答；GFM-RAG 进一步研究可跨图/数据集使用的神经检索模型。[GraphRAG](https://arxiv.org/abs/2404.16130)、[G-Retriever](https://arxiv.org/abs/2402.07630)、[GFM-RAG](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33ca0b1102b54c191a9a45a05adafaf4-Abstract-Conference.html)。

另一些方法让 LLM 逐步遍历 KG，或者直接约束生成路径必须存在于图中。Think-on-Graph 属于前者；Graph-constrained Reasoning 用 KG-Trie 约束解码，属于后者。[Think-on-Graph](https://arxiv.org/abs/2307.07697)、[Graph-constrained Reasoning](https://proceedings.mlr.press/v267/luo25t.html)。

**这里有三个不同的可靠性问题：**知识图谱是否真实且完整；检索到的证据是否足以支持答案；生成器是否真的依据这些证据作答。约束路径合法能解决其中一部分，不能自动保证世界事实正确，也不能证明展示的证据就是模型内部实际依赖。

**有研究价值的比较**应保持文本证据量、语言模型、token 预算尽量一致，加入强文本检索与多跳检索基线，再测试图结构或关系类型被破坏时性能如何变化。否则收益可能来自额外上下文、实体抽取或更长计算，而不是图推理本身。这是实验设计建议。

### 3.6 Relational RL 与 planning：图可以表示世界，也可以表示搜索

“RL 上的 graph reasoning”有两种典型设定：用对象及关系表示当前状态，让策略迁移到不同对象数量；或者将状态及转移组成显式/潜在图，在其上规划。它们与“给 LLM 的图题答案打奖励”不是同一条研究线。

XLVIN 将神经算法推理器用于潜在转移结构上的规划；World Model as a Graph 使用图组织可达关系与规划；2026 年的 Learning to Search and Searching to Learn 研究关系模型、搜索和学习之间的循环。[XLVIN](https://arxiv.org/abs/2110.05442)、[World Model as a Graph](https://arxiv.org/abs/2011.12491)、[Learning to Search and Searching to Learn](https://arxiv.org/abs/2605.25720)。

**核心变量**是状态表示质量、转移模型误差、规划范围、搜索成本和策略泛化。一个好的 latent state prediction loss 不一定产生可规划的世界模型；一个策略成功率提升也不说明它显式执行了搜索，需要另设分析。

### 3.7 与其他图学习方向的边界

动态图、几何/分子图、场景图、超图都可以承载 reasoning，但它们首先描述数据结构或应用领域。Graph foundation model 首先描述跨任务/跨域复用的目标；causal discovery 首先研究因果结构识别。它们都可能与本报告有关，但不应全部收编成同一种 graph reasoning。

尤其是 **latent reasoning**：连续状态可以是执行介质，GNN 的隐状态也天然连续；但“在 latent space 中计算”本身不足以构成新的图推理贡献。还要说清状态表示什么、执行什么运算、怎样停止、如何验证泛化。本报告只在它与图算法或机制理解直接相关时讨论。

## 4. Graph interpretability：主要方法到底在解释什么？

### 4.1 局部归因与子图解释

最常见问题是：对一个已训练模型的某次预测，找一个小的边集、节点集或特征集，让保留它后预测尽量不变。

| 代表方法 | 基本思路 | 阅读时要区分的点 |
|---|---|---|
| GNNExplainer | 优化图结构与特征 mask，保留预测相关信息 | 优化出的软 mask、离散子图与原模型输入不完全一样 |
| PGExplainer | 训练参数化解释器，从表示预测边 mask | 共享解释器提高摊销效率，不等于得到了全局符号规则 |
| GraphMask | 学习逐层消息的门控，识别可移除消息 | 一条输入边可能在不同层承担不同作用 |
| SubgraphX | 用搜索寻找子图，以 Shapley 思路评价贡献 | 搜索预算、联盟定义、背景图决定含义与成本 |

原文入口：[GNNExplainer](https://arxiv.org/abs/1903.03894)、[PGExplainer](https://arxiv.org/abs/2011.04573)、[GraphMask](https://arxiv.org/abs/2010.00577)、[SubgraphX](https://proceedings.mlr.press/v139/yuan21c.html)。GNNExplainer 也讨论了多实例/类别层面的扩展，因此不能把整篇论文简化成只支持单实例。

**这类方法的价值**是帮助发现输入依赖、错误相关性，或提供有限可视化线索。**其边界**是：一个能保留预测的子图，通常没有说明每层如何计算、为什么会泛化，或者该结构是否在现实世界中导致标签。这里不应要求它回答所有问题，但也不能把局部归因包装成完整机制。

### 4.2 路径、walk 与高阶交互

只给每条边一个分数可能丢失组合逻辑。假设路径必须同时包含两条边才连通，两条边的联合贡献并不能由独立分数完整表达；反过来，若有两条替代路径，删除其中一条可能完全不影响答案。

GNN-LRP 用 relevant walks 表达高阶贡献；MAGE 的 structure-aware interaction index 考虑图结构与组合交互；GraphSHAP-IQ 利用 GNN 感受野结构计算 Shapley interactions。[GNN-LRP](https://arxiv.org/abs/2006.03589)、[MAGE](https://proceedings.mlr.press/v235/bui24b.html)、[GraphSHAP-IQ](https://arxiv.org/abs/2501.16944)。这里的 MAGE 指 Myerson–Taylor 路线，不是另一篇同名的 motif generation 工作。

这条路线的数学问题很明确：联盟如何定义、连通性如何进入公理、什么交互阶数有意义、如何利用架构减少计算。但结果仍依赖 masking/baseline 所定义的“游戏”，不是脱离这些选择后的唯一客观重要性。

**Link prediction 的解释应单独考虑。**解释节点对之间的预测，不等于分别解释两个节点。PaGE-Link 用连接目标节点对的路径组织异构链接预测的解释，提供了推荐、关系推断场景中的另一种解释单位。[PaGE-Link，WWW 2023](https://arxiv.org/abs/2302.12465)。

### 4.3 自解释模型与 invariant rationale

与固定模型再做 post-hoc 解释不同，这类方法把选择依据纳入训练。GSAT 用随机注意力和信息瓶颈思想约束信息选择；DIR 与 CIGA 从跨分布稳定性出发寻找有用结构。[GSAT](https://arxiv.org/abs/2201.12987)、[DIR](https://arxiv.org/abs/2201.12872)、[CIGA](https://arxiv.org/abs/2202.05441)。

这种设定允许直接修改模型的信息通道，因此有机会设计更强性质。但“模型输出了一个 rationale”不意味着预测只依赖它：mask 的产生过程、残余特征、消息穿过被排除节点、软权重等都可能携带额外信息。必须检查完整计算流程，而不只是看最终选出的边。

同时要区分两个目标：忠实解释当前模型的依赖；训练一个依赖正确或稳定因素的模型。一个模型可能忠实地使用了错误捷径；一个符合人类先验的子图，也可能根本不是当前模型的实际依据。关于模块化结构与充分性的具体问题，可看 [Reconsidering Faithfulness](https://arxiv.org/abs/2406.15156)。

### 4.4 概念、原型与全局规则

这里希望跨实例回答“模型一般遵循什么模式”，比逐边热力图更接近人类使用结构知识的方式。

- **原型：**ProtGNN 用与原型的相似性支持预测，原型需要能对应可理解的实例或子结构。
- **生成模式：**GNNInterpreter 生成模型偏好的类别级图模式，帮助理解模型响应。
- **概念计算：**Algorithmic Concept-Based Explainable Reasoning 将可读概念放入算法推理流程，并提取逻辑形式。
- **规则落地：**LogicXGNN 强调概念和规则最后必须对应实际数据中的有效子结构，并在最终展示的解释上评价 fidelity。

原文：[ProtGNN](https://arxiv.org/abs/2112.00911)、[GNNInterpreter](https://arxiv.org/abs/2209.07924)、[Algorithmic Concept-Based Explainable Reasoning](https://arxiv.org/abs/2107.07493)、[LogicXGNN](https://arxiv.org/abs/2503.19476)。

这条路线的关键权衡是**覆盖率—忠实度—复杂度**。一条极其精确但只覆盖两个样本的规则，与覆盖广但模糊的规则用途不同。概念空间里的分类准确率，也不等于把概念翻译成子图之后仍然正确。还要问：概念集是否人为预设、是否漏掉模型真实使用的计算、生成图是否合法、规则在新分布上是否稳定。

### 4.5 反事实解释

反事实问的是：进行什么小修改，模型会改变答案？CF-GNNExplainer 用图编辑寻找预测变化；D4Explainer 引入生成式机制，研究分布内的反事实与模式解释。[CF-GNNExplainer](https://proceedings.mlr.press/v151/lucic22a.html)、[D4Explainer](https://arxiv.org/abs/2310.19321)。

小编辑不一定可行。例如改变化学键需要满足化学约束；删除金融交易不一定是用户能实施的行动；改变历史事件可能需要重放后续状态。还要区分“让预测器改变输出”和“改变现实结果”：后者需要额外因果与行动假设。

好的评价应同时报告预测改变率、编辑成本、有效性、多样性和可行性。仅以最少删边为目标，容易产生数学上小、实际无意义的反事实。

### 4.6 动态图与复杂图结构

动态模型的解释不仅涉及“哪条边”，还涉及“何时发生、之前记忆是什么、事件顺序如何改变状态”。TempME 用时间 motif 解释 temporal GNN，是时间与结构共同作为解释单位的例子。[TempME](https://papers.neurips.cc/paper_files/paper/2023/file/5c5bc3553815adb4d1a8a5b8701e41a9-Paper-Conference.pdf)。

如果删去历史事件却保留由该事件形成的 memory，再把结果称为反事实，就可能混淆干预对象。异构图需要区分关系类型，几何图需要处理坐标对称性，超图可能需要解释多元关系。它们确实带来额外研究问题，但不能只把静态 mask 原封不动移植后就宣称解决了新解释语义。

## 5. 解释是否可靠：比方法名字更重要的六个问题

### 5.1 充分性与必要性不是同一个指标

设模型为 `f(G)`，解释为 `S`。直观上：

- **充分性：**只保留 S，或者改变其余部分后，相关输出是否仍可保持？
- **必要性：**删除或改变 S，输出是否受到影响？

这两句话仍需指定具体干预与度量。保留一个最短路可能足以说明连通，但存在其他路径时，它未必是必要的。一个包含很多无关边的大集合也可能拥有很高的删除影响。因此不同指标不能自动互相代替。[GraphFramEx](https://proceedings.mlr.press/v198/amara22a.html)。

不同论文对 `Fid+`、`Fid−` 的定义、方向、归一化并不总一致。比较时要写出公式和“越大/越小越好”，不能只比较名称。

### 5.2 删除子图可能测到分布偏移

训练时从未见过的断裂分子、孤立节点或异常度数，可能让模型失效。此时预测下降既可能来自删掉了关键依据，也可能来自输入被破坏到模型不会处理的区域。Robust Fidelity 专门分析这个问题；分布内 proxy graph 工作也试图改善解释所用的扰动。[Towards Robust Fidelity](https://arxiv.org/abs/2310.01820)、[Generating In-Distribution Proxy Graphs](https://proceedings.mlr.press/v235/chen24bd.html)。

必须明确：删除真实边、把 message 乘零、用 baseline 替换节点特征、重新计算度归一化，是四种不同操作。声明一种操作“合理”需要任务依据。生成模型可以改善有效性，但它本身也可能有偏，不能把“生成式”视作自动消除 OOD 的证明。

### 5.3 Ground-truth explanation 可能是数据规则，不是模型规则

合成数据在某个 motif 出现时赋予正标签，提供的是生成机制的 ground truth。模型可能学到度数、大小、背景或特征泄漏。一个解释器若忠实揭示这些捷径，可能与 motif ground truth 不一致；反过来，准确圈出 motif 也不能证明它解释了模型。[GraphXAI / Evaluating Explainability for GNNs](https://www.nature.com/articles/s41597-023-01974-x)。

因此最好分别报告：任务相关结构恢复、对模型的忠实度，以及现实有效性。把三者压成一个“explanation accuracy”会隐藏最有研究价值的分歧。

### 5.4 严格忠实与紧凑解释可能存在根本张力

Reconsidering Faithfulness 给出一个容易被误读的结果：在其二分类、单射（injective）GNN、限定扰动和输出距离条件下，严格忠实的解释需要覆盖完整计算邻域，图分类时可能就是整张图。[论文](https://arxiv.org/abs/2406.15156)。

这不是“所有 GNN explainer 都不可能有效”。它说明必须明确容忍多少误差、允许哪些干预，以及是否需要修改模型架构来实现稀疏依赖。严格性质、近似局部解释和人类可读性之间的取舍，本身就是研究问题。

### 5.5 稳定性不应惩罚等价答案

一个对称图可能有两条同样有效的路径。模型或解释器在重新编号后选了另一条，并不必然表示解释不可靠。需要先定义等价关系：节点置换后的解释是否相应变换；多个解是否都满足条件；解释集合是否稳定。

这是从图对称性和非唯一答案得到的方法论要求。特别适用于路径、匹配、motif、prototype 和电路评估。单个 ground-truth mask 与单个 Jaccard 分数可能不足以处理它。

### 5.6 可读性与可行动性需要额外证据

颜色更漂亮、子图更小，不能直接证明用户理解更好。若论文声称帮助科学家发现机制、帮助工程师排错或帮助用户行动，需要对应的任务验证，例如排错成功率、发现的反例、修正后的性能，或适当的人类研究。对纯机制研究则可以采用可执行解释、干预预测和新分布预测，不一定强求用户实验。

## 6. Graph mechanistic interpretability：一个独立且正在形成的研究方向

它的核心问题是：**训练后的模型到底执行了什么计算？**这可以研究 GNN，也可以研究读图的 Transformer。输入是一张图，并不意味着内部算法也必须像传统图算法。

### 6.1 两类模型，两个研究入口

**GNN / neural algorithmic reasoner。**研究隐状态对应什么变量、不同迭代阶段如何演化、哪些参数形成算法电路、多个任务复用哪些组件。Latent Space Representations of NAR 分析表示动态与外推失败；MINAR 将电路发现方法引入算法 GNN。[表示分析](https://proceedings.mlr.press/v231/mirjanic24a.html)、[MINAR](https://arxiv.org/abs/2602.21442)。

**Transformer / LLM 图任务。**研究 token 如何绑定节点与边、attention 是否执行路由、不同层怎样组合路径、是否真正搜索。Stepwise Inference、Transformers Struggle to Learn to Search、Spectral Journey 提供了不同受控设定下的机制研究。[Stepwise Inference](https://proceedings.mlr.press/v235/khona24a.html)、[Learn to Search](https://arxiv.org/abs/2412.04703)、[Spectral Journey](https://arxiv.org/abs/2502.08794)。

### 6.2 证据强度应分层看待

| 证据层级 | 可以支持什么 | 仍不能自动支持什么 |
|---|---|---|
| 可视化/相关性 | 某种结构与激活同时出现 | 模型利用该结构完成任务 |
| Probe 可解码 | 隐状态含有可预测的信息 | 原模型实际使用该信息 |
| 消融/替换/patching | 某部分对特定行为有干预效应 | 唯一机制，或所有分布都同样成立 |
| 可执行机制重建 | 一个具体计算过程能复现行为 | 在未测输入上永远等价 |
| 反例与干预预测 | 假说可以预测什么时候成功、失败、如何修复 | 无条件普适结论 |

这张表是本报告采用的评价框架，不是说每篇论文都必须完成最后一层。探索性可视化有价值，关键是结论与证据匹配。Attention Graphs 提供了理解 graph transformer 策略的观察入口；它与重建并验证一个神经电路的证据类型不同。[Attention Graphs，2025 workshop](https://arxiv.org/abs/2502.12352)。

### 6.3 图场景特有的困难

1. **共享参数与实例计算不同。**同一个 message 函数在许多节点和时刻复用。找到了某个参数子网络，不代表解释了某次预测经过的所有具体图路径。
2. **干预需要对齐。**两个不同大小、不同拓扑的图没有天然的一一对应激活。直接替换可能产生无意义的混合状态。
3. **神经元坐标未必有唯一语义。**分布式表示或基变换可能保留功能；按单个 neuron 命名概念需要谨慎。
4. **正确答案与正确算法不同。**一个电路可能忠实执行捷径；真正有价值的机制解释应预测这种捷径在哪些输入上失败。
5. **受控小模型与大模型之间有距离。**小模型便于追踪计算；它的结论能否迁移到预训练 LLM、深层 GNN 或真实图，需要另做证据。

### 6.4 什么样的机制研究更有说服力？

一个理想的研究链条是：观察明确现象 → 提出两个可区分的计算假说 → 构造它们给出不同预测的图 → 做表示分析和干预 → 用结果决定修改模型、数据或训练目标 → 验证收益。

例如“模型在做 BFS”过于宽泛；“这个 recurrent processor 主要根据迭代步数标记 reached，而没有稳定维护局部可达性不变量”就能提出具体反例。2026 年 10 月的 Premature Floods 预印本提供了与此相关的受控分析，但它很新，本报告只把它作为近期观察入口，不当成已广泛确认的结论。[Fitting Every Hint Is Not Enough](https://arxiv.org/abs/2610.14982)。

## 7. 十三篇关键论文：贡献与边界一起读

以下不按“最好”排序，而是选择能够改变你理解领域方式的工作。对这些论文主要核读了正文的相关段落；不表示逐条复核所有证明或重新运行代码。

### 7.1 Latent Space Representations of Neural Algorithmic Reasoners

**核心贡献：**从隐状态几何和迭代动态解释外推问题，并把分析转化为聚合/状态动态上的修改。它展示了一条有用路线：表示规律可以指导模型改进，不必最终产出子图解释器。

**边界：**特定 processor 与任务上的动态分析，不能直接变成所有 GNN 的统一机制理论。[LoG 论文集，2024](https://proceedings.mlr.press/v231/mirjanic24a.html)。

### 7.2 Discrete Neural Algorithmic Reasoning

**核心贡献：**区分离散状态与连续量，用离散转移和硬选择使部分学习结果能够被检查，推动“泛化很好”走向更可验证的算法行为。

**关键条件：**依赖明确状态设计及监督；有限状态转移验证针对选定算法。文中无 hint 的 BFS 未达到完美验证表现，硬选择也不能直接完成任意邻域平均。不要读成整个 CLRS 已获无条件正确保证。[ICML 2025](https://proceedings.mlr.press/v267/rodionov25a.html)。

### 7.3 Which Algorithms Can Graph Neural Networks Learn?

**核心贡献：**把问题从表达能力推进到学习与泛化的充分条件，并研究架构限制。

**关键条件：**定理涉及函数类、可控的 Lipschitz 性、覆盖训练集及达到规定误差的学习结果；不是保证任意 SGD 都学会算法。其 Bellman–Ford 实验包含固定少量步骤，不能直接外推为任意长运行已解决。[ICML 2026](https://proceedings.mlr.press/v306/wittig26a.html)。

### 7.4 Transformers Struggle to Learn to Search

**核心贡献：**指出简单随机 DAG 生成器可能大量产生浅 lookahead 样本，设计平衡分布后研究模型真正的搜索计算。

**边界：**结论来自受控 Transformer、表示与训练设定。最值得借鉴的是难度定义和机制检验，不是把标题理解为“Transformer 永远不会搜索”。[ICLR 2025](https://arxiv.org/abs/2412.04703)。

### 7.5 G1

**核心贡献：**构建多任务、可验证的图推理训练环境，用 RL 提升 LLM 表现，并研究迁移。

**值得细读：**不同难度的收益并不均匀，奖励与任务混合影响结果；SFT warm-up 也是变量。主实验使用多卡训练，不能因为验证器便宜就假设整套 RL 很便宜。[NeurIPS 2025](https://arxiv.org/abs/2505.18499)。

### 7.6 GRASP

**核心贡献：**让模型主动查询图并执行代码，分阶段训练从完整图描述转向只提供 Graph ID 的交互设定。

**边界：**需要分离工具可用性和 RL 的增益；“百万节点”展示涉及图采样，不等于对百万节点图完成任意精确全局推理。比较对象应有相同工具权限和预算。[ICML 2026](https://proceedings.mlr.press/v306/guo26t.html)。

### 7.7 GraphFramEx

**核心贡献：**将解释目的与评价关系明确化，强调不同使用需求对应不同评价。

**边界：**其具体经验排名与数据、模型及节点分类设定有关，不能概括成某一种解释器永久最好。特别适合作为阅读新 explainer 之前的检查框架。[LoG 2022](https://proceedings.mlr.press/v198/amara22a.html)。

### 7.8 Reconsidering Faithfulness

**核心贡献：**说明扰动分布和距离函数会改变 faithfulness 的含义与方法排名，并分析严格忠实与架构之间的关系。

**阅读重点：**先读指标定义与定理假设，再看“faithful explanations are uninformative”一类强措辞。它挑战的是无条件使用某些目标，而不是所有实用解释。[ICLR 2025](https://arxiv.org/abs/2406.15156)。

### 7.9 GraphSHAP-IQ

**核心贡献：**利用消息传递的局部性，让高阶 interaction 的精确计算依赖感受野结构。

**关键条件：**主要精确结果要求线性的全局 pooling 与输出层；复杂度仍可能对感受野大小呈指数增长。不能概括成“任意深 GNN 的所有交互都可高效精确计算”。[ICLR 2025](https://arxiv.org/abs/2501.16944)。

### 7.10 LogicXGNN

**核心贡献：**指出概念空间的高 fidelity 可能在翻译为实际子图时失效，将规则与数据中的有效结构联系起来，并评价最终解释。

**阅读重点：**同时看 grounded fidelity、coverage、validity 和规则复杂度；不要只看一个平均提升。它提供的是可落地规则路线，不是完整内部算法还原。[ICLR 2026；arXiv 最新标题已更新](https://arxiv.org/abs/2503.19476)。

### 7.11 MINAR

**核心贡献：**将 attribution patching 类方法用于 GNN 电路发现，展示算法电路、训练中剪枝及多任务共享。

**关键条件：**清晰的 Bellman–Ford 恢复案例采用小型、受约束的模型；更大图测试并不等于更长算法过程。文中另一组多任务实验更复杂，但没有把每个任务都完整还原为符号算法。当前按 2026 预印本引用。[MINAR](https://arxiv.org/abs/2602.21442)。

### 7.12 Spectral Journey

**核心贡献：**在小图最短路任务中发现与 line graph 谱结构相关的表示，据此构造独立的近似路径算法。

**边界：**主要模型是从头训练的浅层 Transformer，图规模较小；相关性和独立算法表现不等于对任意 LLM 的完全因果等价证明。这是一种从表示走向算法假说的范例。[2025 预印本 / ICLR workshop](https://arxiv.org/abs/2502.08794)。

### 7.13 Explaining GNN Explanations with Edge Gradients

**核心贡献：**分析输入级与逐层解释中的梯度—扰动关系；在线性逐层设定下，边梯度与边 occlusion 存在等价关系。

**关键条件：**主要理论使用简化的 sum aggregation、线性或额外受限设定；输入级结果还涉及梯度符号条件，不能直接推广为非线性网络的任意联合删边。它不是 AGOP 论文，但研究 output 对输入变化的工作应了解这条相邻理论线。[KDD 2025](https://arxiv.org/abs/2508.01048)。

## 8. Benchmark 地图：该用什么，不能只用什么

| 研究目标 | 合适的入口 | 应补充的评价 |
|---|---|---|
| 学算法执行 | CLRS、SALSA-CLRS | 多种图生成器；深度、度数、权重独立变化；整实例正确率 |
| 学组合求解 | TSP、独立集、MILP 等与真实求解器 | 可行解率、optimality gap、完整时间、不同规模/约束 |
| KG link/query reasoning | NBFNet、GNN-QE、ULTRA、UltraQuery 协议 | 新实体/关系/模板/领域分别测试，检查信息泄漏 |
| 系统性关系推理 | CLUTRR、When No Paths Lead to Rome | 未见规则组合、多分支依赖、噪声与变量重命名 |
| LLM 直接图计算 | Talk like a Graph、GraphArena、Erdős | 重编号、序列化、深搜索、等价答案验证 |
| LLM 图算法设计 | GraphEval36K、GraphAlgorithm | 新题与隐藏测试、代码工具、时间内存、题目污染风险 |
| Agent 图推理 | GRASP 的交互设定 | 访问次数、可见信息、工具预算、信息量匹配的基线 |
| GNN explanation | GraphFramEx、GraphXAI 与领域数据 | 多种干预、fidelity—sparsity 曲线、有效性与稳定性 |
| 内部机制 | 可控算法任务、真实模型上的定向任务 | 干预、替代假说、机制重建与 OOD 反例 |

表中 benchmark 的论文入口见前文及文献导读；其中 [GraphArena](https://arxiv.org/abs/2407.00379) 为 ICLR 2025 工作。没有一个 benchmark 可以单独支持“通用 graph reasoning”或“普适解释”结论。

### 8.1 Reasoning 论文需要的实验分解

**先写清被测对象。**是纯网络、网络加固定解码器、网络加搜索、还是 LLM 加工具？各系统能看到哪些信息？是否提供真实算法 hints、完整邻接表或答案验证器？

**再分离泛化维度。**建议至少区分结构规模、计算深度、输入表述和任务组合。例如在固定节点数下增加必要 lookahead；固定深度增加干扰支路；对同一图随机重命名和重排边；将训练见过的局部规则组合成新任务。

**最后检查粒度。**99% 的节点正确率可能掩盖较低的整图正确率；平均路径长度误差可能掩盖不可行路径；最终答案正确也可能掩盖中间错误。应同时给出任务主指标、约束违反率和关键条件下的失败分布。

上述建议来自前文 benchmark 差异与机制工作的综合分析，并不声称所有论文已经遵循统一标准。

### 8.2 Explanation 论文需要的实验分解

1. 固定被解释模型与 checkpoints，先报告模型本身的正确率与失败类型。
2. 明确解释对象、目标输出、正/负证据、允许的干预和预算。
3. 包含随机、结构启发式、梯度等简单基线；同样报告其成本。
4. 绘制质量—解释大小—成本的权衡，不只挑一个稀疏率。
5. 同时检查结构与特征；只解释边可能漏掉模型全部依赖的节点属性。
6. 测试模型、数据、种子、等价节点重编号下的适当稳定性。
7. 如果宣称解释能改善学习/迁移/控制，用独立实验检验这一用途。

这里第 3 点并非认为简单方法一定最好，而是避免把昂贵优化带来的小幅提升误认成解释语义上的进步。2026 年新的统一评价预印本继续讨论结构与特征分开评价、不同指标之间的取舍，说明评价问题仍活跃。[Measuring What Matters，2026 预印本](https://arxiv.org/abs/2607.04600)。

## 9. 哪些开放问题值得认真理解？

以下是**问题空间与可证伪检查**，不是已经完成 novelty 检索的选题建议。每个问题都有既有工作，不能把表格中的一句话直接包装成新贡献。

| 问题空间 | 清晰的研究问题 | 能区别假说的证据 | 容易做弱的方式 |
|---|---|---|---|
| 算法不变量与长程执行 | 单步预测很好，为何长 rollout 失败？ | 分离状态漂移、数值范围与错误更新；针对性干预 | 只增加层数后报平均分 |
| 训练分布与捷径 | 哪种数据结构诱导真正搜索？ | 固定表面统计、改变必要搜索深度与支路 | 多生成一些 ER 图就称更难 |
| 多任务计算复用 | 共享模块对应共同算法原语吗？ | 定向消融、任务解耦反例、迁移验证 | 激活相似或梯度相似即称共享机制 |
| 可验证 neural algorithm | 哪些有限状态/约束让行为可验证？ | 明确模型类、状态空间、正确性和失败边界 | 对几个大图正确就称可证明泛化 |
| 跨 KG 与组合迁移 | 模型迁移的是结构模式还是语义？ | 分离关系重命名、结构保持和语义变化 | 只有随机三元组切分 |
| 图工具策略 | 什么信息值得访问，何时调用精确算法？ | 同工具/同预算比较、访问价值与延迟分析 | 工具更多但只报最终准确率 |
| 解释的干预语义 | 什么扰动对应用户真正关心的问题？ | 多种有效干预、模型依赖与数据机制分开 | 任意删边后分数变化就称因果 |
| 概念与规则落地 | 可读概念如何对应有效数据结构？ | 最终解释的 coverage、validity、fidelity | 只评价潜在概念分类准确率 |
| 高阶解释 | 什么组合贡献无法由独立分数表达？ | 可控协同/冗余任务、明确联盟与复杂度 | 输出更复杂图但没有检验增量 |
| 机制驱动模型改进 | 解释能否预测并修复具体失败？ | 替代假说、机制级干预、独立 OOD 改善 | 观察规律后直接加正则项 |

这些空间分别受到第 3—7 节工作的支持。当前已有一些从分析走向控制的例子：2026 年的 SLASH 依据 attention 与图结构的关系提出干预；它值得跟进，但需要核查干预加入了多少显式结构信息、与等信息基线相比是否仍成立。[SLASH the Sink，ICML 2026](https://proceedings.mlr.press/v306/liu26cq.html)。

子图解释路线也仍在发展，例如 MSExplainer 将多尺度结构及其补集结合起来。它说明“经典路线”还有新问题；判断贡献时应看多尺度语义与可靠性是否被独立验证。[Multi-scale Explainer，ICML 2026](https://proceedings.mlr.press/v306/wu26j.html)。

### 9.1 哪些问题适合较低成本地开始理解？

这是资源判断，不是对具体硬件的承诺。

| 类型 | 可从什么开始 | 主要成本风险 |
|---|---|---|
| 受控 GNN/NAR 机制 | 小 processor、两三个算法、严格反例 | 多种子与多个任务的验证会扩张 |
| 解释评价/理论 | 固定模型，少量可控数据与反例 | 搜索式解释和高阶交互可能昂贵 |
| KG 迁移 | 已公开模型与数据上的诊断 | 图采样、显存、关系处理协议 |
| 小型 Transformer 图机制 | 从头训练小模型，或分析已有 checkpoint | 结论向大模型转移需要额外投入 |
| LLM 图 RL | 先做已有 checkpoint 的行为评测 | rollout、长上下文、多卡训练与调参 |
| Agent / GraphRAG | 固定工具与模型的对照研究 | API、索引构建、反复检索与系统维护 |
| 组合优化 | 一个具体问题与强传统求解器 | 求解标签、运行时间公平比较、领域知识 |

对于只想先了解领域的人，最有价值的第一步往往是复核一项关键现象及其失败条件，而不是马上建设庞大的训练流水线。

## 10. 这个领域的人在做什么：按论文作者线索追踪

下面是论文作者链的阅读入口，不是完整团队名单，也不代表这些作者当前的职位、招生或研究重心。避免用学校或“热门实验室”标签替代具体工作。

| 作者线索 | 可以沿着什么问题读 | 起点 |
|---|---|---|
| Petar Veličković、Borja Ibarz、Andrew Dudzik 等 | 算法对齐、共享 processor、算法与语言模型结合 | [Generalist NAR](https://proceedings.mlr.press/v198/ibarz22a.html)、[Dynamic Programmers](https://arxiv.org/abs/2203.15544) |
| Liudmila Prokhorenkova、Gleb Rodionov | 离散状态与算法验证 | [Discrete NAR](https://proceedings.mlr.press/v267/rodionov25a.html) |
| Yusu Wang、Christopher Morris、Floris Geerts 等 | 可学习性、架构限制与泛化条件 | [Which Algorithms…](https://proceedings.mlr.press/v306/wittig26a.html) |
| Jesse He、Gal Mishne、Yusu Wang、Henry Kvinge 等 | 梯度解释理论与算法电路 | [Edge Gradients](https://arxiv.org/abs/2508.01048)、[MINAR](https://arxiv.org/abs/2602.21442) |
| Zhaocheng Zhu、Michael Galkin、Jian Tang 等 | 路径式关系推理与跨 KG 迁移 | [NBFNet](https://arxiv.org/abs/2106.06935)、[ULTRA](https://arxiv.org/abs/2310.04562) |
| Hongyu Ren、Jure Leskovec 等 | 复杂逻辑查询与集合表示 | [Query2Box](https://arxiv.org/abs/2002.05969)、[BetaE](https://arxiv.org/abs/2010.11465) |
| Xiaojun Guo、Yifei Wang、Yisen Wang 等 | LLM 图 RL 与工具交互 | [G1](https://arxiv.org/abs/2505.18499)、[GRASP](https://proceedings.mlr.press/v306/guo26t.html) |
| Linhao Luo、Shirui Pan、Gholamreza Haffari 等 | 图增强检索与约束推理 | [GFM-RAG](https://arxiv.org/abs/2502.01113)、[GCR](https://proceedings.mlr.press/v267/luo25t.html) |
| Kenza Amara、Rex Ying 等 | 解释评价、输入依据与模型行为 | [GraphFramEx](https://proceedings.mlr.press/v198/amara22a.html) |
| Chirag Agarwal、Himabindu Lakkaraju、Marinka Zitnik 等 | 解释 benchmark 与可靠性 | [GraphXAI](https://www.nature.com/articles/s41597-023-01974-x) |
| Steve Azzolin、Andrea Passerini 等 | 忠实性、规则与模块化模型 | [Reconsidering Faithfulness](https://arxiv.org/abs/2406.15156) |
| Elias B. Khalil、Maxime Gasse、Andrea Lodi、Yoshua Bengio 等 | 图学习与组合优化求解器 | [Exact Combinatorial Optimization](https://arxiv.org/abs/1906.01629) |

跟进文献时，建议追踪“论文的引用与后续工作”，而不是只追作者：同一研究问题往往跨越不同团队，名称也会从 explanation 变成 grounding、causal abstraction、algorithmic alignment 或 circuit discovery。

## 11. 面向工业 Research Scientist，该怎样理解这些路线的价值？

以下是研究能力与应用距离的分析，不是招聘市场统计，也不保证某个题目对应特定职位。

- **NAR、表示与机制研究**训练的是提出精确假说、控制变量、理解学习动态和设计架构的能力。论文需要说清为什么受控任务揭示的机制对更广模型有意义。
- **KG foundation / graph retrieval**更容易连接真实数据与跨域迁移问题，但要区分模型创新和系统集成，并证明结构信息的独立价值。
- **LLM graph RL / agents**能积累奖励设计、训练、评测与工具交互经验；竞争优势通常来自更清晰的问题和可靠证据，而不是仅使用某个 RL 算法。
- **组合优化与规划**连接实际决策、约束和计算成本；强成果往往需要算法知识与真实任务理解。
- **可解释性**若能帮助定位错误、压缩/控制模型、改善迁移或验证性质，其价值更容易被具体展示；纯可视化通常需要更强的用途论证。

这几条线都能容纳论文和模型创新。你现在可以先判断自己更喜欢哪种日常研究活动：证明条件、分析激活、设计学习机制、处理知识与检索，还是构造决策系统。没有必要只因为某个词更热门就立即确定路线。

### 11.1 关于你之前的 AGOP：它只占这张地图的一小部分

按你给出的描述，它研究的是 output 对 input 的变化规律。如果采用常见形式 `M = E[J(x)^T J(x)]`，其特征方向首先刻画在选定数据分布和坐标下的平均局部敏感性。**这本身不是一个失败的解释器，而是另一种研究对象。**它是否能成为 explainer，要额外证明与目标解释语义的关系。

这里有几个数学上必须明确的选择：J 对节点特征、连续边权还是其他输入求导；输出是 logit、概率还是整个向量；不同图大小与节点排列如何对齐；局部导数怎样联系有限幅度删除或结构编辑。没有这些定义，统计规律不能直接转换成节点/边级因果重要性。

你可以保留这段经历带来的表示分析能力，而不预设下一个项目必须继续使用 AGOP。Edge Gradients、表示动态分析与机制研究都提供了相邻的思考方式，但是否相关，需要看你实际观察到的规律；本报告没有看过你的实验，因此不判断旧项目具体失败原因。

## 12. 建议的阅读顺序与最后的判断框架

### 12.1 第一轮：用八个入口建立地图

顺序建议：CLRS → ULTRA → G1 → GRASP → GNNExplainer → GraphFramEx → Reconsidering Faithfulness → MINAR。每篇先回答三个问题：研究对象是什么；核心证据是什么；它没有证明什么。这个顺序不是价值排名，而是为了先获得互不混淆的坐标。

### 12.2 第二轮：按真正感兴趣的问题分支

- **喜欢算法与泛化：**Dynamic Programmers → Hint-ReLIC → Latent Space Representations → Discrete NAR → Which Algorithms Can GNNs Learn。
- **喜欢模型内部计算：**Stepwise Inference → Learn to Search → Spectral Journey → Edge Gradients → MINAR。
- **喜欢解释的数学基础：**GraphFramEx → Robust Fidelity → Reconsidering Faithfulness → MAGE → GraphSHAP-IQ。
- **喜欢可读概念与规则：**ProtGNN → Algorithmic Concept-Based Reasoning → LogicXGNN，并对照解释最终落地到什么对象。
- **喜欢语言模型与实际图系统：**Talk like a Graph → GraphArena → G1 → GraphAlgorithm → GRASP，再单独读 G-Retriever / GFM-RAG。
- **喜欢关系与逻辑：**Neural LP → CLUTRR → GNN-QE → ULTRA → UltraQuery → When No Paths Lead to Rome。

每条路线的论文都在文献导读中有链接。不要一次读完所有分支；先让自己有能力判断不同论文究竟在回答不同的什么问题。

### 12.3 看到一篇新论文，可以填写这张卡片

| 项目 | 要写出的内容 |
|---|---|
| 被研究对象 | 输入图、神经计算图、知识图谱、搜索空间，还是思路组织？ |
| 目标 | 执行算法、求解、迁移、解释依据、解释机制，还是提高系统性能？ |
| 可证伪主张 | 哪一种具体结果会推翻论文的核心解释？ |
| 对照 | 有没有更简单方法、同预算方法、替代机制？ |
| 条件 | 模型、训练分布、监督、工具、干预、理论假设是什么？ |
| 外推 | 结论能跨哪些规模、结构、任务或领域？哪些没有测？ |
| 用途 | 结果改变了模型设计、学习、控制、验证或实际决策中的什么？ |

**这次调研最重要的结论是：这两个领域都有比“再提高一个 benchmark 分数”更具体的问题。**Graph reasoning 正在研究可泛化的计算、可迁移的关系知识和有效的工具策略；graph interpretability 正在区分输入依据、可读规则与内部机制，并重新审视它们该怎样被验证。你可以先选择想理解的现象，再决定用哪一种模型和数学工具，不需要现在就把所有兴趣合成一个题目。

## 13. 用五个具体例子理解这里的数学问题

这一节给出报告采用的推导与例子，帮助把术语变成可检验的问题；它们不是新理论或已完成的研究结果。

### 13.1 一个 GNN“会做 Bellman–Ford”究竟意味着什么？

最短路的一步更新可写成：

```text
d_v(t+1) = min(d_v(t), min_{u: (u,v) in E}[d_u(t) + w_uv])
```

消息函数负责候选距离，min 聚合负责选择，状态保存当前最优值。这解释了 algorithmic alignment 为何有吸引力。但一步近似正确还不够：初始化必须对应源点与无穷距离，后续状态必须保持含义，比较和加法必须适应测试权重，执行轮数必须覆盖需要的路径长度。每个环节都可能单独失败。

因此可以将实验拆成：给真实中间状态预测下一步；让模型自由 rollout；只改变权重范围；只改变必要路径长度；检查最终解是否满足边松弛约束。前两者的差异能暴露误差积累；后两者分离数值外推与执行深度。满足所有边的局部约束也需要结合初始化、可达性和路径见证来判断完整正确性，不能只检查一个局部数值指标。

### 13.2 两个方法给出相同边分数，可能隐藏完全不同的逻辑

考虑两个结构单位 A、B，以 `v(S)` 表示保留集合 S 时的二值任务价值。

| 保留集合 | 协同：A 与 B 都需要 | 冗余：A 或 B 任一足够 |
|---|---:|---:|
| 空集 | 0 | 0 |
| A | 0 | 1 |
| B | 0 | 1 |
| A、B | 1 | 1 |

这两个对称游戏中，单独的 Shapley value 都给 A、B 各 1/2；但二阶差分 `v(AB) - v(A) - v(B) + v(empty)` 分别为 +1 与 −1。一样的个体重要性分数无法表达“必须共同出现”与“可以互相替代”。

这就是高阶 interaction 有独立研究意义的一个最小例子。它也解释了为什么删除一个看似重要结构可能不改变预测：可能存在冗余，而不是解释器必然错误。具体 interaction index 还需要规定如何对其他结构的背景状态取平均。

### 13.3 局部梯度为何不自动等于删边影响？

在固定连续输入表示 z 下，若沿干预路径满足适当的可微/绝对连续条件：

```text
f(z + delta) - f(z) = integral_0^1 J(z + t*delta) delta dt
```

端点梯度只取 `J(z)`。要用它近似有限干预，需要沿路径的 Jacobian 变化可控。删去一条边可能使激活模式、度归一化与信息可达性一起改变，因此与“在原图附近微调连续边权”不是同一问题。

对于共同坐标中的固定方向 delta，`M = E[J^T J]` 满足：

```text
delta^T M delta = E[ ||J delta||^2 ]
```

这给出平均局部响应能量，而不是一个有符号的类别证据，也不是有限删边效果。若不同样本的输入维度或节点对齐不同，甚至需要先定义如何聚合这些矩阵。这些是理解敏感性分析的基本条件，并不决定它最终只能用来解释或只能用来学习。

### 13.4 为什么 probe 成功还不能证明机制？

假设隐状态 h 同时保存了节点度数和到源点距离。一个 probe 能从 h 预测距离，只说明信息可被读出；原 decoder 可能主要使用度数捷径。

更强的假说需要指定一个抽象映射 `tau(h)`，把隐状态对应到高层算法状态，并检查计算是否近似满足：

```text
tau( low_level_update(h) ) ~= algorithm_update( tau(h) )
```

还应改变高层变量对应的内部因素，观察预测是否按算法假说变化，并与不相关干预比较。这里的难点是映射、状态空间与干预是否合理，而不是再训练一个更强 probe。因果抽象是处理这类问题的一种方法论；具体组合抽象的例子可见 [Combining Causal Models for More Accurate Abstractions of Neural Networks，CLeaR 2025](https://proceedings.mlr.press/v275/pislar25a.html)。

### 13.5 约束图路径合法，为何仍不等于解释了模型？

设系统展示了一条确实存在于 KG 的路径，并给出了正确答案。至少还有三种可能：模型依赖该路径作答；模型早已从参数记忆得到答案，再找到支持路径；模型利用另一条未展示路径作答。

要区分它们，可以在保持答案与其他因素尽量不变的条件下改变证据，构造支持/反对证据冲突，控制模型能访问的信息，并检查输出变化。这样的实验比单纯验证路径存在更接近依赖分析。路径合法性、答案正确性、证据充分性和内部忠实性，是四项不同性质。

## 附：已核对的代码入口

这里只说明公开仓库入口可访问，不表示已验证当前安装环境或复现实验。

| 资源 | 作者/项目仓库 |
|---|---|
| CLRS | [google-deepmind/clrs](https://github.com/google-deepmind/clrs) |
| SALSA-CLRS | [jkminder/SALSA-CLRS](https://github.com/jkminder/SALSA-CLRS) |
| ULTRA | [DeepGraphLearning/ULTRA](https://github.com/DeepGraphLearning/ULTRA) |
| G1 | [PKU-ML/G1](https://github.com/PKU-ML/G1) |
| GRASP | [PKU-ML/GRASP](https://github.com/PKU-ML/GRASP) |
| MINAR | [pnnl/MINAR](https://github.com/pnnl/MINAR) |
| GraphFramEx | [GraphFramEx/graphframex](https://github.com/GraphFramEx/graphframex) |
| GraphXAI | [mims-harvard/GraphXAI](https://github.com/mims-harvard/GraphXAI) |
| GSAT | [Graph-COM/GSAT](https://github.com/Graph-COM/GSAT) |
| PaGE-Link | [amazon-science/page-link-path-based-gnn-explanation](https://github.com/amazon-science/page-link-path-based-gnn-explanation) |
