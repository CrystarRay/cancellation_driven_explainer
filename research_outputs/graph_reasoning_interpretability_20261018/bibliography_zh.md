# Graph Reasoning 与 Graph Interpretability：分类文献导读

调研截止：2026 年 10 月 18 日。与主报告配套阅读。

共 77 篇论文条目：正文选读 B 级 16 篇，其余 61 篇为 A 级摘要/元数据核查。

**深度标记：**A = 摘要、出版信息与研究定位核查；B = 额外选读正文方法、假设、实验或限制。B 不表示整篇逐页读完，也不表示复现了结果。全文下载记录另存；不能用下载数量代替阅读深度。

**出版标记：**优先列正式会议/期刊；未核定最终归属的条目明确写“此处引 arXiv 版本”，不推断它从未被接收。预印本与 workshop 不按主会论文处理。年份可能分别指首发和会议年份。

**导读用途：**“边界”同时包含论文范围与本报告的阅读提醒，不都意味着作者遗漏了该项实验。它们不是对论文质量的统一评分。

## 算法推理

### P01. Neural Execution of Graph Algorithms

**ICLR 2020 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/1910.10593)

读什么：逐步学习 BFS、最短路等算法的早期入口。 边界：算法对齐的经验依据，不是任意算法学习保证。

### P02. How Neural Networks Extrapolate: From Feedforward to Graph Neural Networks

**ICLR 2021 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2009.11848)

读什么：理解外推与网络所需非线性结构的关系。 边界：理论依赖具体网络与学习条件。

### P03. The CLRS Algorithmic Reasoning Benchmark

**ICML 2022 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v162/velickovic22a.html)

读什么：算法任务、轨迹、encoder–processor–decoder 接口。 边界：平均分不能代替独立的深度与结构泛化测试。

### P04. A Generalist Neural Algorithmic Learner

**LoG 2022 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v198/ibarz22a.html)

读什么：多算法共享处理器的训练和架构设计。 边界：共享参数不自动意味着共享可解释算法原语。

### P05. Graph Neural Networks are Dynamic Programmers

**NeurIPS 2022 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2203.15544)

读什么：用代数与范畴视角刻画 GNN—动态规划联系。 边界：结构联系与优化、训练成功不是同一结论。

### P06. Neural Algorithmic Reasoning with Causal Regularisation

**ICML 2023 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v202/bevilacqua23a.html)

读什么：保持下一步算法行为不变的数据变换与 Hint-ReLIC。 边界：需要可构造的算法相关变换，不是通用因果发现。

### P07. SALSA-CLRS: A Sparse and Scalable Benchmark for Algorithmic Reasoning

**LoG 2023 Extended Abstract · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2309.12253)

读什么：稀疏、可扩展算法执行的 benchmark。 边界：稀疏接口与任务覆盖不能和原 CLRS 分数直接混比。

### P08. Flood and Echo Net: Algorithmically Aligned GNNs that Generalize

**2023 首发；此处引 arXiv 版本 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2310.06970)

读什么：把传播调度作为算法归纳偏置。 边界：调度、起点与输入信息条件需单独控制。

### P09. Latent Space Representations of Neural Algorithmic Reasoners

**LoG 2023；PMLR 论文集 2024 · 阅读 B** · [论文原文/正式入口](https://proceedings.mlr.press/v231/mirjanic24a.html)

读什么：表示动态、外推失败及由分析驱动的模型修改。 边界：特定 processor 与任务，不是普适表示定理。

### P10. Discrete Neural Algorithmic Reasoning

**ICML 2025 · 阅读 B** · [论文原文/正式入口](https://proceedings.mlr.press/v267/rodionov25a.html)

读什么：离散状态、硬选择与选定算法的验证。 边界：状态与 hints 条件重要；未覆盖所有 CLRS 算法。

### P11. Primal-Dual Neural Algorithmic Reasoning

**ICML 2025 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2505.24067)

读什么：原始—对偶算法与二部图模型对齐。 边界：应区分模仿近似算法、求解质量与理论保证。

### P12. Which Algorithms Can Graph Neural Networks Learn?

**ICML 2026 · 阅读 B** · [论文原文/正式入口](https://proceedings.mlr.press/v306/wittig26a.html)

读什么：从表达能力推进到可学习与泛化的充分条件。 边界：训练集覆盖、Lipschitz 控制和误差条件不可省略。

### P13. Fitting Every Hint Is Not Enough: Premature Floods in Recurrent Algorithmic Reasoners

**2026-10 预印本 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2610.14982)

读什么：精确训练 hints 与错误递归行为的差距。 边界：很新的受控结果，本次只核读摘要，不作定论。


## 组合优化与规划

### P14. Learning Combinatorial Optimization Algorithms over Graphs

**NeurIPS 2017 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/1704.01665)

读什么：图表示与 RL 学习构造解。 边界：需要与传统启发式及完整求解时间比较。

### P15. Exact Combinatorial Optimization with Graph Convolutional Neural Networks

**NeurIPS 2019 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/1906.01629)

读什么：GNN 模仿 MILP 求解器的强分支决策。 边界：精确性来自完整求解器，不是 GNN 单独提供。

### P16. DIFUSCO: Graph-based Diffusion Solvers for Combinatorial Optimization

**NeurIPS 2023 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2302.08224)

读什么：扩散式组合解生成。 边界：解码、采样与后处理都应计入预算。

### P17. Neural Algorithmic Reasoners are Implicit Planners

**NeurIPS 2021 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2110.05442)

读什么：XLVIN：算法处理器与潜在规划结合。 边界：局部实验表现不等于任意世界模型可规划。

### P18. World Model as a Graph: Learning Latent Landmarks for Planning

**ICML 2021 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2011.12491)

读什么：以 landmark 与可达关系组织规划。 边界：关注抽象状态与转移估计的误差。

### P19. Learning to Search and Searching to Learn for Generalization in Planning

**2026；arXiv 标注 ICML 2026 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2605.25720)

读什么：关系模型、搜索数据与启发式学习。 边界：关注环境范围、搜索预算和训练数据来源。


## 知识与关系推理

### P20. Differentiable Learning of Logical Rules for Knowledge Base Reasoning

**NeurIPS 2017 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/1702.08367)

读什么：Neural LP：学习规则结构和参数。 边界：限定规则表示与推理形式，不是完整通用证明器。

### P21. CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text

**EMNLP-IJCNLP 2019 · 阅读 A** · [论文原文/正式入口](https://aclanthology.org/D19-1458/)

读什么：用亲属关系与未见规则组合诊断系统性泛化。 边界：文本解析与符号推理的信息条件要区分。

### P22. Query2box: Reasoning over Knowledge Graphs in Vector Space using Box Embeddings

**ICLR 2020 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2002.05969)

读什么：用区域表示查询答案集合。 边界：逻辑操作的表示与查询模板泛化应分别评价。

### P23. Beta Embeddings for Multi-Hop Logical Reasoning in Knowledge Graphs

**NeurIPS 2020 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2010.11465)

读什么：BetaE：分布式查询表示与否定等操作。 边界：算子支持不等于任意一阶逻辑推理完备性。

### P24. Neural Bellman-Ford Networks: A General Graph Neural Network Framework for Link Prediction

**NeurIPS 2021 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2106.06935)

读什么：用路径聚合观点构建关系推理模型。 边界：高分路径不自动构成完整忠实解释。

### P25. Neural-Symbolic Models for Logical Queries on Knowledge Graphs

**ICML 2022 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v162/zhu22c.html)

读什么：GNN-QE：关系投影与模糊逻辑组合。 边界：不完整图上的推断与精确逻辑查询不同。

### P26. Towards Foundation Models for Knowledge Graph Reasoning

**ICLR 2024 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2310.04562)

读什么：ULTRA：利用关系交互迁移到新图/词表。 边界：分别检查结构迁移与语义迁移。

### P27. A Foundation Model for Zero-shot Logical Query Reasoning

**NeurIPS 2024 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2404.07198)

读什么：UltraQuery：跨图复杂查询推理。 边界：新实体、新关系和新查询结构不是同一难度。

### P28. When No Paths Lead to Rome: Benchmarking Systematic Neural Relational Reasoning

**NeurIPS 2025 Datasets and Benchmarks · 阅读 A** · [论文原文/正式入口](https://papers.neurips.cc/paper_files/paper/2025/hash/167856a2bb094d44872c4a992bad49d0-Abstract-Datasets_and_Benchmarks_Track.html)

读什么：超越关系路径组合的系统推理评测。 边界：本次只核读任务动机与摘要，未复核各实验。


## LLM 图推理

### P29. Talk like a Graph: Encoding Graphs for Large Language Models

**ICLR 2024 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2310.04560)

读什么：图序列化对语言模型理解的影响。 边界：编码收益不能当作深搜索能力证明。

### P30. GraphWiz: An Instruction-Following Language Model for Graph Problems

**KDD 2024；会议题名含 Computational Problems · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2402.16029)

读什么：图指令数据、SFT 与偏好训练。 边界：历史模型比较不能直接代表当前模型排名。

### P31. GraphArena: Evaluating and Exploring Large Language Models on Graph Computation

**ICLR 2025 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2407.00379)

读什么：多类图计算任务的 benchmark。 边界：需要拆开任务复杂度、规模与工具权限。

### P32. Transformers meet Neural Algorithmic Reasoners

**CVPR 2024 MAR Workshop；此处引 arXiv 版本 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2406.09308)

读什么：TransNAR：语言表示与图算法处理器结合。 边界：结构输入、预训练处理器和监督带来额外信息。

### P33. G1: Teaching LLMs to Reason on Graphs with Reinforcement Learning

**NeurIPS 2025 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2505.18499)

读什么：可验证图任务 RL、任务难度和迁移。 边界：奖励混合、SFT 起点、计算成本影响结论。

### P34. GraphEval36K: Benchmarking Coding and Reasoning Capabilities of Large Language Models on Graph Datasets

**Findings NAACL 2025 · 阅读 A** · [论文原文/正式入口](https://aclanthology.org/2025.findings-naacl.452/)

读什么：通过代码问题与测试用例评价图问题求解。 边界：程序执行能力与内部图算法能力分开。

### P35. Rethinking and Benchmarking Large Language Models for Graph Reasoning

**2025 预印本 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2509.24260)

读什么：GraphAlgorithm 与 reasoning-then-coding。 边界：竞赛题、代码执行和测试覆盖影响解释。

### P36. GRASP: Graph Reasoning via Agentic Solving and Probing of LLMs

**ICML 2026 · 阅读 B** · [论文原文/正式入口](https://proceedings.mlr.press/v306/guo26t.html)

读什么：主动邻域访问、代码工具与分阶段 RL。 边界：百万节点展示涉及采样；应做同工具同预算比较。

### P37. SLASH the Sink: Sharpening Structural Attention Inside LLMs

**ICML 2026 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v306/liu26cq.html)

读什么：结构 attention 观察与干预方法。 边界：本次摘要级核查；需进一步检验结构先验和因果证据。


## 检索与图组织

### P38. From Local to Global: A Graph RAG Approach to Query-Focused Summarization

**2024 首发；此处引 arXiv 版本 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2404.16130)

读什么：实体图、社区摘要与全局文档问答。 边界：不是通用图算法求解 benchmark。

### P39. G-Retriever: Retrieval-Augmented Generation for Textual Graph Understanding and Question Answering

**NeurIPS 2024 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2402.07630)

读什么：文本属性图上的检索、子图与生成。 边界：区分检索质量、语言生成和结构增益。

### P40. GFM-RAG: Graph Foundation Model for Retrieval Augmented Generation

**NeurIPS 2025 · 阅读 A** · [论文原文/正式入口](https://proceedings.neurips.cc/paper_files/paper/2025/hash/33ca0b1102b54c191a9a45a05adafaf4-Abstract-Conference.html)

读什么：可迁移图检索器。 边界：图构建噪声、文本基线与证据量需要控制。

### P41. Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph

**ICLR 2024 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2307.07697)

读什么：LLM 迭代探索知识图谱。 边界：展示路径不等于内部依赖已被识别。

### P42. Graph-constrained Reasoning: Faithful Reasoning on Knowledge Graphs with Large Language Models

**ICML 2025 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v267/luo25t.html)

读什么：KG-Trie 约束生成合法图路径。 边界：路径合法、知识真实、答案正确与内部忠实不同。

### P43. Graph of Thoughts: Solving Elaborate Problems with Large Language Models

**AAAI 2024 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2308.09687)

读什么：将推理过程组织成图。 边界：这里 graph 是思路组织，不必是输入图。


## 解释方法

### P44. GNNExplainer: Generating Explanations for Graph Neural Networks

**NeurIPS 2019 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/1903.03894)

读什么：输入结构/特征 mask；另含多实例扩展。 边界：紧凑依据不同于完整内部算法。

### P45. Parameterized Explainer for Graph Neural Network

**NeurIPS 2020 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2011.04573)

读什么：PGExplainer：摊销式参数化边选择。 边界：全局共享参数不等于全局符号规则。

### P46. Interpreting Graph Neural Networks for NLP With Differentiable Edge Masking

**ICLR 2021 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2010.00577)

读什么：GraphMask：逐层 message gating。 边界：层级计算边与输入边是不同解释单位。

### P47. On Explainability of Graph Neural Networks via Subgraph Explorations

**ICML 2021 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v139/yuan21c.html)

读什么：SubgraphX：搜索与子图贡献。 边界：联盟、背景与搜索预算需要明确。

### P48. Higher-Order Explanations of Graph Neural Networks via Relevant Walks

**2020 首发；此处引 arXiv 版本 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2006.03589)

读什么：GNN-LRP：walk 级高阶解释。 边界：输出分解规则及实现条件影响含义。

### P49. Interpretable and Generalizable Graph Learning via Stochastic Attention Mechanism

**ICML 2022 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2201.12987)

读什么：GSAT：随机选择与信息瓶颈。 边界：自解释架构仍需验证信息通道与充分性。

### P50. Discovering Invariant Rationales for Graph Neural Networks

**ICLR 2022 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2201.12872)

读什么：DIR：跨分布稳定的 rationale 学习。 边界：因果叙述依赖数据与建模假设。

### P51. Learning Causally Invariant Representations for Out-of-Distribution Generalization on Graphs

**NeurIPS 2022 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2202.05441)

读什么：CIGA：面向图 OOD 的结构选择与表示。 边界：预测不变性与正确识别真实原因不同。

### P52. ProtGNN: Towards Self-Explaining Graph Neural Networks

**AAAI 2022 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2112.00911)

读什么：原型式图预测解释。 边界：需要检查原型落地与覆盖范围。

### P53. GNNInterpreter: A Probabilistic Generative Model-Level Explanation for Graph Neural Networks

**ICLR 2023 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2209.07924)

读什么：生成类别级图模式。 边界：模型偏好的生成图不必有效或真实。

### P54. CF-GNNExplainer: Counterfactual Explanations for Graph Neural Networks

**AISTATS 2022 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v151/lucic22a.html)

读什么：通过图编辑改变预测。 边界：最小预测改变不自动构成可行现实干预。

### P55. D4Explainer: In-Distribution GNN Explanations via Discrete Denoising Diffusion

**NeurIPS 2023 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2310.19321)

读什么：生成式反事实和全局解释。 边界：生成先验不是因果识别保证。

### P56. Explaining Graph Neural Networks via Structure-aware Interaction Index

**ICML 2024 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v235/bui24b.html)

读什么：MAGE：图结构与交互贡献公理。 边界：不要与同名 motif generation 方法混淆。

### P57. Exact Computation of Any-Order Shapley Interactions for Graph Neural Networks

**ICLR 2025 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2501.16944)

读什么：GraphSHAP-IQ：借助感受野结构计算交互。 边界：线性 pooling/output 等条件与指数感受野成本。

### P58. Algorithmic Concept-Based Explainable Reasoning

**AAAI 2022 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2107.07493)

读什么：概念瓶颈、算法推理与逻辑形式。 边界：预设概念与任务范围限制可表达内容。

### P59. LogicXGNN: Grounded Logical Rules for Explaining Graph Neural Networks

**ICLR 2026 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2503.19476)

读什么：将规则解释落地到实际有效子结构。 边界：同时看最终 fidelity、coverage、validity。

### P60. PaGE-Link: Path-based Graph Neural Network Explanation for Heterogeneous Link Prediction

**WWW 2023 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2302.12465)

读什么：目标节点对之间的路径式解释。 边界：路径可读性与完整模型忠实性应分开评价。

### P61. TempME: Towards the Explainability of Temporal Graph Neural Networks via Motif Discovery

**NeurIPS 2023 · 阅读 A** · [论文原文/正式入口](https://papers.neurips.cc/paper_files/paper/2023/file/5c5bc3553815adb4d1a8a5b8701e41a9-Paper-Conference.pdf)

读什么：以时间 motif 组织动态模型解释。 边界：删除事件与重放状态的干预语义需明确。

### P62. Generating In-Distribution Proxy Graphs for Explaining Graph Neural Networks

**ICML 2024 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v235/chen24bd.html)

读什么：用 proxy 图缓解解释扰动的分布偏移。 边界：proxy 生成质量与最终评测仍需验证。

### P63. Multi-scale Explainer for Graph Neural Networks

**ICML 2026 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v306/wu26j.html)

读什么：多尺度 key/complement 子图与一致性。 边界：本次摘要级核查；未复核全部理论与实验。


## 解释评价与理论

### P64. GraphFramEx: Towards Systematic Evaluation of Explainability Methods for Graph Neural Networks

**LoG 2022 · 阅读 B** · [论文原文/正式入口](https://proceedings.mlr.press/v198/amara22a.html)

读什么：解释目的、必要性/充分性与系统评价。 边界：具体方法排名受节点分类与数据设定限制。

### P65. Evaluating explainability for graph neural networks

**Scientific Data 2023 · 阅读 A** · [论文原文/正式入口](https://www.nature.com/articles/s41597-023-01974-x)

读什么：GraphXAI 与 ShapeGGen 等评价资源。 边界：数据生成 ground truth 不等于模型真实依据。

### P66. Towards Robust Fidelity for Evaluating Explainability of Graph Neural Networks

**ICLR 2024 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2310.01820)

读什么：分析 fidelity 扰动中的分布偏移。 边界：鲁棒性质依赖定义与统计条件。

### P67. Reconsidering Faithfulness in Regular, Self-Explainable and Domain Invariant GNNs

**ICLR 2025 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2406.15156)

读什么：指标非等价、严格忠实的条件、模块化信息路径。 边界：单射（injective）网络等定理假设不可省略。

### P68. Explaining GNN Explanations with Edge Gradients

**KDD 2025 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2508.01048)

读什么：梯度与扰动解释之间的条件性联系。 边界：线性、符号与逐层条件不等于一般联合删边。

### P69. Measuring What Matters: A Unified Evaluation Framework for GNN Explainability

**2026-07 预印本 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2607.04600)

读什么：结构/特征分开评价与多指标权衡。 边界：本次摘要级核查，不能当作成熟统一标准。


## 内部机制

### P70. Towards an Understanding of Stepwise Inference in Transformers: A Synthetic Graph Navigation Model

**ICML 2024 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v235/khona24a.html)

读什么：受控图导航与逐步推理表示。 边界：小型合成环境结论需要独立迁移验证。

### P71. Transformers Struggle to Learn to Search

**ICLR 2025 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2412.04703)

读什么：lookahead、平衡训练分布与内部搜索。 边界：不能把受控失败解释成架构绝对不可能性。

### P72. Spectral Journey: How Transformers Predict the Shortest Path

**2025 预印本；ICLR 2025 workshop · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2502.08794)

读什么：line graph 谱表示与独立近似算法。 边界：小图浅模型；相关性与完全因果等价不同。

### P73. Towards Mechanistic Interpretability of Graph Transformers via Attention Graphs

**2025 预印本；ICLR 2025 XAI4Science workshop · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2502.12352)

读什么：以 attention graph 观察不同策略。 边界：主要是观察与机制假说，证据类型有别于电路重建。

### P74. MINAR: Mechanistic Interpretability for Neural Algorithmic Reasoning

**2026-02 预印本 · 阅读 B** · [论文原文/正式入口](https://arxiv.org/abs/2602.21442)

读什么：GNN 神经元电路、训练剪枝与任务复用。 边界：特定模型与干预配对；并非所有算法已完整还原。

### P75. Combining Causal Models for More Accurate Abstractions of Neural Networks

**CLeaR 2025 · 阅读 A** · [论文原文/正式入口](https://proceedings.mlr.press/v275/pislar25a.html)

读什么：把模型计算与高层算法联系的因果抽象方法论。 边界：是相邻方法论文，不专属于 graph reasoning。


## 表达能力与瓶颈

### P76. How Powerful are Graph Neural Networks?

**ICLR 2019 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/1810.00826)

读什么：GIN / 1-WL 表达能力基础。 边界：区分表达能力、优化可学习性和 OOD 泛化。

### P77. On the Bottleneck of Graph Neural Networks and its Practical Implications

**ICLR 2021 · 阅读 A** · [论文原文/正式入口](https://arxiv.org/abs/2006.05205)

读什么：长程消息汇聚的 oversquashing 问题。 边界：它与 oversmoothing、训练不稳定并非同一机制。

