# 原版 MemExplainer 与独立 AGOP：本轮结论

这次使用官方 MemExplainer 的一层 graph-sum TGN，并保持 topology attribution、memory backtracking、归一化和 decoder 归因规则不变。原版的 KL 事件选择目标用精确子集搜索求解，替代缺失的 MOSEK。AGOP 是独立算法，不使用 LRP 贡献值；共同候选集合从历史结构单独生成，20例均与原版归因支持集一致。

主评估保留3个事件、其余历史从 memory 和邻居查询同时移除。平均概率误差：full AGOP 0.277226，rank8 0.284181，平均梯度0.297731，原版 MemExplainer 0.301959。Full AGOP 对 MemExplainer 为9胜、1平、10负；均值改善不等于逐例稳定获胜。误差绝对值仍然较大。

按官方脚本保留原邻居索引、只重放被选事件的第二种评估：full AGOP 0.117930，rank8 0.119190，平均梯度0.102587，MemExplainer 0.134030。相同选集下，评估干预定义明显影响结果，不能混成一张无说明的排行榜。

Full AGOP 在主设置优于 rank8，但并非所有预算都更好。主评估保留2个或5个事件时，平均梯度更好。现有结果仍不足以证明 AGOP geometry 相比一阶平均信息具有稳定的额外价值。

20个新的正链接查询、20个不同源节点，候选数10–67（平均24.35），预算1–5。普通 autograd 的60/60方向差分检查通过；340个不同选集均通过完整原生模型更新重放。原版前向/归因预测误差最大1.14e-13，包含padding贡献时守恒残差最大3.82e-13。原代码排除padding事件0后，有2例存在非零残差；所有20例均保留在主表中。事后单列另外18例，均值趋势未改变。

这是原生归因算法在共同协议下的小规模比较，不是整篇论文复现。官方配置每轮只训练100个batch；训练后期退化，通过验证集选取第4轮模型（验证AP0.786711，官方脚本测试AP0.755716）。只涉及一个checkpoint、数据集和随机种子，不能声称已稳定超过 MemExplainer。

完整数值见 REPORT.md / full_table.csv；候选独立性见 CANDIDATE_PROVENANCE.md / CANDIDATE_AUDIT.json；执行等价检查见 EXECUTION_NOTES.md / NATIVE_AUDIT.json。
