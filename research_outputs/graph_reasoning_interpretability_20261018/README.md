# Graph reasoning / interpretability 调研交付

截止日期：2026-10-18（America/Los_Angeles）。

在线阅读：[深度研究报告](https://chatgpt.com/space/page_ebfaddab059c8191865bf9112e75e8ee) · [77 篇文献导读](https://chatgpt.com/space/page_4ca26fdc63cc81919d69038311cd01be)。均创建于个人私有文档范围，未更改分享权限。

- [主报告](report_zh.md)：研究版图、近期变化、方法、13 篇关键论文、评测、开放问题、研究者线索与数学例子。
- [77 篇分类文献导读](bibliography_zh.md)：出版状态、阅读重点、结论边界与本次阅读深度。
- [结构化文献账本](source_ledger.json)：便于筛选与继续阅读。
- [原始书目表](bibliography_data.tsv)：生成导读与账本的可编辑源文件。
- [元数据核对记录](metadata_audit.json)：77 个论文入口的访问与题名核对；HTTP 成功不等于复核论文结论。
- [全文下载记录](download_manifest.json)：19 份公开全文；下载不等于精读。

## 方法与覆盖范围

使用公开网页检索、论文引用线索和正式论文集补查，分别覆盖算法推理、组合优化/规划、知识与关系推理、LLM 图推理、检索、输入解释、解释评价与内部机制。搜索词包括 neural algorithmic reasoning、graph reasoning RL、graph foundation knowledge reasoning、graph explanation faithfulness、GNN mechanistic interpretability、graph interaction explanation 等，并补查 2025—2026 年工作。

采用问题导向的叙述性综述，不是穷尽数据库的系统综述；不声称估计发表数量、引用热度或完成选题 novelty search。没有运行训练、复现算法、复核全部证明，也没有访问用户私人研究材料。

阅读深度：16 篇正文选读（B），61 篇摘要/元数据核查（A）。正文选读围绕报告使用的具体假设、机制、实验与限制，不代表逐页精读。19 份全文仅供本地研究核查，不作为转载内容发布。

报告中的问题表、数学例子、资源判断和职业连接是综合分析；与论文直接报告的结果区分。预印本与 workshop 单独标记。论文或仓库链接可用不代表当前环境已复现。

## 保存与核对

两份在线 Page 均已完整读回，去除空白差异后与本地正文一致。报告保存为 267 个原生块，文献导读为 245 个原生块。77 个论文入口与 10 个代码入口本次 HTTP 访问均成功；记录见 `metadata_audit.json` 和 `code_link_audit.json`。

当前工具未提供文字 Page 的视觉渲染预览，因此核对范围是保存内容、标题、目录及链接，不包含实际客户端中的视觉排版。未进行论文实验复现。

## 本地维护

更新 `bibliography_data.tsv` 后运行 `python build_bibliography.py` 可重新生成书目与账本。`collect_sources.py` 记录了全文来源，可按需重新下载；本次已经完成下载，不需要为阅读报告重新执行。
