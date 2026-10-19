"""Build readable, auditable bibliography from the reviewed source ledger."""
from pathlib import Path
import csv
import json
from collections import Counter

ROOT = Path(__file__).resolve().parent
records = list(csv.DictReader((ROOT / 'bibliography_data.tsv').open(), delimiter='\t'))
for i, record in enumerate(records, 1):
    record['id'] = f'P{i:02d}'
    record['access_date'] = '2026-10-18 America/Los_Angeles'
    record['reading_depth_definition'] = (
        '正文选读：核查报告相关方法、假设、实验或限制；非逐页精读/复现'
        if record['reading_depth'] == 'B'
        else '摘要与元数据级：用于定位路线；不声称逐条核查证明/实验'
    )
    if record['local_text']:
        record['local_text'] = f"source_texts/{record['local_text']}.txt"
        assert (ROOT / record['local_text']).exists(), record

counts = Counter(r['reading_depth'] for r in records)
lines = [
    '# Graph Reasoning 与 Graph Interpretability：分类文献导读',
    '',
    '调研截止：2026 年 10 月 18 日。与主报告配套阅读。',
    '',
    f"共 {len(records)} 篇论文条目：正文选读 B 级 {counts['B']} 篇，其余 {counts['A']} 篇为 A 级摘要/元数据核查。",
    '',
    '**深度标记：**A = 摘要、出版信息与研究定位核查；B = 额外选读正文方法、假设、实验或限制。B 不表示整篇逐页读完，也不表示复现了结果。全文下载记录另存；不能用下载数量代替阅读深度。',
    '',
    '**出版标记：**优先列正式会议/期刊；未核定最终归属的条目明确写“此处引 arXiv 版本”，不推断它从未被接收。预印本与 workshop 不按主会论文处理。年份可能分别指首发和会议年份。',
    '',
    '**导读用途：**“边界”同时包含论文范围与本报告的阅读提醒，不都意味着作者遗漏了该项实验。它们不是对论文质量的统一评分。',
]
last_category = None
for r in records:
    if r['category'] != last_category:
        lines += ['', '## ' + r['category'], '']
        last_category = r['category']
    lines += [
        f"### {r['id']}. {r['title']}",
        '',
        f"**{r['status']} · 阅读 {r['reading_depth']}** · [论文原文/正式入口]({r['url']})",
        '',
        f"读什么：{r['read_for']} 边界：{r['boundary']}",
        '',
    ]
(ROOT / 'bibliography_zh.md').write_text('\n'.join(lines) + '\n')
(ROOT / 'source_ledger.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
print(json.dumps({'papers': len(records), 'reading_depth': counts, 'categories': dict(Counter(r['category'] for r in records))}, ensure_ascii=False))
