"""Summarize the locked pilot without selecting or changing a candidate."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiment import SEED, sha256_file, write_json


def main(output):
    out = Path(output)
    result = json.loads((out / "results.json").read_text())
    audit = json.loads((out / "audit.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    if not audit["passed"] or audit["results_sha256"] != sha256_file(out / "results.json"):
        raise RuntimeError("Missing or stale passing audit")
    cases = result["cases"]
    # Keep a git-visible raw archive as repository rules ignore .npz/.log files.
    raw_tables = {}
    for case in cases:
        with np.load(out / "tables" / f"{case['event_id']}.npz") as arrays:
            raw_tables[str(case["event_id"])] = {key: arrays[key].tolist() for key in arrays.files}
    write_json(out / "raw_tables.json", raw_tables)
    write_json(out / "logs.json", {p.name: p.read_text() for p in sorted(out.glob("*.log"))})
    # Recompute reported metrics from selected native logits before aggregating.
    for case in cases:
        for row in case["selections"]:
            logits = np.array(row["logits"])
            probability = 1 / (1 + np.exp(-logits))
            reference_probability = 1 / (1 + np.exp(-case["full_logit"]))
            checks = [np.abs(logits-case["full_logit"]).mean(),
                      100*np.abs(probability-reference_probability).mean(),
                      ((logits >= 0) == (case["full_logit"] >= 0)).mean()]
            for key, expected in zip(("abs_logit_error", "abs_probability_error_pp", "decision_agreement"), checks):
                if not np.isclose(row[key], expected, atol=1e-12, rtol=0):
                    raise RuntimeError(f"Metric arithmetic mismatch: {key}")
    methods = ["random", "recent", "gradient_abs", "gradient_joint", "agop_diag", "agop_full", "agop_rank2"]
    summary = []
    flat = []
    for k in (2, 4, 6):
        for method in methods:
            rows = [next(x for x in case["selections"] if x["k"] == k and x["method"] == method) for case in cases]
            metrics = {name: float(np.mean([x[name] for x in rows])) for name in
                       ("abs_logit_error", "abs_probability_error_pp", "decision_agreement", "oracle_abs_logit_error")}
            summary.append({"k": k, "method": method, **metrics})
            for case, row in zip(cases, rows, strict=True):
                flat.append({"event_id": case["event_id"], "full_logit": case["full_logit"],
                             "k": k, "method": method,
                             **{name: row[name] for name in metrics}})
    with (out / "per_query.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    rng = np.random.default_rng(SEED)
    resamples = rng.integers(0, len(cases), (5000, len(cases)))
    comparisons = {}
    for control in ("agop_diag", "gradient_joint"):
        differences = []
        for case in cases:
            rows = {x["method"]: x for x in case["selections"] if x["k"] == 4}
            differences.append(rows[control]["abs_logit_error"] - rows["agop_full"]["abs_logit_error"])
        differences = np.array(differences)
        interval = np.quantile(differences[resamples].mean(axis=1), [.025, .975])
        comparisons[control] = {"mean_error_reduction": float(differences.mean()),
                                "paired_bootstrap95": interval.tolist(),
                                "query_wins_ties_losses": [int((differences > 1e-9).sum()),
                                                          int((np.abs(differences) <= 1e-9).sum()),
                                                          int((differences < -1e-9).sum())]}
    gate = all(x["mean_error_reduction"] > 0 and x["paired_bootstrap95"][0] > 0 for x in comparisons.values())
    spectra = {key: float(np.mean([case["spectrum"][key] for case in cases if case["spectrum"][key] is not None]))
               for key in ("top2_energy", "heldout_top2_energy", "rank90", "effective_rank")}
    budget = {"table_native_forwards": sum(c["native_table_forwards"] for c in cases),
              "identity_native_forwards": len(cases), "audit_native_forwards": audit["replayed_distinct_subsets"],
              "exact_expectation_gradients": sum(c["expectation_gradient_evaluations"] for c in cases),
              "native_measurement_seconds": sum(c["native_seconds"] for c in cases),
              "gradient_seconds": sum(c["gradient_seconds"] for c in cases),
              "all_methods_selection_seconds": sum(next(x for x in c["selections"] if x["k"] == k)["all_methods_selection_seconds"]
                                                    for c in cases for k in (2, 4, 6)),
              "run_seconds": result["seconds"]}
    analysis = {"case_count": len(cases), "summary": summary, "k4_comparisons": comparisons,
                "feasibility_gate_passed": gate, "mean_spectrum": spectra,
                "budget": budget, "audit": audit,
                "mean_support_event_count": float(np.mean([len(x["support"]) for x in plan["cases"]])),
                "mean_empty_panel_abs_logit_error": float(np.mean([abs(c["full_logit"]-c["panel_empty_logit"]) for c in cases]))}
    write_json(out / "analysis.json", analysis)
    lines = ["# AGOP 事件选择：首轮可行性结果", "",
             f"20 个 Wikipedia/TGAT 目标，冻结模型；每个目标固定 8 个候选事件，其余历史保持可用。预设可行性门槛：**{'通过' if gate else '未通过'}**。",
             "门槛要求 k=4 时完整 AGOP 同时优于对角线和单上下文联合梯度，且两个配对 bootstrap 95% 区间下界均大于 0。", "",
             "这是条件事件面板的探索实验。结果不能作为全历史压缩、SOTA、因果机制、计算加速或独立盲测的证据。", "",
             "## 原生保留后的误差", "",
             "平均绝对 logit 偏差，越低越好。Random 是 32 次均匀抽样的平均，不是取最好。", "",
             "| 方法 | 保留 2/8 | 保留 4/8 | 保留 6/8 |", "|---|---:|---:|---:|"]
    for method in methods:
        values = [next(x for x in summary if x["method"] == method and x["k"] == k)["abs_logit_error"] for k in (2, 4, 6)]
        lines.append(f"| {method} | " + " | ".join(f"{x:.5f}" for x in values) + " |")
    oracle = [next(x for x in summary if x["k"] == k)["oracle_abs_logit_error"] for k in (2, 4, 6)]
    lines += ["| native oracle（仅诊断） | " + " | ".join(f"{x:.5f}" for x in oracle) + " |", "",
              "| k=4 方法 | 概率偏差 / 百分点 | 原决策一致率 |", "|---|---:|---:|"]
    for row in summary:
        if row["k"] == 4:
            lines.append(f"| {row['method']} | {row['abs_probability_error_pp']:.5f} | {100*row['decision_agreement']:.2f}% |")
    lines += ["", "## 预设主比较", "", "正值表示完整 AGOP 减少了误差；重采样单位是目标 query。"]
    for control, comparison in comparisons.items():
        low, high = comparison["paired_bootstrap95"]
        lines += ["", f"- 对 {control}：平均减少 {comparison['mean_error_reduction']:.5f} logit；95% 区间 [{low:.5f}, {high:.5f}]；胜/平/负 {comparison['query_wins_ties_losses']}。"]
    lines += ["", "## 敏感性子空间", "",
              f"前两维平均解释训练梯度能量 {100*spectra['top2_energy']:.2f}%，在另外 16 个连续 gate 上解释 {100*spectra['heldout_top2_energy']:.2f}%。",
              f"90% 能量所需维数平均 {spectra['rank90']:.2f}/8，参与率有效秩平均 {spectra['effective_rank']:.2f}。",
              "这些方向来自随机保留历史的期望 logit；它们不是原始 TGAT 连续计算的导数。留出 gate 检查子空间稳定性，不构成未见原生输出的测试。", "",
              "## 成本、复核与局限", "",
              f"实际测量 {budget['table_native_forwards']} 次原生面板预测，另有 {budget['identity_native_forwards']} 次完整预测；{budget['exact_expectation_gradients']} 次精确期望梯度。",
              "梯度计数为每目标 32 个采样上下文加 1 个供普通梯度对照使用的边界点；协议末尾的 32 次上限漏计该边界点，详见科学变更记录。",
              f"主运行耗时 {budget['run_seconds']:.2f} 秒；完整估计成本由各方法共享，不能据此宣称低成本。",
              f"独立重新加载同一模型后重放 {audit['replayed_distinct_subsets']} 个不同的选中集合及边界集合，最大 logit 差 {audit['max_logit_error']:.3g}。这是实现复核，不是独立研究者验证。",
              f"每个目标原始感受野平均 {analysis['mean_support_event_count']:.1f} 个事件；只压缩其中 8 个。清空这 8 个事件的平均 logit 偏差为 {analysis['mean_empty_panel_abs_logit_error']:.5f}。",
              "完整 256 项输出表参与了精确 AGOP 估计，其中包含最终评测集合；选择器只接收梯度/矩阵，不接收真实误差，但整个流程仍是传导式可行性实验。",
              "低维敏感性与离散压缩收益是两个不同结论。单数据集、20 个目标、小面板和上下文平滑都限制推广。概率饱和会降低概率偏差与决策一致率的辨别力。",
              "没有按结果改版本、扩大目标数、训练模型或启动后续候选。", "",
              "协议、运行计划、逐目标输出、矩阵、梯度和误差均保留在本目录。"]
    (out / "REPORT_ZH.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"gate_passed": gate, "comparisons": comparisons, "spectrum": spectra}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    main(parser.parse_args().output)
