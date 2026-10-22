"""Aggregate replayed fidelities into per-cell tables and paired comparisons."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import stats


def load_replay(out, extra=()):
    rows = []
    for d in [Path(out)] + [Path(x) for x in extra]:
        for p in sorted((d / "replay").glob("*.jsonl")):
            rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    return rows


def floor_variants(rows, extra=()):
    """GreeDy/PGExplainer natively use round(phi*N); their protocol-compliant
    (floor cap) variant is the best set they evaluated within floor(phi*N)."""
    return [r for r in rows if r.get("variant", "").endswith("_floor")]


def write(out, t):
    rows = load_replay(out, t.get("extra_replay", []))
    keep = t.get("variants")
    if keep:
        rows = [r for r in rows if r["variant"] in keep]
    cells = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        cells[(r["setting"], r["kind"], r["phi"], r["split"])][r["variant"]][r["case_id"]] = r
    baseline_names = set(t.get("baselines", []))
    ours_names = t.get("ours", [])
    summary, lines = {}, []
    for key in sorted(cells):
        by = cells[key]
        common = sorted(set.intersection(*[set(v) for v in by.values()]))
        cell = {"n_common": len(common), "methods": {}}
        for name, recs in sorted(by.items()):
            fid = [recs[c]["fidelity"] for c in common]
            d = stats.describe(fid)
            d.update({"mean_full_forwards": float(np.mean([recs[c]["full_forward_calls"] or 0 for c in common])),
                      "max_full_forwards": int(max(recs[c]["full_forward_calls"] or 0 for c in common)),
                      "mean_partial": float(np.mean([recs[c]["partial_calls"] or 0 for c in common])),
                      "mean_surrogate": float(np.mean([recs[c]["surrogate_calls"] or 0 for c in common])),
                      "mean_seconds": float(np.mean([recs[c]["seconds"] or 0 for c in common])),
                      "over_floor_cap": int(sum(recs[c]["size"] > recs[c]["floor_cap"] for c in common)),
                      "max_claim_error": max([recs[c]["claim_error"] for c in common if recs[c]["claim_error"] is not None], default=0.0)})
            cell["methods"][name] = d
        bnames = [m for m in by if m in baseline_names]
        if bnames and common:
            best = max(bnames, key=lambda m: cell["methods"][m]["mean"])
            cell["best_baseline"] = best
            for o in ours_names:
                if o in by:
                    a = [by[o][c]["fidelity"] for c in common]
                    cell.setdefault("paired", {})[o] = {
                        b: stats.paired(a, [by[b][c]["fidelity"] for c in common]) for b in list(by) if b != o}
        summary["|".join(map(str, key))] = cell
        lines.append(f"\n## {key[0]} {key[1]} phi={key[2]} split={key[3]} (n={len(common)})")
        lines.append("| method | mean | std | full fwd | partial | surrogate | sec | >cap |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for name, d in sorted(cell["methods"].items(), key=lambda kv: -kv[1]["mean"]):
            lines.append(f"| {name} | {d['mean']:.4f} | {d['std']:.4f} | {d['mean_full_forwards']:.0f} | "
                         f"{d['mean_partial']:.0f} | {d['mean_surrogate']:.0f} | {d['mean_seconds']:.2f} | {d['over_floor_cap']} |")
        for o, comp in cell.get("paired", {}).items():
            for b, s in comp.items():
                lines.append(f"- {o} - {b}: {s['mean_diff']:+.4f} CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}] W/T/L {s['win']}/{s['tie']}/{s['loss']}")
    Path(out, "summary.json").write_text(json.dumps(summary, indent=1))
    Path(out, "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
