"""Draw a real Wikipedia query with NetworkX; never synthesize event data.

First export: python draw_example.py --source-csv /path/to/ml_wikipedia.csv
Re-render the bundled exact rows: python draw_example.py
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

HERE = Path(__file__).resolve().parent
STOP, TARGET = 142000, 142017
BLUE, ORANGE, RED = "#3478b8", "#df983b", "#ba3c50"


def export_rows(source):
    data = pd.read_csv(source)
    target = data.loc[data.idx == TARGET]
    assert len(target) == 1
    row = target.iloc[0]
    assert (int(row.u), int(row.i), float(row.ts)) == (500, 8735, 2346411.)
    past = data.iloc[:STOP]
    selected = pd.concat([
        past.loc[(past.u == node) | (past.i == node)].tail(10)
        for node in (int(row.u), int(row.i))
    ]).drop_duplicates("idx").sort_values(["ts", "idx"])
    assert (selected.ts < row.ts).all() and (selected.idx <= STOP).all()
    # These two CSVs preserve the original columns and numeric values.
    selected.to_csv(HERE / "history_events.csv", index=False)
    target.to_csv(HERE / "target_event.csv", index=False)
    assert data.set_index("idx").loc[selected.idx].reset_index()[data.columns].equals(
        selected.reset_index(drop=True))
    metadata = {
        "source_csv": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_rows": len(data), "user_nodes": int(data.u.nunique()),
        "page_nodes": int(data.i.nunique()), "target_event": TARGET,
        "history_prefix_rows": STOP,
        "selection": "Union of the last 10 historical events at each query endpoint, within the frozen prefix; deduplicate event IDs.",
        "history_event_ids": selected.idx.astype(int).tolist(),
        "history_rows": len(selected),
        "not_full_candidate_set": True,
        "memory_values": "Not plotted or fabricated. The second figure is a computation schematic, not measured activations.",
    }
    (HERE / "provenance.json").write_text(json.dumps(metadata, indent=2) + "\n")


def save(fig, stem):
    for extension in ("png", "svg", "pdf"):
        fig.savefig(HERE / f"{stem}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def draw_events(history, target):
    graph = nx.MultiGraph()
    for row in history.itertuples():
        u, p = f"U{row.u}", f"P{row.i}"
        graph.add_node(u, role="user", memory_dimension=172)
        graph.add_node(p, role="page", memory_dimension=172)
        graph.add_edge(u, p, key=int(row.idx), event_id=int(row.idx), timestamp=float(row.ts))
    assert graph.number_of_edges() == len(history)
    assert nx.is_bipartite(graph)
    nx.write_graphml(graph, HERE / "history_multigraph.graphml")
    simple = nx.Graph()
    for u, p in graph.edges():
        simple.add_edge(u, p, count=graph.number_of_edges(u, p))
    users = ["U500"] + sorted(n for n in graph if n.startswith("U") and n != "U500")
    pages = ["P8735"] + sorted(n for n in graph if n.startswith("P") and n != "P8735")
    pos = {n: (0, 1 - j / max(len(users)-1, 1)) for j, n in enumerate(users)}
    pos.update({n: (1, 1 - j / max(len(pages)-1, 1)) for j, n in enumerate(pages)})
    fig, (ax, table_ax) = plt.subplots(1, 2, figsize=(16, 9), gridspec_kw={"width_ratios": [1, 1.2]})
    nx.draw_networkx_edges(simple, pos, ax=ax, edge_color="#acb9c6", width=2)
    for nodes, color in ((users, BLUE), (pages, ORANGE)):
        nx.draw_networkx_nodes(simple, pos, nodelist=nodes, node_color=color,
                               node_size=1850, edgecolors="white", linewidths=2, ax=ax)
    nx.draw_networkx_labels(simple, pos, font_color="white", font_size=11, ax=ax)
    for a, b, values in simple.edges(data=True):
        user, page = (a, b) if a.startswith("U") else (b, a)
        fraction = .20 if page == "P8735" else .82
        y = (1-fraction)*pos[user][1] + fraction*pos[page][1]
        label = f"{values['count']} event" + ("s" if values["count"] != 1 else "")
        ax.text(fraction, y, label, ha="center", va="center", fontsize=9,
                bbox={"fc": "white", "ec": "none", "pad": 2})
    # The query is an overlay, never inserted into the historical MultiGraph.
    ax.annotate("", xy=(.91, 1.08), xytext=(.09, 1.08),
                arrowprops={"arrowstyle": "-", "color": RED, "lw": 2.5, "linestyle": "--"})
    ax.text(.5, 1.105, "Target: U500 -- P8735 ?", ha="center", color=RED, fontsize=12)
    ax.text(0, 1.18, "USERS", ha="center", color=BLUE, weight="bold")
    ax.text(1, 1.18, "PAGES", ha="center", color=ORANGE, weight="bold")
    ax.set_xlim(-.25, 1.25); ax.set_ylim(-.12, 1.25); ax.axis("off")
    ax.set_title("A. Real interaction graph\nEach node owns a 172D model memory", fontsize=14, pad=30)
    rows = [[str(int(r.idx)), str(int(r.u)), str(int(r.i)), f"{r.ts:.0f}"]
            for r in history.itertuples()]
    rows.append([str(TARGET) + " ?", str(int(target.u)), str(int(target.i)), f"{target.ts:.0f}"])
    table = table_ax.table(cellText=rows, colLabels=["event ID", "user", "page", "time (seconds)"],
                          loc="center", cellLoc="center", colWidths=[.25, .19, .20, .36])
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 1.65)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e8eef4" if r % 2 else "#f5f7fa")
        if r == 0:
            cell.set_facecolor("#26384b"); cell.set_text_props(color="white", weight="bold")
        if r == len(rows):
            cell.set_facecolor("#f7dfe4"); cell.set_text_props(color=RED, weight="bold")
    table_ax.axis("off")
    table_ax.set_title("B. The actual event rows, ordered by time\nRepeated pairs are different events", fontsize=14, pad=30)
    fig.suptitle(f"Wikipedia target event {TARGET}: user 500, page 8735, t = {target.ts:.0f} s",
                 fontsize=18, weight="bold", y=1.01)
    fig.text(.5, .025, f"History prefix: first {STOP:,} rows. Last 10 events per endpoint; union = {len(history)} events.\n"
             "Only direct endpoint histories are shown; this is not the full depth-5 memory candidate set.\n"
             "Solid lines group repeated historical edges. Red dashed line / final table row is the held-out query. IDs are anonymized.",
             ha="center", fontsize=11, color="#405065")
    fig.subplots_adjust(bottom=.15, wspace=.25, top=.88)
    save(fig, "real_graph_and_events")


def draw_update(history):
    event = history.loc[history.idx == 141933].iloc[0]
    graph = nx.DiGraph()
    nodes = {
        "self": ((0, 2.8), "U500 memory\nat message creation\n172D", BLUE),
        "partner": ((0, 1.35), "P8735 memory\nat message creation\n172D", ORANGE),
        "features": ((0, -.1), f"Real event {int(event.idx)}\nt = {event.ts:.0f} s\nedge + time features", "#e6edf3"),
        "message": ((3.3, 1.35), "Raw message for U500\nconcatenate inputs\nstore pending message", "#e6edf3"),
        "hidden": ((6.5, 2.8), "U500 memory\nat update consumption\n172D hidden state", BLUE),
        "gru": ((6.5, 1.35), "Last-message selection\n+ GRU update", "#e6edf3"),
        "out": ((9.6, 1.35), "Updated U500\nmemory\n172D", BLUE),
    }
    graph.add_nodes_from(nodes)
    graph.add_edges_from([("self", "message"), ("partner", "message"), ("features", "message"),
                          ("message", "gru"), ("hidden", "gru"), ("gru", "out")])
    positions = {k: v[0] for k, v in nodes.items()}
    fig, ax = plt.subplots(figsize=(16, 7))
    nx.draw_networkx_edges(graph, positions, ax=ax, arrows=True, arrowsize=24,
                           node_size=10500, node_shape="s", width=2, edge_color="#647589")
    for key, (position, label, color) in nodes.items():
        ax.text(*position, label, ha="center", va="center", fontsize=11,
                color="white" if color in (BLUE, ORANGE) else "#26384b",
                bbox={"boxstyle": "round,pad=.85", "fc": color, "ec": "white", "lw": 2})
    ax.annotate("", xy=(6.5, 1.75), xytext=(6.5, 2.38),
                arrowprops={"arrowstyle": "-|>", "color": "#647589", "lw": 2, "mutation_scale": 24})
    ax.set_xlim(-1.6, 11.2); ax.set_ylim(-1.1, 3.7); ax.axis("off")
    ax.set_title("C. Where a memory-output / memory-input Jacobian lives", fontsize=18, weight="bold", pad=25)
    fig.text(.5, .09, "Computation schematic anchored to real event 141933 (U500, P8735); no memory values are invented.\n"
             "Message creation and update consumption are distinct stages. Native model: 100-event batches, last-message aggregation.\n"
             "The page has a corresponding update path (omitted). This diagram is not an event-by-event execution trace.",
             ha="center", fontsize=11, color="#405065")
    fig.subplots_adjust(bottom=.20)
    save(fig, "memory_update_schematic")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-csv", type=Path)
    args = parser.parse_args()
    if args.source_csv:
        export_rows(args.source_csv)
    history = pd.read_csv(HERE / "history_events.csv")
    target = pd.read_csv(HERE / "target_event.csv").iloc[0]
    draw_events(history, target)
    draw_update(history)
    print(f"Drew {len(history)} real historical events and one held-out target.")


if __name__ == "__main__":
    main()
