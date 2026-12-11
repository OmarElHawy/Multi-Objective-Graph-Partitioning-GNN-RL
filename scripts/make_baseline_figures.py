"""Render report-ready preliminary validation figures from saved Phase 3 results."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import networkx as nx
import numpy as np

from graph_partitioning.data.analysis import new_figure, save_figure, style_axis
from graph_partitioning.data.serialization import json_hash, read_graph
from graph_partitioning.evaluation.runner import existing_bundle, publish_bundle, read_jsonl, select_records
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from _dataset_cli import ROOT, dataset_parser, settings

METHOD_LABELS = {"random_feasible": "Random Feasible", "greedy": "Greedy",
                 "kernighan_lin": "Kernighan–Lin", "metis": "METIS"}
METHOD_COLORS = {"random_feasible": "#57718C", "greedy": "#0C7A71",
                 "kernighan_lin": "#2557AA", "metis": "#896319"}
PARTITION_COLORS = ("#2557AA", "#0C7A71")
CUT_COLOR = "#B55023"


def _bar_metric(summary: dict, metric: str, title: str, label: str, target: Path) -> None:
    feasible = metric == "feasibility_rate"
    scope = "successful_metrics" if metric == "inference_seconds" else "feasible_only_metrics"
    pairs = []
    unavailable = []
    for method in METHOD_LABELS:
        if method not in summary:
            continue
        stats = summary[method]
        source = stats[scope].get(metric)
        values = source["across_graphs"] if source else None
        value = stats["feasibility_rate"] if feasible and stats["successful"] else None
        if values is not None:
            value = values["mean"]
        if value is None:
            unavailable.append(METHOD_LABELS[method])
            continue
        pairs.append((method, value, values["sd"] if values else None))
    if not pairs:
        raise ValueError(f"No measured validation values for {metric}")
    detail = ("Validation split · feasible assignments divided by all attempts" if feasible else
              "Validation split · graph-level mean ± sample SD, averaged within graph over seeds")
    fig, axis = new_figure(title, detail)
    fig.subplots_adjust(bottom=0.21, left=0.15)
    positions = np.arange(len(pairs))
    unit_scale = 1000 if metric == "inference_seconds" else 1
    for index, (method, value, sd) in enumerate(pairs):
        axis.bar(index, value * unit_scale, yerr=None if sd is None else sd * unit_scale,
                 capsize=4, width=0.55, color=METHOD_COLORS[method], error_kw={"linewidth": 1.25})
    axis.set_xticks(positions, [METHOD_LABELS[method] for method, _, _ in pairs])
    lower_bound = min(value - (sd or 0) for _, value, sd in pairs) * unit_scale
    axis.set_ylim(bottom=min(0.0, lower_bound * 1.15))
    if feasible:
        axis.set_ylim(0, 1.08)
        axis.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    style_axis(axis, "Baseline method", label)
    if unavailable:
        fig.text(0.07, 0.045, ", ".join(unavailable) + " unavailable in the evaluated environment.",
                 color="#46576D", fontsize=9)
    save_figure(fig, target)


def _plot_partitions(bundle: Path, assignment_rows: list[dict], target: Path) -> None:
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    record = next(row for row in records if row["family"] == "sbm" and row["nodes"] == 50)
    assignments = {}
    for row in sorted(assignment_rows, key=lambda item: item["eval_seed"]):
        if row["graph_id"] == record["graph_id"] and row["split"] == "validation":
            assignments.setdefault(row["method"], row)
    methods = [method for method in METHOD_LABELS if method in assignments]
    if not methods:
        raise ValueError("No saved assignments for the prespecified validation example")
    graph = read_graph(bundle / record["path"])
    positions = nx.spring_layout(graph, seed=63000, iterations=90)
    fig, axes = plt.subplots(1, len(methods), squeeze=False, figsize=(10.8, 4.4))
    fig.subplots_adjust(left=0.05, right=0.98, top=0.69, bottom=0.16, wspace=0.23)
    fig.text(0.055, 0.95, "Baseline partitions on the same validation graph", va="top",
             fontsize=17, fontweight="bold", color="#14263C")
    fig.text(0.055, 0.86, f"{record['graph_id']} · 50 nodes · {record['edges']} edges · first recorded evaluation seed",
             va="top", fontsize=9.5, color="#46576D")
    for method, axis in zip(methods, axes.flat, strict=True):
        labels = assignments[method]["assignment"]
        internal, crossing = [], []
        for u, v in graph.edges:
            (internal if labels[u] == labels[v] else crossing).append((u, v))
        nx.draw_networkx_edges(graph, positions, edgelist=internal, ax=axis, width=0.6,
                               edge_color="#91A1B3", alpha=0.58)
        nx.draw_networkx_edges(graph, positions, edgelist=crossing, ax=axis, width=0.75,
                               edge_color=CUT_COLOR, alpha=0.63)
        nx.draw_networkx_nodes(graph, positions, ax=axis, node_size=41, edgecolors="white", linewidths=0.55,
                               node_color=[PARTITION_COLORS[labels[node]] for node in graph])
        axis.set_title(f"{METHOD_LABELS[method]}\n{len(crossing)} cut edges · loads {labels.count(0)}/{labels.count(1)}",
                       color="#14263C", fontsize=10.5)
        axis.set_axis_off()
    handles = [Line2D([], [], linestyle="none", marker="o", color=color, label=f"Partition {idx}")
               for idx, color in enumerate(PARTITION_COLORS)]
    handles.append(Line2D([], [], color=CUT_COLOR, label="Cut edge"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.029), ncols=3, frameon=False)
    save_figure(fig, target)


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/phase3/validation"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/phase3/figures"))
    args = parser.parse_args()
    experiment = settings(args.config)
    bundle = ROOT / (args.dataset or experiment["phase1"]["dataset_path"])
    source, output = ROOT / args.results, ROOT / args.output
    run = json.loads((source / "run.json").read_bytes())
    if run["provenance"]["split"] != "validation" or not existing_bundle(source, run["provenance"]):
        raise ValueError("Figures require a verified validation results bundle")
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    if json_hash(records) != run["provenance"]["dataset_hash"]:
        raise ValueError("Figure dataset does not match the validation results")
    summary = json.loads((source / "summary.json").read_bytes())
    provenance = {"schema": 3, "source_split": "validation", "evaluation": run["input_hash"],
                  "result_artifacts": run["files"]}
    if existing_bundle(output, provenance):
        print(f"Verified existing validation figures at {output}")
        return
    metrics = [
        ("objective", "Baseline objective on validation graphs", "Common objective J"),
        ("cut_ratio", "Edge-cut ratio on validation graphs", "Cut ratio"),
        ("imbalance", "Load imbalance on validation graphs", "Load imbalance"),
        ("inference_seconds", "CPU inference time on validation graphs", "Inference time (ms)"),
        ("feasibility_rate", "Feasible assignments on validation graphs", "Feasible attempts (%)"),
    ]
    with TemporaryDirectory(prefix="phase3-figures-") as temp:
        staging = Path(temp)
        with matplotlib.rc_context({"font.family": "DejaVu Sans"}):
            for metric, title, label in metrics:
                _bar_metric(summary, metric, title, label, staging / f"{metric}.png")
            _plot_partitions(bundle, read_jsonl(source / "assignments.jsonl"), staging / "example_partitions.png")
        publish_bundle(output, provenance, {path.name: path.read_bytes() for path in staging.iterdir()})
    print(f"Published six preliminary validation figures to {output}")


if __name__ == "__main__":
    main()
