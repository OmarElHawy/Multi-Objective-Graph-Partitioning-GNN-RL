"""Plot Phase 4 smoke logs and complete autonomous assignments."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from graph_partitioning.data.analysis import save_figure, style_axis
from graph_partitioning.data.serialization import read_graph
from graph_partitioning.evaluation.runner import existing_bundle, publish_bundle, read_jsonl, select_records
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

from _dataset_cli import ROOT, dataset_parser, settings

LABELS = {"graphsage_dqn": "GraphSAGE-DQN", "mlp_dqn": "MLP-DQN", "imitation": "GraphSAGE imitation"}
COLORS = {"graphsage_dqn": "#2557AA", "mlp_dqn": "#0C7A71", "imitation": "#8E502A"}
CUT = "#AB582E"
PARTITIONS = ("#2557AA", "#0C7A71")


def figure(title, detail, axes_count, *, width=9.8):
    fig, axes = plt.subplots(1, axes_count, figsize=(width, 4.3), squeeze=False)
    fig.subplots_adjust(top=0.72, bottom=0.17, left=0.075, right=0.97, wspace=0.38)
    fig.text(0.065, 0.95, title, fontsize=17, weight="bold", va="top", color="#14263C")
    fig.text(0.065, 0.862, detail, fontsize=9.2, va="top", color="#46576D")
    return fig, axes[0]


def line(axis, rows, x, y, method, *, raw=False):
    values = [(row[x], row[y]) for row in rows if row.get(y) is not None]
    if values:
        xs, ys = zip(*values)
        axis.plot(xs, ys, label=LABELS[method], color=COLORS[method], marker="." if raw else "o",
                  markersize=1.8 if raw else 4.5, linewidth=0.65 if raw else 1.4, alpha=0.8 if raw else 1)


def plot_dqn(data, output):
    fig, axes = figure("Phase 4 smoke training for DQN",
                       "Seed 11 · 5,000 environment steps per method · unsmoothed observations", 3, width=11.8)
    for method in ("mlp_dqn", "graphsage_dqn"):
        rows = data[method]
        line(axes[0], rows["episodes"], "environment_steps", "reward", method, raw=True)
        line(axes[1], rows["steps"], "learner_updates", "loss", method, raw=True)
    # Both DQN methods follow the identical prescribed epsilon schedule.
    line(axes[2], data["mlp_dqn"]["steps"], "environment_steps", "epsilon", "mlp_dqn", raw=True)
    for axis, (xlabel, ylabel) in zip(axes, [("Environment steps", "Episode return"),
                                             ("Learner updates", "Huber loss"), ("Environment steps", "Epsilon")]):
        style_axis(axis, xlabel, ylabel)
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, output)


def plot_validation(data, output):
    fig, axes = figure("Phase 4 smoke validation",
                       "Nine identical validation graphs · CPU rollouts · completed budget percentage", 2)
    for method, rows in data.items():
        maximum = rows["validation"][-1]["point"]
        values = [{**row, "progress": 100 * row["point"] / maximum} for row in rows["validation"]]
        # Distinct line styles keep tied GraphSAGE and imitation results visible.
        for axis, metric in zip(axes, ("objective", "feasible_rate"), strict=True):
            line(axis, values, "progress", metric, method)
            if method == "imitation":
                axis.lines[-1].set_linestyle("--")
                axis.lines[-1].set_marker("x")
    style_axis(axes[0], "Budget completed (%)", "Mean common J")
    style_axis(axes[1], "Budget completed (%)", "Feasible graphs (%)")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_ylim(0, 1.025)
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, output)


def plot_imitation(rows, output):
    fig, axes = figure("Phase 4 smoke imitation learning",
                       "Frozen Greedy labels · teacher-forced validation and autonomous rollouts are separate", 2)
    line(axes[0], rows["steps"], "learner_updates", "loss", "imitation", raw=True)
    axes[0].lines[-1].set_label("Training batch")
    line(axes[0], rows["validation"], "learner_updates", "teacher_validation_loss", "graphsage_dqn")
    axes[0].lines[-1].set_label("Teacher-forced validation")
    line(axes[1], rows["validation"], "learner_updates", "teacher_validation_accuracy", "imitation")
    style_axis(axes[0], "Optimizer updates", "Masked cross-entropy")
    style_axis(axes[1], "Optimizer updates", "Teacher-action accuracy (%)")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_ylim(0, 1)
    axes[0].legend(frameon=False, fontsize=8)
    save_figure(fig, output)


def plot_partitions(bundle, source, output):
    records = select_records(bundle, "validation", allowed_splits={"validation"})
    record = next(row for row in records if row["family"] == "sbm" and row["nodes"] == 50)
    graph = read_graph(bundle / record["path"])
    assignments = {row["method"]: row["assignment"] for row in read_jsonl(source / "assignments.jsonl")
                   if row["graph_id"] == record["graph_id"] and row["method"] in LABELS}
    if set(assignments) != set(LABELS):
        raise ValueError("A learned method lacks the matched autonomous example")
    fig, axes = figure("Phase 4 smoke autonomous partitions",
                       f"{record['graph_id']} · final checkpoints · shared layout · orange edges cross partitions",
                       3, width=11.3)
    positions = nx.spring_layout(graph, seed=63000)
    for axis, method in zip(axes, LABELS):
        labels = assignments[method]
        crossing, interior = [], []
        for u, v in graph.edges:
            (crossing if labels[u] != labels[v] else interior).append((u, v))
        nx.draw_networkx_edges(graph, positions, edgelist=interior, ax=axis,
                               edge_color="#91A1B3", width=0.55, alpha=0.55)
        nx.draw_networkx_edges(graph, positions, edgelist=crossing, ax=axis, edge_color=CUT, width=0.65, alpha=0.65)
        nx.draw_networkx_nodes(graph, positions, node_color=[PARTITIONS[labels[i]] for i in graph],
                               node_size=37, edgecolors="white", linewidths=0.5, ax=axis)
        axis.set_title(f"{LABELS[method]}\n{len(crossing)} cut edges · loads {labels.count(0)}/{labels.count(1)}",
                       fontsize=10.5, color="#14263C")
        axis.set_axis_off()
    handles = [Line2D([], [], marker="o", linestyle="none", color=color, label=f"Partition {i}")
               for i, color in enumerate(PARTITIONS)]
    handles.append(Line2D([], [], color=CUT, label="Cut edge"))
    fig.legend(handles=handles, loc="lower center", frameon=False, ncols=3, bbox_to_anchor=(0.5, 0.03))
    save_figure(fig, output)


def main():
    parser = dataset_parser(__doc__)
    parser.add_argument("--run", type=Path, nargs="+", required=True)
    parser.add_argument("--evaluation", type=Path, default=Path("results/phase4/validation-last"))
    parser.add_argument("--output", type=Path, default=Path("results/phase4/figures"))
    args = parser.parse_args()
    experiment = settings(args.config)
    bundle = ROOT / experiment["phase1"]["dataset_path"]
    source, output = ROOT / args.evaluation, ROOT / args.output
    index = json.loads((source / "run.json").read_bytes())
    if index["provenance"]["split"] != "validation" or not existing_bundle(source, index["provenance"]):
        raise ValueError("A verified Phase 4 validation evaluation is required")
    data, fingerprints = {}, {}
    for path in args.run:
        run = ROOT / path
        metadata = json.loads((run / "summary.json").read_bytes())
        method = metadata["method"]
        if metadata["status"] != "completed" or method in data:
            raise ValueError("Expected one completed smoke run for each learned method")
        if index["provenance"]["jobs"][method]["settings"]["checkpoint_sha256"] != metadata["last_checkpoint_sha256"]:
            raise ValueError("Example assignments must come from the last smoke checkpoints")
        files = ["steps", "validation", *(["episodes"] if method != "imitation" else [])]
        data[method] = {name: read_jsonl(run / f"{name}.jsonl") for name in files}
        fingerprints[method] = {name: hashlib.sha256((run / f"{name}.jsonl").read_bytes()).hexdigest() for name in files}
    if data.keys() != LABELS.keys():
        raise ValueError("Provide all three learned smoke runs")
    provenance = {"scope": "phase4_smoke_figures", "logs": fingerprints, "evaluation": index["input_hash"]}
    if existing_bundle(output, provenance):
        print(f"Verified existing Phase 4 smoke figures at {output}")
        return
    with TemporaryDirectory(prefix="phase4-figures-") as tmp:
        staging = Path(tmp)
        plot_dqn(data, staging / "dqn_training.png")
        plot_validation(data, staging / "validation.png")
        plot_imitation(data["imitation"], staging / "imitation_training.png")
        plot_partitions(bundle, source, staging / "autonomous_partitions.png")
        publish_bundle(output, provenance, {path.name: path.read_bytes() for path in staging.iterdir()})
    print(f"Saved four Phase 4 smoke figures to {output}")


if __name__ == "__main__":
    main()
