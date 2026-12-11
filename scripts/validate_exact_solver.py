"""Verify exact optimization against independent development-only enumeration."""

from itertools import product
from math import fsum, isclose
from pathlib import Path

from graph_partitioning.baselines import METHODS
from graph_partitioning.data.generators import generate_graph
from graph_partitioning.data.preprocess import load_config, read_manifest
from graph_partitioning.data.serialization import json_bytes, json_hash, topology_hash
from graph_partitioning.evaluation.metrics import PartitionGraph, partition_capacity
from graph_partitioning.evaluation.runner import (
    MethodJob, TimedWorker, evaluation_row, existing_bundle, inference_cap, jsonl_bytes,
    publish_bundle,
)

from _dataset_cli import ROOT, dataset_parser, settings
from evaluate_baselines import _common_config


def _full_reference(graph: PartitionGraph, config) -> float | None:
    """Enumerate both label orientations directly for small fixtures."""
    target, cap = partition_capacity(graph.total_node_load, 2, config.tolerance)
    best = None
    for assignment in product((0, 1), repeat=len(graph.node_loads)):
        loads = tuple(sum(load for node, load in enumerate(graph.node_loads) if assignment[node] == part)
                      for part in (0, 1))
        if min(loads) == 0 or max(loads) > cap:
            continue
        cut_weight = fsum(weight for u, v, weight in graph.edges if assignment[u] != assignment[v])
        cut = cut_weight / graph.total_edge_weight if graph.total_edge_weight else 0.0
        imbalance = max(loads) / target - 1
        candidate = config.weights.lambda_cut * cut + config.weights.lambda_balance * imbalance
        best = candidate if best is None else min(best, candidate)
    return best


def main() -> None:
    parser = dataset_parser(__doc__)
    parser.add_argument("--baseline-config", type=Path, default=Path("configs/baselines.yaml"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/phase3/exact-development"))
    args = parser.parse_args()
    experiment = settings(args.config)
    setup = load_config(ROOT / args.baseline_config)
    config = _common_config(ROOT / args.config, experiment)
    bundle = ROOT / (args.dataset or experiment["phase1"]["dataset_path"])
    existing_hashes = {row["topology_sha256"] for row in read_manifest(bundle)}
    synthetic = experiment["synthetic"]
    caps = experiment["budgets"]["inference_seconds"]
    development = setup["development_exact"]
    provenance = {"scope": "development_only", "plan": development, "family_settings": synthetic["families"],
                  "dataset_exclusion_hash": json_hash(sorted(existing_hashes)), "inference_caps": caps,
                  "experiment_hash": json_hash(experiment)}
    output = ROOT / args.output
    if existing_bundle(output, provenance):
        print(f"Verified existing development exact solver checks at {output}")
        return

    seed = development["first_graph_seed"]
    rows, assignments = [], []
    with TimedWorker() as worker:
        for family in synthetic["family_order"]:
            for size in development["node_sizes"]:
                options = synthetic["families"][family]
                if family == "er":
                    choices = [d for d in options["target_mean_degrees"] if d <= size - 1]
                    options = {**options, "target_mean_degrees": choices}
                for _ in range(1000):
                    candidate_seed = seed
                    seed += 1
                    graph, _, _ = generate_graph(family, size, candidate_seed, options)
                    digest = topology_hash(graph)
                    if digest not in existing_hashes:
                        break
                else:
                    raise ValueError(f"Could not find a distinct development topology for {family}, n={size}")
                existing_hashes.add(digest)
                prepared = PartitionGraph.from_networkx(graph)
                record = {"graph_id": f"dev-exact-{family}-n{size}-{candidate_seed}", "split": "development",
                          "family": family, "nodes": size, "edges": len(prepared.edges), "seed": candidate_seed}
                cap = inference_cap(record, caps)
                eval_seed = setup["evaluation_seeds"][0]
                result = worker.run(MethodJob("exact", METHODS["exact"], prepared, config, eval_seed, {}), cap)
                row = evaluation_row(record, result, config, eval_seed, {}, cap)
                checked = size <= 10
                reference = _full_reference(prepared, config) if checked else None
                row.update(topology_sha256=digest, independent_reference_checked=checked,
                           independent_reference_objective=reference)
                rows.append(row)
                if result.assignment is not None:
                    assignments.append({"graph_id": row["graph_id"], "assignment": result.assignment})
    passed = all(row["status"] == "ok" and row["feasible"]
                 and (not row["independent_reference_checked"]
                      or isclose(row["objective"], row["independent_reference_objective"], abs_tol=1e-12))
                 for row in rows)
    counts = {"fixtures": len(rows), "independent_full_enumeration": sum(r["independent_reference_checked"]
                                                                         for r in rows), "passed": passed}
    publish_bundle(output, provenance, {"results.jsonl": jsonl_bytes(rows),
                                       "assignments.jsonl": jsonl_bytes(assignments),
                                       "summary.json": json_bytes(counts)})
    if not passed:
        raise RuntimeError(f"Some exact solver checks failed. See {output}")
    print(f"Verified {len(rows)} separate development graphs, {counts['independent_full_enumeration']} with full reference enumeration")


if __name__ == "__main__":
    main()
