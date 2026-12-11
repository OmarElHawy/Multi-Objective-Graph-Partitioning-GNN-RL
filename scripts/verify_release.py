"""Verify GitHub release inputs and recompute summaries from saved output only."""

import argparse
import ast
import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("results/phase5e")
PROTOCOL_SHA256 = "8d120a5030b148fb07fafc26d9de08080fe1d1ac98721c3b6b955859497b2e0b"
DATASET_COUNTS = {
    "train": 900, "validation": 180, "test": 225, "exact": 90,
    "size_generalization": 150, "external": 1,
}
PRIMARY_METHODS = (
    "kernighan_lin", "imitation", "greedy", "mlp_dqn", "graphsage_dqn", "random_feasible",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def canonical_hash(value):
    serialized = json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256((serialized + "\n").encode("utf-8")).hexdigest()


def read_json(root, relative):
    return json.loads((root / relative).read_bytes())


def verify_dataset(root, dataset):
    manifest = root / dataset["manifest_path"]
    require(sha256(manifest) == dataset["manifest_sha256"], "Dataset manifest SHA-256 mismatch")
    frozen_records = {
        row["graph_id"]: row for cohort in dataset["cohorts"].values() for row in cohort["records"]
    }
    counts = Counter()
    missing_external = 0
    for line in manifest.read_bytes().splitlines():
        entry = json.loads(line)
        counts[entry["split"]] += 1
        graph_path = manifest.parent / entry["path"]
        if entry["split"] == "external" and not graph_path.exists():
            missing_external += 1
            continue
        graph = json.loads(graph_path.read_bytes())
        topology = [entry["nodes"], [edge[:2] for edge in graph["edges"]]]
        require(canonical_hash(topology) == entry["topology_sha256"],
                f"Topology SHA-256 mismatch in {entry['graph_id']}")
        if entry["graph_id"] in frozen_records:
            record = frozen_records[entry["graph_id"]]
            require(sha256(graph_path) == record["graph_file_sha256"],
                    f"Graph-file SHA-256 mismatch in {entry['graph_id']}")
    require(counts == DATASET_COUNTS, f"Unexpected dataset counts: {counts}")
    return {"counts": dict(counts), "external_payloads_absent": missing_external}


def verify_checkpoints(root, protocol):
    settings = protocol["checkpoints"]
    registry_path = root / settings["registry_path"]
    require(sha256(registry_path) == settings["registry_sha256"], "Registry SHA-256 mismatch")
    registry = json.loads(registry_path.read_bytes())
    candidates = registry["candidates"]
    require(len({row["checkpoint"] for row in candidates}) == len(candidates) == 45,
            "Unexpected unique checkpoint count")
    for row in candidates:
        require(sha256(root / row["checkpoint"]) == row["checkpoint_sha256"],
                f"Checkpoint SHA-256 mismatch: {row['checkpoint']}")
    return len(candidates)


def verify_group_outcomes(root, protocol_hash, summary):
    statuses = Counter()
    count = 0
    for cohort in summary["evaluation_group_integrity"].values():
        for group in cohort["groups"]:
            path = root / group["path"]
            digest = path.with_suffix(".json.sha256").read_text(encoding="utf-8").split()[0]
            require(sha256(path) == digest, f"Evaluation group SHA-256 mismatch: {group['path']}")
            data = json.loads(path.read_bytes())
            require(data["protocol_sha256"] == protocol_hash, f"Wrong protocol: {group['path']}")
            require(len(data["rows"]) == group["graph_rows"], f"Wrong row count: {group['path']}")
            require(data["checkpoint_sha256"] == group["checkpoint_sha256"],
                    f"Wrong checkpoint for group: {group['path']}")
            statuses.update(row["status"] for row in data["rows"])
            count += 1
    require(count == 232, f"Unexpected group count: {count}")
    require(statuses == {"completed_feasible": 27768, "completed_infeasible": 829,
                         "backend_unavailable": 466}, f"Unexpected outcome counts: {statuses}")
    return {"groups": count, "outcome_counts": dict(statuses)}


def verify_primary_table(root, summary):
    by_method = defaultdict(lambda: defaultdict(dict))
    kept = Counter()
    with (root / RESULTS / "test-results.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            method = row["method_key"]
            if method not in PRIMARY_METHODS or row["is_alias"].lower() == "true":
                continue
            require(row["status"] == "completed_feasible", f"Unexpected primary status: {method}")
            seed = row["training_seed"] or row["evaluation_seed"]
            graph_values = by_method[method][seed]
            require(row["graph_id"] not in graph_values, f"Duplicate primary graph: {method}")
            graph_values[row["graph_id"]] = float(row["common_objective"])
            kept[method] += 1
    with (root / RESULTS / "aggregate-results.csv").open(encoding="utf-8", newline="") as handle:
        aggregates = {row["method_key"]: row for row in csv.DictReader(handle) if row["cohort"] == "test"}
    means = {}
    for method in PRIMARY_METHODS:
        runs = by_method[method]
        graph_ids = set(next(iter(runs.values())))
        require(len(graph_ids) == 225 and all(graph_ids == set(rows) for rows in runs.values()),
                f"Primary graph coverage incomplete: {method}")
        learned = method in {"imitation", "mlp_dqn", "graphsage_dqn"}
        if learned:
            require(set(runs) == {"11", "22", "33", "44", "55"}, f"Wrong training seeds: {method}")
            measurements = [statistics.fmean(rows.values()) for rows in runs.values()]
            axis = "seeds"
        else:
            measurements = [statistics.fmean(rows[graph] for rows in runs.values())
                            for graph in sorted(graph_ids)]
            axis = "graphs"
        reported = summary["method_comparison"][method]
        aggregate = aggregates[method]
        means[method] = {
            "mean_j": statistics.fmean(measurements), "feasibility_rate": 1.0, "attempts": kept[method],
            f"sample_sd_across_{axis}": statistics.stdev(measurements),
        }
        require(math.isclose(means[method]["mean_j"],
                             float(aggregate[f"common_objective_mean_across_{axis}"]), abs_tol=1e-12),
                f"Primary objective does not match aggregate: {method}")
        require(math.isclose(means[method][f"sample_sd_across_{axis}"],
                             float(aggregate[f"common_objective_sample_sd_across_{axis}"]), abs_tol=1e-12),
                f"Primary uncertainty does not match aggregate: {method}")
        require(reported["feasibility_rate"] == 1.0 and reported["attempted_evaluations"] == kept[method],
                f"Primary feasibility does not match summary: {method}")
    random_runs = by_method["random_feasible"]
    random_by_graph = {graph: statistics.fmean(rows[graph] for rows in random_runs.values())
                       for graph in next(iter(random_runs.values()))}
    paired_improvement = statistics.fmean(
        statistics.fmean(100.0 * (random_by_graph[graph] - value) / random_by_graph[graph]
                         for graph, value in rows.items() if random_by_graph[graph] > 0)
        for rows in by_method["graphsage_dqn"].values()
    )
    with (root / RESULTS / "performance-metrics-summary.csv").open(encoding="utf-8", newline="") as handle:
        reported = next(row for row in csv.DictReader(handle)
                        if row["cohort"] == "test" and row["method_key"] == "graphsage_dqn")
    require(math.isclose(paired_improvement, float(reported["improvement_over_random_percent"]), abs_tol=1e-12),
            "Matched improvement does not match the frozen performance table")
    means["graphsage_dqn"]["improvement_over_random_percent"] = paired_improvement
    return means


def verify_docs(root):
    scanned = 0
    for filename in ("README.md", "EXPERIMENTS.md", "REPRODUCIBILITY.md"):
        content = (root / filename).read_text(encoding="utf-8")
        targets = re.findall(r"\]\(([^)\s]+)\)|<img\b[^>]*\bsrc=\"([^\"]+)\"", content)
        for markdown, html in targets:
            link = urlsplit(markdown or html)
            if not link.scheme and not link.netloc and link.path:
                require((root / unquote(link.path)).exists(), f"Broken {filename} link: {link.path}")
                scanned += 1
    screenshots = root / "assets/dashboard"
    for name in ("overview", "graph-explorer", "side-by-side", "method-comparison"):
        data = (screenshots / f"{name}.jpg").read_bytes()
        require(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9"), f"Invalid JPEG: {name}")
    return scanned


def verify(root):
    protocol = read_json(root, RESULTS / "protocol.json")
    protocol_sha256 = protocol.pop("protocol_sha256")
    require(canonical_hash(protocol) == protocol_sha256 == PROTOCOL_SHA256, "Protocol SHA-256 mismatch")
    summary = read_json(root, RESULTS / "phase5e-summary.json")
    require(summary["protocol_sha256"] == protocol_sha256, "Wrong protocol in summary")
    portable = read_json(root, "docs/portable-provenance.json")
    for path, lineage in portable.items():
        require(sha256(root / path) == lineage["portable_sha256"], f"Portable SHA-256 mismatch: {path}")
    syntax_count = 0
    for folder in ("src", "scripts", "tests", "dashboard"):
        for path in (root / folder).rglob("*.py"):
            ast.parse(path.read_bytes(), filename=path.relative_to(root).as_posix())
            syntax_count += 1
    return {
        "protocol_sha256": protocol_sha256,
        "dataset": verify_dataset(root, protocol["dataset"]),
        "checkpoints_verified": verify_checkpoints(root, protocol),
        "evaluation_groups": verify_group_outcomes(root, protocol_sha256, summary),
        "held_out_primary_methods": verify_primary_table(root, summary),
        "relative_links_checked": verify_docs(root),
        "portable_artifacts_verified": len(portable),
        "python_sources_parsed": syntax_count,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(verify(args.root.resolve()), indent=2, sort_keys=True))
