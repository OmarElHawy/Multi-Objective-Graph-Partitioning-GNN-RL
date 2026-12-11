"""Shared evaluation, result artifacts, and Windows-compatible solver deadlines."""

import hashlib
import json
import multiprocessing as mp
from collections.abc import Collection, Iterator, Mapping
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from graph_partitioning.baselines.common import (
    BaselineResult, PartitionConfig, PartitionMethod, run_method,
)
from graph_partitioning.data.preprocess import read_manifest
from graph_partitioning.data.serialization import json_bytes, json_hash, read_graph, topology_hash

from .metrics import PartitionGraph
from .objective import optimality_gap

PHASE3_SPLITS = frozenset({"train", "validation"})
SCHEMA_VERSION = 1


def select_records(bundle: Path, split: str, *, allowed_splits: Collection[str],
                   representative: bool = False) -> list[dict[str, Any]]:
    """Check split authorization before reading any dataset files."""
    if split not in allowed_splits:
        raise ValueError(f"Dataset split {split!r} is reserved for a later phase")
    rows = [row for row in read_manifest(bundle) if row["split"] == split]
    if not rows:
        raise ValueError(f"No graphs found for split {split!r}")
    if representative:
        examples = {}
        for row in rows:
            examples.setdefault((row["family"], row["nodes"]), row)
        return list(examples.values())
    return rows


def prepare_instance(bundle: Path, record: Mapping[str, Any]) -> PartitionGraph:
    graph = read_graph(bundle / record["path"])
    if topology_hash(graph) != record["topology_sha256"]:
        raise ValueError(f"Topology hash mismatch for {record['graph_id']}")
    return PartitionGraph.from_networkx(graph)


def inference_cap(record: Mapping[str, Any], configured_caps: Mapping[str, float]) -> float:
    if record["split"] == "external" and record["family"] == "snap_email_eu_core":
        return float(configured_caps["snap_full_graph"])
    if record["split"] != "external" and record["nodes"] <= 200:
        return float(configured_caps["synthetic_per_graph"])
    raise ValueError(f"No approved inference cap for {record['graph_id']}")


@dataclass(frozen=True)
class MethodJob:
    name: str
    method: PartitionMethod
    graph: PartitionGraph
    config: PartitionConfig
    seed: int
    settings: dict[str, Any]


def _worker(connection: Connection) -> None:
    try:
        connection.send("ready")
        while True:
            job = connection.recv()
            if job is None:
                return
            connection.send(("started", perf_counter()))
            result = run_method(job.name, job.method, job.graph, job.config, job.seed, job.settings)
            connection.send(result)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()


class TimedWorker:
    """Reuse a spawn worker and terminate it if a solver misses its wall-clock cap."""

    def __init__(self) -> None:
        self._context = mp.get_context("spawn")
        self._process = None
        self._connection = None

    def __enter__(self) -> "TimedWorker":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self, *, force: bool = False) -> None:
        process, connection = self._process, self._connection
        self._process = self._connection = None
        if process is None:
            return
        try:
            if process.is_alive() and not force:
                try:
                    connection.send(None)
                except (BrokenPipeError, EOFError, OSError):
                    pass
                process.join(1)
            if process.is_alive():
                process.terminate()
                process.join(1)
            if process.is_alive():
                process.kill()
                process.join()
        finally:
            connection.close()
            process.close()

    def _start(self) -> None:
        if self._process is not None and self._process.is_alive():
            return
        self.close(force=True)
        parent, child = self._context.Pipe()
        process = self._context.Process(target=_worker, args=(child,), daemon=True)
        try:
            process.start()
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self._process, self._connection = process, parent
        if not parent.poll(30) or parent.recv() != "ready":
            raise RuntimeError("Evaluation worker did not start")

    def run(self, job: MethodJob, cap_seconds: float) -> BaselineResult:
        if not 0 < cap_seconds < float("inf"):
            raise ValueError("Inference cap must be positive and finite")
        method_start = None
        try:
            self._start()
            self._connection.send(job)
            if not self._connection.poll(30):
                raise RuntimeError("Evaluation worker did not accept the prepared instance")
            state, method_start = self._connection.recv()
            if state != "started":
                raise RuntimeError("Evaluation worker returned an unexpected acknowledgment")
            remaining = max(0.0, cap_seconds - (perf_counter() - method_start))
            if not self._connection.poll(remaining):
                elapsed = perf_counter() - method_start
                self.close(force=True)
                return BaselineResult(job.name, "timeout", elapsed,
                                      error=f"Terminated solver after the {cap_seconds:g} s cap",
                                      device=None if "checkpoint_sha256" in job.settings else "cpu")
            result = self._connection.recv()
            if result.inference_seconds is not None and result.inference_seconds > cap_seconds:
                return BaselineResult(job.name, "timeout", result.inference_seconds,
                                      error=f"Solver missed the {cap_seconds:g} s cap", device=result.device)
        except (EOFError, BrokenPipeError, OSError, RuntimeError) as error:
            elapsed = perf_counter() - method_start if method_start is not None else None
            self.close(force=True)
            return BaselineResult(job.name, "error", elapsed,
                                  error=f"Evaluation worker failed: {type(error).__name__}: {error}",
                                  device=None if "checkpoint_sha256" in job.settings else "cpu")
        return result


def evaluation_row(
    record: Mapping[str, Any], result: BaselineResult, config: PartitionConfig,
    seed: int, method_settings: Mapping[str, Any], cap: float,
    *, exact: BaselineResult | None = None,
) -> dict[str, Any]:
    if result.method == "exact":
        exact = result
    exact_status = "not_attempted" if exact is None else exact.status
    if exact_status == "ok":
        exact_status = "optimal"
    metrics = result.metrics
    optimal = exact.metrics.objective if exact is not None and exact.metrics else None
    score = metrics.objective if metrics else None
    gap = optimality_gap(score, optimal, feasible=result.feasible is True,
                         exact_feasible=exact is not None and exact.feasible is True)
    if gap.value is not None and score < optimal:
        if optimal - score > 1e-12 * max(1, abs(optimal)):
            raise ValueError("Feasible objective is meaningfully below the reported exact optimum")
    config_hash = json_hash({"method": result.method, "settings": method_settings,
                             "partitioning": asdict(config), "inference_cap_seconds": cap})
    return {
        "schema_version": SCHEMA_VERSION,
        "method": result.method, "graph_id": record["graph_id"], "split": record["split"],
        "family": record["family"], "n": record["nodes"], "m": record["edges"],
        "k": config.partitions, "graph_seed": record["seed"], "eval_seed": seed,
        "train_seed": result.train_seed, "node_order": result.metadata.get("node_order"),
        **asdict(config.weights),
        "cut_weight": metrics.edge_cut if metrics else None,
        "cut_ratio": metrics.cut_ratio if metrics else None,
        "loads": metrics.partition_loads if metrics else None,
        "imbalance": metrics.imbalance if metrics else None,
        "overloaded_partitions": metrics.overloaded_partitions if metrics else None,
        "empty_partitions": metrics.empty_partitions if metrics else None,
        "total_overload": metrics.total_overload if metrics else None,
        "normalized_violation": metrics.normalized_violation if metrics else None,
        "fallback_count": result.fallback_count, "feasible": result.feasible, "objective": score,
        "exact_status": exact_status, "J_opt": optimal, "optimality_gap": gap.value,
        "gap_type": gap.status, "gap_units": gap.units,
        "inference_seconds": result.inference_seconds, "inference_cap_seconds": cap,
        "training_seconds": result.training_seconds, "device": result.device, "config_hash": config_hash,
        "checkpoint_path": result.checkpoint_path or method_settings.get("checkpoint_path"),
        "method_settings": dict(method_settings),
        "method_metadata": result.metadata, "status": result.status, "error": result.error,
        **({"checkpoint_sha256": method_settings["checkpoint_sha256"],
            "model_load_seconds": result.metadata.get("model_load_seconds")}
           if "checkpoint_sha256" in method_settings else {}),
    }


def evaluate_records(
    bundle: Path, records: list[dict[str, Any]], config: PartitionConfig,
    methods: Mapping[str, PartitionMethod], method_settings: Mapping[str, dict[str, Any]],
    seeds: Mapping[str, list[int]], caps: Mapping[str, float], worker: TimedWorker,
) -> Iterator[tuple[dict[str, Any], tuple[int, ...] | None]]:
    """Evaluate each method/seed and keep failures in the same result schema."""
    for record in records:
        graph = prepare_instance(bundle, record)
        cap = inference_cap(record, caps)
        for name, method in methods.items():
            settings = method_settings[name]
            for seed in seeds[name]:
                result = worker.run(MethodJob(name, method, graph, config, seed, settings), cap)
                yield evaluation_row(record, result, config, seed, settings, cap), result.assignment


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def jsonl_bytes(rows: Collection[dict[str, Any]]) -> bytes:
    return b"".join(map(json_bytes, rows))


def existing_bundle(output: Path, provenance: Mapping[str, Any]) -> bool:
    """Reuse a committed results bundle only if its inputs and files match."""
    if not output.exists():
        return False
    index = json.loads((output / "run.json").read_bytes())
    if index["input_hash"] != json_hash(provenance):
        raise ValueError(f"{output}: incompatible run; choose a different output directory")
    for name, digest in index["files"].items():
        if hashlib.sha256((output / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{output / name}: artifact checksum mismatch")
    return True


def publish_bundle(output: Path, provenance: Mapping[str, Any], files: Mapping[str, bytes]) -> None:
    """Publish complete results atomically and protect existing output folders."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase3-", dir=output.parent) as staging:
        target = Path(staging) / "bundle"
        target.mkdir()
        for name, body in files.items():
            (target / name).write_bytes(body)
        index = {"input_hash": json_hash(provenance), "provenance": dict(provenance),
                 "files": {name: hashlib.sha256(body).hexdigest() for name, body in files.items()}}
        (target / "run.json").write_bytes(json_bytes(index))
        target.rename(output)
