"""Deterministic policy rollouts and worker-local trusted checkpoint reuse."""

import hashlib
import io
from collections import OrderedDict
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from graph_partitioning.agents.dqn import greedy_action
from graph_partitioning.agents.phase5b import parameter_sha256
from graph_partitioning.baselines.common import MethodOutcome, PartitionConfig
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.models.checkpoint import decode_checkpoint
from graph_partitioning.models.inputs import GraphStore
from graph_partitioning.models.q_network import ModelSpec, build_model

_CACHE = OrderedDict()


def load_worker_model(path: Path, expected_hash: str, expected_spec: dict, device: torch.device,
                      expected_parameter_hash: str | None = None):
    """Hash every supplied checkpoint and load weights once per content/spec/device."""
    start = perf_counter()
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    for key in list(_CACHE):
        if key[0] == path and key[1] != actual:
            del _CACHE[key]
    if actual != expected_hash:
        raise ValueError(f"Checkpoint content hash changed for {path}")
    spec = ModelSpec(**expected_spec)
    key = path, actual, spec, str(device)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        model, metadata = _CACHE[key]
        if expected_parameter_hash is not None and metadata.get("parameter_sha256") != expected_parameter_hash:
            raise ValueError("Cached checkpoint parameters differ from the registered candidate")
        return model, spec, metadata, 0.0, perf_counter() - start
    identity_time = perf_counter() - start
    load_start = perf_counter()
    checkpoint = decode_checkpoint(io.BytesIO(raw))
    if checkpoint["model_spec"] != asdict(spec):
        raise ValueError("Checkpoint architecture differs from the requested evaluation")
    actual_parameter_hash = parameter_sha256(checkpoint["online"])
    if expected_parameter_hash is not None and actual_parameter_hash != expected_parameter_hash:
        raise ValueError("Checkpoint parameter hash differs from the registered candidate")
    model = build_model(spec)
    model.load_state_dict(checkpoint["online"])
    model.to(device).eval()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    metadata = {"training_seed": checkpoint["training_seed"],
                "training_seconds": checkpoint["training_seconds"], "aligned_run": checkpoint["run_id"],
                "parameter_sha256": actual_parameter_hash}
    _CACHE[key] = model, metadata
    if len(_CACHE) > 6:
        _CACHE.popitem(last=False)
    return model, spec, metadata, perf_counter() - load_start, identity_time


def rollout_model(model, spec, graph, config: PartitionConfig, device, seed: int,
                  graph_id: str, *, check_deadline=lambda: None):
    env = GraphPartitionEnv(graph, tolerance=config.tolerance, mask_overload=config.mask_overload,
                            evaluation_weights=config.weights)
    store = GraphStore()
    obs, info = env.reset(seed=seed, options={"node_order": config.node_order})
    order = info["node_order"]
    genuine_decisions = 0
    forced_decisions = 0
    for _ in order:
        check_deadline()
        valid_actions = int(obs["action_mask"].sum())
        if valid_actions == 2:
            genuine_decisions += 1
        elif valid_actions == 1:
            forced_decisions += 1
        else:
            raise RuntimeError("A nonterminal policy observation has no valid action")
        state = store.snapshot(graph_id, obs, order)
        action = greedy_action(model, spec, state, store, device)
        obs, _, terminated, truncated, info = env.step(action)
    if not terminated or truncated:
        raise RuntimeError("Autonomous policy rollout did not complete")
    info = {**info, "genuine_decisions": genuine_decisions,
            "forced_nonempty_preserving_decisions": forced_decisions}
    return tuple(map(int, obs["assignment"])), info, order


def learned_method(graph, config, seed, settings):
    device = torch.device(settings["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        return MethodOutcome(status="unavailable", error="CUDA is unavailable in this worker", device=None)
    torch.set_num_threads(settings["cpu_threads"])
    path = Path(settings["checkpoint_path"]).resolve()
    model, spec, metadata, load_time, identity_time = load_worker_model(
        path, settings["checkpoint_sha256"], settings["model_spec"], device,
        settings.get("parameter_sha256"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    assignment, info, order = rollout_model(model, spec, graph, config, device, seed, "inference")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    return MethodOutcome(assignment, metadata={"model_load_seconds": load_time,
                                               "checkpoint_hash_seconds": identity_time,
                                               "node_order": list(order), **metadata},
                         fallback_count=info["fallback_count"], checkpoint_path=settings["checkpoint_path"],
                         train_seed=metadata["training_seed"], training_seconds=metadata["training_seconds"],
                         device=str(device), inference_seconds=elapsed)
