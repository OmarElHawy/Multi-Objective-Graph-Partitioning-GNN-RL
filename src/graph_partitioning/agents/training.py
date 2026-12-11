"""Phase 4 training loops, validation, and resumable local run artifacts."""

import copy
import hashlib
import json
import platform
import random
import subprocess
from dataclasses import asdict, replace
from math import isclose
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import psutil
import torch
import torch_geometric

from graph_partitioning.baselines.common import PartitionConfig
from graph_partitioning.data.preprocess import load_config
from graph_partitioning.data.serialization import json_bytes, json_hash
from graph_partitioning.data.teacher import collect_teacher, frozen_teacher, per_cell
from graph_partitioning.env.partition_env import GraphPartitionEnv
from graph_partitioning.evaluation.learned import rollout_model
from graph_partitioning.evaluation.objective import ObjectiveWeights
from graph_partitioning.evaluation.runner import prepare_instance, select_records
from graph_partitioning.models.checkpoint import read_checkpoint, save_checkpoint
from graph_partitioning.models.imitation_policy import masked_cross_entropy
from graph_partitioning.models.inputs import GraphStore, model_batch
from graph_partitioning.models.q_network import ModelSpec, build_model
from graph_partitioning.utils.profile import Profile
from graph_partitioning.utils.seed import seed_everything

from .dqn import DQNAgent, DQNConfig, masked_values
from .phase5b import (load_teacher_examples, parameter_sha256, read_phase5b_config, sample_episode_graph,
                      verify_protocol as verify_phase5b_protocol)
from .phase5c import VARIANTS as PHASE5C_VARIANTS, read_phase5c_config, verify_phase5c_protocol
from .pilot import make_cohorts, protocol_core, require_fresh_pilot, source_identity, stack, verify_protocol
from .replay_buffer import Transition

VARIANTS = ("full", "no_graphsage", "no_overload_mask", "no_balance_reward",
            "sensitivity_02", "sensitivity_05", "sensitivity_08")


def model_config(method: str, variant: str, annealing: dict, defaults: dict, common: dict):
    if variant not in VARIANTS or (method == "imitation" and variant != "full"):
        raise ValueError("Unsupported method and ablation combination")
    ablation = annealing["ablations"].get(variant, {})
    if variant == "no_graphsage":
        method = "mlp_dqn"
    weights = dict(defaults["objective"])
    weights.update({key: value for key, value in ablation.items() if key in weights})
    if variant.startswith("sensitivity_"):
        index = ("sensitivity_02", "sensitivity_05", "sensitivity_08").index(variant)
        cut = annealing["reward_sensitivity"]["lambda_cut"][index]
        weights.update(lambda_cut=cut, lambda_balance=round(1 - cut, 12))
    config = PartitionConfig(defaults["problem"]["partitions"], defaults["problem"]["capacity_tolerance"],
                             ObjectiveWeights(**common["objective"]), defaults["environment"]["node_order"],
                             ablation.get("mask_overload", defaults["environment"]["mask_overload"]))
    return method, config, ObjectiveWeights(**weights)


def hardware(device: torch.device, root: Path) -> dict:
    revision = None
    try:
        git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5)
        revision = git.stdout.strip() if git.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"python": platform.python_version(), "torch": str(torch.__version__), "pyg": torch_geometric.__version__,
            "numpy": np.__version__, "os": platform.platform(), "processor": platform.processor(),
            "cpu_cores": psutil.cpu_count(logical=False), "ram_bytes": psutil.virtual_memory().total,
            "threads": torch.get_num_threads(), "git_revision": revision, "device": str(device),
            "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def _metrics(info: dict) -> dict:
    metrics = info["metrics"]
    return {"reward": info["episode_return"], "length": info["assignments_made"],
            "cut_ratio": metrics.cut_ratio, "imbalance": metrics.imbalance, "feasible": metrics.feasible,
            "objective": metrics.objective, "fallback_count": info["fallback_count"],
            "normalized_violation": metrics.normalized_violation}


class TrainingRun:
    def __init__(self, *, root: Path, config_path: Path, bundle: Path, output: Path,
                 method: str, preset: str, variant: str, seed: int, device: str,
                 teacher: Path, resume: Path | None = None, protocol: Path | None = None,
                 profile_mode: str | None = None, repetition: int = 0, remaining_seconds: float | None = None,
                 phase5c_variant: str | None = None, phase5d_variant: str | None = None) -> None:
        require_fresh_pilot(preset, variant, resume)
        if preset in {"phase5b", "phase5c"} and (variant != "full" or resume is not None):
            raise ValueError("Phase 5B/5C runs must be fresh full-method runs from their original seed")
        if preset == "phase5c" and phase5c_variant not in PHASE5C_VARIANTS:
            raise ValueError("Phase 5C requires one of its two frozen algorithm variants")
        if preset != "phase5c" and phase5c_variant is not None:
            raise ValueError("Phase 5C variants are not accepted by other training presets")
        if (preset == "phase5d") != (phase5d_variant is not None):
            raise ValueError("Phase 5D runs require a Phase 5D variant, and other presets reject one")
        self.root = root
        experiment = load_config(config_path)
        directory = config_path.parent
        defaults = load_config(directory / experiment["defaults"])
        common = load_config(directory / experiment["evaluation"]["common_objective_config"])
        hyper = load_config(directory / experiment["training_config"])
        method, self.config, self.reward = model_config(method, variant, experiment, defaults, common)
        if not defaults["environment"]["enforce_nonempty"]:
            raise ValueError("Phase 4 keeps the nonempty-partition safeguard")
        if preset not in {"debug", "smoke", "pilot", "benchmark", "phase5b", "phase5c", "phase5d"} or (
                method == "imitation" and preset not in {"smoke", "pilot", "phase5b"}):
            raise ValueError("Unsupported training preset and method")
        self.phase5a = preset in {"pilot", "benchmark"}
        self.phase5b = preset == "phase5b"
        self.phase5c = preset == "phase5c"
        self.phase5d = preset == "phase5d"
        self.phase5c_variant = phase5c_variant
        self.phase5d_variant = phase5d_variant
        self.phase5b_protocol = None
        self.phase5b_options = None
        self.phase5c_protocol = None
        self.phase5c_options = None
        self.phase5d_protocol = None
        self.phase5d_options = None
        self.target_algorithm = "standard"
        self.label_swap_augmentation = False
        self.preset = preset
        self.spec = ModelSpec(method, **hyper["graphsage"])
        self.dqn_config = DQNConfig(**hyper["dqn"])
        self.settings = dict(hyper["phase4"])
        mode = profile_mode or ("normal" if self.phase5a or self.phase5b or self.phase5c or self.phase5d
                                else "detailed")
        self.device = torch.device(device)
        if self.device.type not in {"cpu", "cuda"} or self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(f"Requested training device is unavailable: {device}")
        self.bundle = bundle
        self.seed = seed
        self.eval_seed = experiment["seeds"]["evaluation"]
        provenance = {}
        if self.phase5a:
            cohort, self.train_rows, self.val_rows = make_cohorts(config_path, bundle)
            core = protocol_core(config_path, cohort)
            options = core["configurations"]["phase5a"]
            if seed not in core["training_seeds"]:
                raise ValueError("Phase 5A uses only the approved training seeds")
            identity = source_identity(root)
            if preset == "pilot":
                if protocol is None:
                    raise ValueError("Pilot requires the prespecified protocol artifact")
                protocol_hash = verify_protocol(protocol, core, self.device, mode, identity["source_sha256"], teacher)
            else:
                protocol_hash = None
            self.settings.update(cpu_threads=options["cpu_threads"],
                                 validation_interval_steps=options["monitor_interval_steps"],
                                 imitation={**options["imitation"], "training_graphs_per_family_size":
                                            experiment["budgets"]["pilot"]["graphs_per_family_size"],
                                            "validation_interval_updates":
                                            options["imitation"]["monitor_interval_updates"]})
            provenance = {"cohort": cohort, "protocol_sha256": protocol_hash, **identity, "stack": stack(),
                          "profile_mode": mode, "restart_policy": core["resume_policy"], "repetition": repetition}
        elif self.phase5b:
            self.phase5b_options = read_phase5b_config(root)
            if protocol is None:
                raise ValueError("Phase 5B requires the frozen protocol artifact")
            if seed not in self.phase5b_options["training_seeds"]:
                raise ValueError("Seed is outside the prespecified Phase 5B training seeds")
            if self.device.type != torch.device(self.phase5b_options["device"]).type or mode != "normal":
                raise ValueError("Phase 5B requires the frozen CPU device and normal profiling mode")
            self.phase5b_protocol = verify_phase5b_protocol(protocol, root)
            full_train = select_records(bundle, "train", allowed_splits={"train"})
            full_validation = select_records(bundle, "validation", allowed_splits={"validation"})
            if ([row["graph_id"] for row in full_train] != self.phase5b_protocol["data"]["training_ids"]
                    or [row["graph_id"] for row in full_validation] !=
                    self.phase5b_protocol["data"]["validation_ids"]):
                raise ValueError("Phase 5B splits changed after protocol freeze")
            self.train_rows = full_train
            self.val_rows = per_cell(
                full_validation,
                self.phase5b_options["validation"]["monitor_graphs_per_family_size"])
            if [row["graph_id"] for row in self.val_rows] != self.phase5b_protocol["validation"]["monitor_graph_ids"]:
                raise ValueError("Intermediate validation graph IDs differ from the frozen protocol")
            self.settings.update(
                cpu_threads=self.phase5b_options["cpu_threads"],
                validation_per_family_size=self.phase5b_options["validation"]["monitor_graphs_per_family_size"],
                validation_interval_steps=self.phase5b_options["dqn"]["checkpoint_steps"][1],
                checkpoint_steps=self.phase5b_options["dqn"]["checkpoint_steps"],
                imitation={**self.settings["imitation"],
                           "training_graphs_per_family_size": 100,
                           "optimizer_updates": self.phase5b_options["imitation"]["optimizer_updates"],
                           "checkpoint_updates": self.phase5b_options["imitation"]["checkpoint_updates"],
                           "validation_interval_updates":
                           self.phase5b_options["imitation"]["checkpoint_updates"][1]})
            provenance = {
                "protocol_sha256": self.phase5b_protocol["protocol_sha256"],
                "source_inventory_sha256": self.phase5b_protocol["source_inventory"]["sha256"],
                "training_graph_ids_sha256": self.phase5b_protocol["data"]["training_manifest_sha256"],
                "full_validation_ids_sha256": self.phase5b_protocol["data"]["validation_manifest_sha256"],
                "teacher_dataset_sha256": self.phase5b_protocol["imitation"]["training_file_sha256"],
                "device_policy": self.phase5b_protocol["device_policy"],
                "graph_sampling_policy": self.phase5b_protocol["graph_sampling"],
                "restart_policy": self.phase5b_protocol["restart_policy"],
                "profile_mode": mode,
                "software_stack": self.phase5b_protocol["software_stack"],
            }
        elif self.phase5c:
            self.phase5c_options = read_phase5c_config(root)
            if method != "graphsage_dqn" or seed not in self.phase5c_options["training_seeds"]:
                raise ValueError("Phase 5C uses only GraphSAGE-DQN variants and its five frozen seeds")
            if protocol is None:
                raise ValueError("Phase 5C requires the frozen protocol artifact")
            if self.device.type != "cpu" or self.device.type != self.phase5c_options["device"]:
                raise ValueError("Phase 5C requires the frozen CPU device policy")
            if mode != self.phase5c_options["profile_mode"]:
                raise ValueError("Phase 5C requires its frozen profiling mode")
            self.phase5c_protocol = verify_phase5c_protocol(protocol, root)
            variant_options = self.phase5c_options["variants"][phase5c_variant]
            self.target_algorithm = variant_options["target_algorithm"]
            self.label_swap_augmentation = bool(variant_options["label_swap_augmentation"])
            if variant_options["model_method"] != method:
                raise ValueError("Phase 5C variant model method differs from the requested method")
            full_train = select_records(bundle, "train", allowed_splits={"train"})
            full_validation = select_records(bundle, "validation", allowed_splits={"validation"})
            if ([row["graph_id"] for row in full_train] != self.phase5c_protocol["data"]["training_ids"]
                    or [row["graph_id"] for row in full_validation] !=
                    self.phase5c_protocol["data"]["validation_ids"]):
                raise ValueError("Phase 5C data splits changed after protocol freeze")
            self.train_rows = full_train
            self.val_rows = per_cell(full_validation,
                                     self.phase5c_options["validation"]["monitor_graphs_per_family_size"])
            if [row["graph_id"] for row in self.val_rows] != self.phase5c_protocol["validation"]["monitor_graph_ids"]:
                raise ValueError("Phase 5C monitor IDs differ from the frozen protocol")
            self.settings.update(
                cpu_threads=self.phase5c_options["cpu_threads"],
                validation_per_family_size=self.phase5c_options["validation"]["monitor_graphs_per_family_size"],
                validation_interval_steps=self.phase5c_options["dqn"]["checkpoint_steps"][1],
                checkpoint_steps=self.phase5c_options["dqn"]["checkpoint_steps"])
            provenance = {
                "protocol_sha256": self.phase5c_protocol["protocol_sha256"],
                "source_inventory_sha256": self.phase5c_protocol["source_inventory"]["sha256"],
                "training_graph_ids_sha256": self.phase5c_protocol["data"]["training_manifest_sha256"],
                "full_validation_ids_sha256": self.phase5c_protocol["data"]["validation_manifest_sha256"],
                "device_policy": self.phase5c_protocol["device_policy"],
                "graph_sampling_policy": self.phase5c_protocol["graph_sampling"],
                "restart_policy": self.phase5c_protocol["restart_policy"],
                "profile_mode": mode,
                "software_stack": self.phase5c_protocol["software_stack"],
                "phase5c_variant": phase5c_variant,
                "target_algorithm": self.target_algorithm,
                "label_swap_augmentation": self.label_swap_augmentation,
            }
        elif self.phase5d:
            from .phase5d import VARIANTS as PHASE5D_VARIANTS, read_phase5d_config, verify_phase5d_protocol

            self.phase5d_options = read_phase5d_config(root)
            if (method != "graphsage_dqn" or phase5d_variant not in PHASE5D_VARIANTS
                    or seed not in self.phase5d_options["training_seeds"]):
                raise ValueError("Phase 5D uses only its four GraphSAGE-DQN ablations and five frozen seeds")
            if protocol is None:
                raise ValueError("Phase 5D requires its frozen protocol artifact")
            if self.device.type != "cpu" or mode != self.phase5d_options["profile_mode"]:
                raise ValueError("Phase 5D requires the frozen CPU device and normal profiling mode")
            if resume is not None:
                raise ValueError("Phase 5D uses restart-only attempts; resumable checkpoints are not accepted")
            self.phase5d_protocol = verify_phase5d_protocol(protocol, root)
            variant_protocol = self.phase5d_protocol["variant_configurations"][phase5d_variant]
            if (self.config.mask_overload != variant_protocol["mask_overload"]
                    or asdict(self.reward) != variant_protocol["training_reward_weights"]):
                raise ValueError("Resolved model_config variant differs from the frozen Phase 5D protocol")
            full_train = select_records(bundle, "train", allowed_splits={"train"})
            full_validation = select_records(bundle, "validation", allowed_splits={"validation"})
            if ([row["graph_id"] for row in full_train] != self.phase5d_protocol["training_pool"]["graph_ids"]
                    or [row["graph_id"] for row in full_validation] !=
                    self.phase5d_protocol["validation"]["graph_ids"]):
                raise ValueError("Phase 5D training/validation split identity changed after freeze")
            self.train_rows = full_train
            self.val_rows = per_cell(full_validation,
                                     self.phase5d_options["validation"]["monitor_graphs_per_family_size"])
            if [row["graph_id"] for row in self.val_rows] != self.phase5d_protocol["validation_monitor_ids"]:
                raise ValueError("Phase 5D monitor graph IDs differ from the frozen protocol")
            self.settings.update(cpu_threads=self.phase5d_options["cpu_threads"],
                                 validation_per_family_size=self.phase5d_options["validation"][
                                     "monitor_graphs_per_family_size"],
                                 validation_interval_steps=self.phase5d_options["dqn"]["checkpoint_steps"][1],
                                 checkpoint_steps=self.phase5d_options["dqn"]["checkpoint_steps"])
            provenance = {
                "protocol_sha256": self.phase5d_protocol["protocol_sha256"],
                "source_inventory_sha256": self.phase5d_protocol["source_inventory"]["sha256"],
                "training_graph_ids_sha256": self.phase5d_protocol["training_pool"]["graph_ids_sha256"],
                "full_validation_ids_sha256": self.phase5d_protocol["validation"]["graph_ids_sha256"],
                "device_policy": {"device": "cpu", "cpu_threads": self.phase5d_options["cpu_threads"]},
                "graph_sampling_policy": self.phase5d_protocol["matched_sampling"],
                "restart_policy": self.phase5d_protocol["restart_policy"],
                "profile_mode": mode, "phase5d_variant": phase5d_variant,
                "variant_configuration": variant_protocol,
            }
        else:
            self.train_rows = select_records(bundle, "train", allowed_splits={"train"})
            self.val_rows = per_cell(select_records(bundle, "validation", allowed_splits={"validation"}),
                                     self.settings["validation_per_family_size"])
        torch.set_num_threads(self.settings["cpu_threads"])
        self.train_graphs, self.val_graphs = {}, {
            row["graph_id"]: prepare_instance(bundle, row) for row in self.val_rows}
        self.store = GraphStore()
        stage_name = "pilot" if self.phase5a else "main" if self.phase5b or self.phase5c or self.phase5d else preset
        stage = experiment["budgets"][stage_name]
        if self.phase5b or self.phase5c or self.phase5d:
            phase_options = (self.phase5b_options if self.phase5b else
                             self.phase5c_options if self.phase5c else self.phase5d_options)
            self.budget = (self.phase5b_options["imitation"]["optimizer_updates"] if method == "imitation"
                           else phase_options["dqn"]["environment_steps_per_seed"])
            method_cap = (self.phase5b_options["imitation"]["max_seconds_per_run"]
                          if self.phase5b and method == "imitation" else
                          phase_options["dqn"]["max_seconds_per_run"])
            self.cap = min(stage["seconds_per_seed"], method_cap)
        else:
            self.budget = (self.settings["imitation"]["optimizer_updates"] if method == "imitation"
                           else stage["environment_steps_per_seed"])
            self.cap = stage["seconds_per_seed"]
        if remaining_seconds is not None:
            self.cap = min(self.cap, remaining_seconds)
        if self.cap <= 0:
            raise TimeoutError("The configured cumulative compute cap is exhausted")
        if preset == "benchmark":
            self.budget = options["benchmark"]["environment_steps"]
        self.teacher = frozen_teacher(teacher, bundle) if method == "imitation" else None
        self.resume = read_checkpoint(resume)[0] if resume else None
        self.manifest_hash = hashlib.sha256((bundle / "graphs.jsonl").read_bytes()).hexdigest()
        config = {"model_spec": asdict(self.spec), "dqn": hyper["dqn"], "settings": self.settings,
                  "partition": asdict(self.config), "reward": asdict(self.reward), "preset": preset,
                  "variant": variant, "budget": self.budget, "cap_seconds": self.cap,
                  "phase5c_variant": phase5c_variant, "target_algorithm": self.target_algorithm,
                  "phase5d_variant": phase5d_variant,
                  "label_swap_augmentation": self.label_swap_augmentation,
                  "seed": seed, "evaluation_seed": self.eval_seed, "device": str(self.device),
                  "manifest_sha256": self.manifest_hash, "validation_ids": [row["graph_id"] for row in self.val_rows],
                  "imitation_training_ids": ([row["graph_id"] for row in per_cell(self.train_rows,
                                               self.settings["imitation"]["training_graphs_per_family_size"])]
                                             if self.teacher else []), "frozen_teacher": self.teacher, **provenance}
        self.config_hash = json_hash(config)
        if self.resume is not None and self.resume["config_hash"] != self.config_hash:
            raise ValueError("Checkpoint resumption requires matching configuration and manifest")
        run_id = f"{method}-{preset}-{variant}-s{seed}-{self.device.type}-{self.config_hash[:10]}"
        if resume:
            run_id += "-resume-" + hashlib.sha256(resume.read_bytes()).hexdigest()[:8]
        self.path = output / run_id
        self.path.mkdir(parents=True, exist_ok=False)
        self.run_id = run_id
        self.relative_path = self.path.relative_to(root).as_posix() if self.path.is_relative_to(root) else str(self.path)
        (self.path / "config.json").write_bytes(json_bytes(config))
        (self.path / "metadata.json").write_bytes(json_bytes(
            {**hardware(self.device, root), **provenance, "config_sha256": self.config_hash}))
        self.steps = self.updates = self.episodes = 0
        self.partial_episode_steps = 0
        self.losses = []
        self.validation = []
        self.replay_measurements = {}
        self.profile = Profile(self.device, mode)
        self.measured_from = self.measured_seconds = None
        self.target_syncs = []
        self.supervision = {}
        self.peak_rss = 0
        self.process = psutil.Process()
        self.elapsed_before = self.resume["training_seconds"] if self.resume else 0.0
        self.start = perf_counter()
        self.rng = random.Random(seed)
        seed_everything(seed, self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def elapsed(self) -> float:
        return self.elapsed_before + perf_counter() - self.start

    def check_deadline(self) -> None:
        if self.elapsed() >= self.cap:
            raise TimeoutError(f"{self.preset} reached the {self.cap}-second run cap")

    def log(self, file: str, entry: dict) -> None:
        with self.profile.measure("logging"):
            with (self.path / f"{file}.jsonl").open("ab") as stream:
                stream.write(json_bytes({"environment_steps": self.steps, "learner_updates": self.updates,
                                         "elapsed_seconds": self.elapsed(), **entry}))

    def sample_memory(self) -> None:
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

    def _checkpoint(self, filename: str, model, optimizer, agent: DQNAgent | None, validation: dict | None):
        np_state = np.random.get_state()
        payload = {"model_spec": asdict(self.spec), "online": model.state_dict(),
                   "target": agent.target.state_dict() if agent else None, "optimizer": optimizer.state_dict(),
                   "environment_steps": self.steps, "learner_updates": self.updates,
                   "epsilon": self.dqn_config.epsilon(self.steps, self.budget) if agent else None,
                   "completed_episodes": self.episodes, "training_seed": self.seed, "graph_rng": self.rng.getstate(),
                   "python_rng": random.getstate(), "numpy_rng": (np_state[0], np_state[1].tolist(), *np_state[2:]),
                   "exploration_rng": agent.exploration.getstate() if agent else None,
                   "replay_rng": agent.replay.rng.getstate() if agent else None,
                   "torch_rng": torch.get_rng_state(),
                   "cuda_rng": torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
                   "manifest_sha256": self.manifest_hash, "config_hash": self.config_hash,
                   "protocol_sha256": (self.phase5b_protocol["protocol_sha256"] if self.phase5b else
                                       self.phase5c_protocol["protocol_sha256"] if self.phase5c else None),
                    "source_inventory_sha256": (self.phase5b_protocol["source_inventory"]["sha256"]
                                                if self.phase5b else
                                                self.phase5c_protocol["source_inventory"]["sha256"]
                                                if self.phase5c else
                                                self.phase5d_protocol["source_inventory"]["sha256"]
                                                if self.phase5d else None),
                   "validation": validation, "run_id": self.run_id, "training_seconds": self.elapsed(),
                    "replay_saved": False, "resume_boundary":
                    "restart_only" if self.phase5a or self.phase5b or self.phase5c or self.phase5d
                    else "new_episode_empty_replay"}
        if self.phase5a or self.phase5b or self.phase5c or self.phase5d:
            payload = {key: payload[key] for key in ("model_spec", "online", "environment_steps", "learner_updates",
                       "completed_episodes", "training_seed", "manifest_sha256", "config_hash",
                       "run_id", "training_seconds", "replay_saved", "resume_boundary", "validation")}
        if self.phase5b:
            payload["protocol_sha256"] = self.phase5b_protocol["protocol_sha256"]
            payload["source_inventory_sha256"] = self.phase5b_protocol["source_inventory"]["sha256"]
        if self.phase5c:
            payload.update(protocol_sha256=self.phase5c_protocol["protocol_sha256"],
                           source_inventory_sha256=self.phase5c_protocol["source_inventory"]["sha256"],
                           phase5c_variant=self.phase5c_variant,
                           target_algorithm=self.target_algorithm,
                           label_swap_augmentation=self.label_swap_augmentation)
        if self.phase5d:
            payload.update(protocol_sha256=self.phase5d_protocol["protocol_sha256"],
                           source_inventory_sha256=self.phase5d_protocol["source_inventory"]["sha256"],
                           phase5d_variant=self.phase5d_variant,
                           training_reward_weights=asdict(self.reward),
                           mask_overload=self.config.mask_overload,
                           common_evaluation_weights=asdict(self.config.weights),
                           checkpoint_point=self.steps)
        target = self.path / "checkpoints" / filename
        with self.profile.measure("checkpoint"):
            digest = save_checkpoint(target, payload)
        return f"{self.relative_path}/checkpoints/{filename}", digest

    def _restore(self, model, optimizer, agent: DQNAgent | None) -> None:
        if self.resume is None:
            return
        state = self.resume
        model.load_state_dict(state["online"])
        optimizer.load_state_dict(state["optimizer"])
        self.steps, self.updates, self.episodes = (state[k] for k in
                                                   ("environment_steps", "learner_updates", "completed_episodes"))
        self.rng.setstate(state["graph_rng"])
        random.setstate(state["python_rng"])
        n = state["numpy_rng"]
        np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if agent:
            agent.target.load_state_dict(state["target"])
            agent.exploration.setstate(state["exploration_rng"])
            agent.replay.rng.setstate(state["replay_rng"])
            agent.updates = self.updates

    def _validate(self, model, optimizer, agent: DQNAgent | None, teacher_forced: dict | None = None):
        cpu = torch.device("cpu")
        validation_model = model if self.device.type == "cpu" else copy.deepcopy(model).to(cpu)
        rows = []
        with self.profile.measure("validation_inference"):
            for row in self.val_rows:
                self.check_deadline()
                key = row["graph_id"]
                assignment, info, _ = rollout_model(validation_model, self.spec, self.val_graphs[key],
                                                    self.config, cpu, self.eval_seed, key,
                                                    check_deadline=self.check_deadline)
                rows.append({"graph_id": key, "graph_seed": row["seed"], "assignment": assignment, **_metrics(info)})
        result = {"objective": mean(row["objective"] for row in rows),
                  "feasible_rate": mean(row["feasible"] for row in rows), "rows": rows,
                  "evaluation_seed": self.eval_seed, "evaluation_device": "cpu", **(teacher_forced or {})}
        point = self.steps if agent else self.updates
        path, digest = self._checkpoint(f"{point:06d}.pt", model, optimizer, agent, result)
        entry = {**result, "checkpoint": path, "sha256": digest, "point": point}
        self.validation.append(entry)
        self.log("validation", entry)

    def _train_dqn(self, agent: DQNAgent) -> None:
        self._validate(agent.online, agent.optimizer, agent)
        while self.steps < self.budget:
            self.check_deadline()
            row = sample_episode_graph(self.rng, self.train_rows)
            key = row["graph_id"]
            with self.profile.measure("environment"):
                if key not in self.train_graphs:
                    self.train_graphs[key] = prepare_instance(self.bundle, row)
                env = GraphPartitionEnv(self.train_graphs[key], tolerance=self.config.tolerance,
                                        reward_weights=self.reward, evaluation_weights=self.config.weights,
                                        mask_overload=self.config.mask_overload)
                obs, info = env.reset(seed=self.seed, options={"node_order": self.config.node_order})
            state = self.store.snapshot(key, obs, info["node_order"])
            completed = False
            while not completed and self.steps < self.budget:
                self.check_deadline()
                epsilon = self.dqn_config.epsilon(self.steps, self.budget)
                action = agent.action(state, self.store, epsilon)
                with self.profile.measure("environment"):
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    next_state = self.store.snapshot(key, next_obs, state.node_order)
                    agent.replay.append(Transition(state, action, reward, next_state, terminated, truncated))
                self.steps += 1
                self.partial_episode_steps = info["assignments_made"]
                state = next_state
                completed = terminated or truncated
                update = {}
                if self.dqn_config.should_update(self.steps, len(agent.replay)):
                    update = agent.learn(self.store)
                    self.updates = agent.updates
                    self.losses.append(update["loss"])
                    if update.get("target_synchronized"):
                        self.target_syncs.append(self.updates)
                if self.phase5a or self.phase5b or self.phase5c or self.phase5d:
                    update.update(action=action, valid_action_count=int(obs["action_mask"].sum()),
                                  reward=reward, terminal=terminated, truncated=truncated,
                                  exploratory=agent.last_exploratory)
                    obs = next_obs
                self.log("steps", {"epsilon": epsilon, "replay_size": len(agent.replay),
                                   "graph_id": key, "graph_seed": row["seed"], **update})
                if completed:
                    if terminated and not truncated:
                        if (self.phase5a or self.phase5b or self.phase5c or self.phase5d) and not isclose(
                                info["episode_return"], -info["reward_objective"],
                                rel_tol=1e-9, abs_tol=1e-9):
                            raise RuntimeError("Terminal reward-return identity failed")
                        self.episodes += 1
                        self.log("episodes", {"graph_id": key, "graph_seed": row["seed"], **_metrics(info)})
                        self.partial_episode_steps = 0
                    else:
                        self.log("interruptions", {"reason": "truncated", "partial_steps": self.partial_episode_steps})
                if (self.steps in (1000, 5000)
                        or (self.phase5b or self.phase5c or self.phase5d)
                        and self.steps in (10000, 20000, 30000)):
                    self._measure_replay(agent)
                if self.preset == "benchmark" and self.steps == self.dqn_config.warmup_transitions:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    self.measured_from = perf_counter()
                if self.preset == "benchmark" and self.steps == self.budget:
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)
                    self.measured_seconds = perf_counter() - self.measured_from
                if self.phase5b or self.phase5c or self.phase5d:
                    should_validate = self.steps in self.settings["checkpoint_steps"]
                else:
                    should_validate = (self.steps == self.budget or
                                       self.steps % self.settings["validation_interval_steps"] == 0)
                if should_validate:
                    self._validate(agent.online, agent.optimizer, agent)
                if self.steps % 100 == 0:
                    self.sample_memory()

    def _measure_replay(self, agent):
        if len(agent.replay):
            self.replay_measurements[str(len(agent.replay))] = {
                "snapshot_bytes": agent.replay.measured_bytes(), "static_array_bytes": self.store.static_bytes(),
                "graphs_cached": len(self.store.graphs)}

    def _teacher_pass(self, model, examples, store, *, optimizer=None):
        is_train = optimizer is not None
        model.train(is_train)
        with torch.set_grad_enabled(is_train):
            batch = model_batch([ex.state for ex in examples], store, graph=True,
                                device=self.device, profile=self.profile)
            labels = torch.tensor([ex.action for ex in examples], dtype=torch.long, device=self.device)
            with self.profile.measure("learner_forward" if is_train else "teacher_validation_forward", synchronize=True):
                logits = model(batch)
                loss = masked_cross_entropy(logits, labels, batch.mask)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                with self.profile.measure("backward", synchronize=True):
                    loss.backward()
                component_gradients = {}
                if is_train and (self.phase5b or self.phase5c):
                    for name in ("encoder", "head"):
                        module = getattr(model, name, None)
                        if module is not None:
                            norms = [parameter.grad.detach().norm() for parameter in module.parameters()
                                     if parameter.grad is not None]
                            if norms:
                                component_gradients[f"{name}_gradient_norm"] = float(torch.stack(norms).norm())
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), self.dqn_config.gradient_clip,
                                                          error_if_nonfinite=True)
                with self.profile.measure("optimizer", synchronize=True):
                    optimizer.step()
            accuracy = (masked_values(logits.detach(), batch.mask).argmax(1) == labels).float().mean().item()
        return (float(loss.detach().item()), accuracy, float(norm.item()) if is_train else None,
                component_gradients if is_train else {})

    def _train_imitation(self, model, optimizer) -> None:
        preferred = per_cell(self.train_rows, self.settings["imitation"]["training_graphs_per_family_size"])
        coefficient = self.teacher["coefficient"]
        if self.phase5b:
            teacher_path = self.root / self.phase5b_protocol["imitation"]["training_file"]
            index_path = self.root / self.phase5b_protocol["imitation"]["graph_index_file"]
            training = load_teacher_examples(teacher_path, index_path, self.train_rows,
                                             self.bundle, self.config, self.store)
            if len(preferred) != 900:
                raise ValueError("Phase 5B imitation must use all 900 training graphs")
        else:
            training = collect_teacher(self.bundle, preferred, coefficient, self.config, self.store,
                                       seed=self.seed)
        self.supervision = {"teacher_graphs": len(preferred), "unique_decisions": len(training),
                            "sampled_examples": 0}
        if self.phase5b:
            self.supervision.update(teacher_dataset=self.phase5b_protocol["imitation"]["training_file"],
                                    teacher_dataset_sha256=
                                    self.phase5b_protocol["imitation"]["training_file_sha256"])
        val_store = GraphStore()
        evaluation = collect_teacher(self.bundle, self.val_rows, coefficient, self.config, val_store,
                                     split="validation", seed=self.eval_seed)
        if not self.phase5b:
            with (self.path / "teacher_train.jsonl").open("wb") as stream:
                for ex in training:
                    state = asdict(ex.state)
                    state["assignment"] = np.frombuffer(ex.state.assignment, dtype=np.int8).tolist()
                    state["action_mask"] = list(ex.state.action_mask)
                    stream.write(json_bytes({**state, "teacher_action": ex.action}))
        batch_size = self.dqn_config.batch_size

        def validate():
            outcomes = []
            for offset in range(0, len(evaluation), batch_size):
                self.check_deadline()
                batch = evaluation[offset:offset + batch_size]
                loss, accuracy, _, _ = self._teacher_pass(model, batch, val_store)
                outcomes.append((loss, accuracy, len(batch)))
            self._validate(model, optimizer, None, {
                "teacher_validation_loss": sum(loss * n for loss, _, n in outcomes) / len(evaluation),
                "teacher_validation_accuracy": sum(accuracy * n for _, accuracy, n in outcomes) / len(evaluation),
                "teacher_validation_decisions": len(evaluation)})

        validate()
        while self.updates < self.budget:
            self.check_deadline()
            batch = self.rng.sample(training, min(batch_size, len(training)))
            loss, accuracy, gradient, component_gradients = self._teacher_pass(
                model, batch, self.store, optimizer=optimizer)
            self.updates += 1
            self.losses.append(loss)
            self.supervision["sampled_examples"] += len(batch)
            self.log("steps", {"loss": loss, "teacher_training_accuracy": accuracy,
                               "gradient_norm_before_clip": gradient, "batch_decisions": len(batch),
                               **component_gradients})
            self.sample_memory()
            if self.phase5b:
                should_validate = self.updates in self.settings["imitation"]["checkpoint_updates"]
            else:
                should_validate = (self.updates == self.budget or
                                   self.updates % self.settings["imitation"]["validation_interval_updates"] == 0)
            if should_validate:
                validate()

    def train(self) -> dict:
        agent = None
        initial_parameter_sha256 = None
        if self.spec.method == "imitation":
            model = build_model(self.spec).to(self.device)
            optimizer = torch.optim.Adam(model.parameters(), lr=self.dqn_config.learning_rate)
        else:
            agent = DQNAgent(self.spec, self.dqn_config, self.device, self.seed + 1,
                             target_algorithm=self.target_algorithm,
                             label_swap_augmentation=self.label_swap_augmentation,
                             augmentation_seed=(self.seed + 2_000_003 if self.phase5c else None))
            agent.profile = self.profile
            agent.diagnostics = self.phase5a or self.phase5b or self.phase5c or self.phase5d
            model, optimizer = agent.online, agent.optimizer
            initial_parameter_sha256 = parameter_sha256(agent.online.state_dict())
        self._restore(model, optimizer, agent)
        start_steps, start_updates = self.steps, self.updates
        status, error = "completed", None
        failure = None
        try:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            if agent:
                self._train_dqn(agent)
                if self.phase5a or self.phase5b or self.phase5c or self.phase5d:
                    expected = sum(self.dqn_config.should_update(step, min(step, self.dqn_config.replay_capacity))
                                   for step in range(1, self.budget + 1))
                    interval = self.dqn_config.target_update_learner_steps
                    if self.updates != expected or self.target_syncs != list(range(interval, expected + 1, interval)):
                        raise RuntimeError("Unexpected learner update or target synchronization schedule")
                    if self.phase5b and (self.steps != 30000 or self.updates != 7250):
                        raise RuntimeError("Phase 5B DQN run missed the frozen 30,000/7,250 budgets")
                    if self.phase5c and (self.steps != self.budget or self.updates != self.phase5c_options["dqn"]["expected_learner_updates"]):
                        raise RuntimeError("Phase 5C DQN run missed the frozen environment-step/update budgets")
                    if self.phase5d and (self.steps != self.budget or self.updates != self.phase5d_options["dqn"]["expected_learner_updates"]):
                        raise RuntimeError("Phase 5D DQN run missed the frozen environment-step/update budgets")
            else:
                self._train_imitation(model, optimizer)
        except (KeyboardInterrupt, TimeoutError) as exc:
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "timeout"
            error = str(exc) or type(exc).__name__
        except Exception as exc:
            failure = exc
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        if agent:
            self._measure_replay(agent)
        self.sample_memory()
        validation = self.validation[-1] if self.validation else None
        last, last_hash = self._checkpoint("last.pt", model, optimizer, agent, validation)
        best = min(self.validation, key=lambda row: (-row["feasible_rate"], row["objective"], row["point"]),
                   default=None)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        duration = self.elapsed()
        summary = {"status": status, "error": error, "run_id": self.run_id, "method": self.spec.method,
                   "seed": self.seed, "device": str(self.device), "environment_steps": self.steps,
                   "learner_updates": self.updates, "completed_episodes": self.episodes,
                   "incomplete_episode_steps": self.partial_episode_steps,
                   "first_loss": self.losses[0] if self.losses else None,
                   "last_loss": self.losses[-1] if self.losses else None,
                   "parameters": sum(p.numel() for p in model.parameters()), "training_seconds": duration,
                   "env_steps_per_second": (self.steps - start_steps) / (duration - self.elapsed_before),
                   "learner_updates_per_second": (self.updates - start_updates) / (duration - self.elapsed_before),
                   "peak_sampled_rss_bytes": self.peak_rss,
                   "peak_cuda_allocated_bytes": (torch.cuda.max_memory_allocated(self.device)
                                                 if self.device.type == "cuda" else None),
                   "replay_measurements": self.replay_measurements, "profile": self.profile.as_dict(),
                   "validation_points": len(self.validation), "best_validation": best,
                   "last_checkpoint": last, "last_checkpoint_sha256": last_hash}
        if self.phase5a:
            if self.supervision:
                self.supervision["effective_dataset_passes"] = (self.supervision["sampled_examples"] /
                                                                self.supervision["unique_decisions"])
            summary.update(preset=self.preset, config_sha256=self.config_hash, target_syncs=self.target_syncs,
                           resume_policy="restart_from_original_seed", supervision=self.supervision,
                           warm_measurement_seconds=self.measured_seconds, peak_cuda_reserved_bytes=(
                               torch.cuda.max_memory_reserved(self.device) if self.device.type == "cuda" else None))
        if self.phase5b:
            if self.supervision:
                self.supervision["effective_dataset_passes"] = (
                    self.supervision["sampled_examples"] / self.supervision["unique_decisions"])
            summary.update(
                preset=self.preset, config_sha256=self.config_hash,
                protocol_sha256=self.phase5b_protocol["protocol_sha256"],
                source_inventory_sha256=self.phase5b_protocol["source_inventory"]["sha256"],
                target_syncs=self.target_syncs, resume_policy="restart_from_original_seed",
                training_graph_pool_size=len(self.train_rows),
                training_graph_sampling="uniform manifest-order episode sampling with replacement",
                validation_monitor_ids=[row["graph_id"] for row in self.val_rows],
                checkpoint_schedule=(self.settings["imitation"]["checkpoint_updates"]
                                     if self.spec.method == "imitation"
                                     else self.settings["checkpoint_steps"]),
                supervision=self.supervision)
        if self.phase5c:
            summary.update(
                preset=self.preset, config_sha256=self.config_hash,
                protocol_sha256=self.phase5c_protocol["protocol_sha256"],
                source_inventory_sha256=self.phase5c_protocol["source_inventory"]["sha256"],
                phase5c_variant=self.phase5c_variant, target_algorithm=self.target_algorithm,
                label_swap_augmentation=self.label_swap_augmentation,
                target_syncs=self.target_syncs, resume_policy="restart_from_original_seed",
                training_graph_pool_size=len(self.train_rows),
                training_graph_sampling="uniform manifest-order episode sampling with replacement",
                validation_monitor_ids=[row["graph_id"] for row in self.val_rows],
                checkpoint_schedule=self.settings["checkpoint_steps"],
                initial_parameter_sha256=initial_parameter_sha256,
                graph_sampling_sequence_sha256=hashlib.sha256("\n".join(
                    json.loads(line)["graph_id"] for line in (self.path / "steps.jsonl").read_text(
                        encoding="utf-8").splitlines() if json.loads(line).get("graph_id")
                ).encode("utf-8")).hexdigest(),
            )
        if self.phase5d:
            episodes_path = self.path / "episodes.jsonl"
            episode_graph_ids = ([json.loads(line)["graph_id"] for line in
                                  episodes_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                                 if episodes_path.exists() else [])
            if self.partial_episode_steps:
                step_rows = [json.loads(line) for line in (self.path / "steps.jsonl").read_text(
                    encoding="utf-8").splitlines() if line.strip()]
                if not step_rows or not step_rows[-1].get("graph_id"):
                    raise RuntimeError("Cannot identify the incomplete final episode's training graph")
                episode_graph_ids.append(step_rows[-1]["graph_id"])
            summary.update(
                preset=self.preset, config_sha256=self.config_hash,
                protocol_sha256=self.phase5d_protocol["protocol_sha256"],
                source_inventory_sha256=self.phase5d_protocol["source_inventory"]["sha256"],
                phase5d_variant=self.phase5d_variant,
                training_reward_weights=asdict(self.reward),
                common_evaluation_weights=asdict(self.config.weights),
                mask_overload=self.config.mask_overload,
                nonempty_partition_enforced=True,
                target_syncs=self.target_syncs,
                expected_learner_updates=self.phase5d_options["dqn"]["expected_learner_updates"],
                resume_policy="restart_from_original_seed",
                training_graph_pool_size=len(self.train_rows),
                training_graph_sampling=self.phase5d_protocol["training_graph_sampling"],
                validation_monitor_ids=[row["graph_id"] for row in self.val_rows],
                checkpoint_schedule=self.settings["checkpoint_steps"],
                initial_parameter_sha256=initial_parameter_sha256,
                graph_sampling_sequence_sha256=hashlib.sha256("\n".join(episode_graph_ids).encode("utf-8")).hexdigest(),
                unique_training_graphs_visited=len(set(episode_graph_ids)),
                sampled_episode_count=len(episode_graph_ids),
                incomplete_final_episode=bool(self.partial_episode_steps),
            )
        (self.path / "summary.json").write_bytes(json_bytes(summary))
        if failure is not None:
            raise failure
        return summary
