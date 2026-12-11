"""Phase 5D reporting, measured figures, and hash-verified review archives."""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from graph_partitioning.data.serialization import json_bytes


EXCLUDED_PARTS = {".git", ".venv", ".venv-cuda312", "__pycache__", "node_modules",
                  "checkpoints", "replay", "cache"}
EXCLUDED_SUFFIXES = {".pt", ".pth", ".whl", ".pyc", ".pyo", ".bin", ".pkl", ".pickle",
                     ".npy", ".npz", ".sqlite", ".db", ".pem", ".key", ".p12"}
SECRET_NAMES = {".env", ".env.local", "credentials.json", "secrets.json"}
REVIEW_MANIFEST = "PHASE5D_REVIEW_MANIFEST.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def eligible_review_path(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    parts = {part.lower() for part in rel.parts}
    name = path.name.lower()
    # The source package contains graph_partitioning/data; exclude the root
    # dataset store without accidentally omitting that required source module.
    root_dataset = bool(rel.parts and rel.parts[0].lower() == "data")
    return (not root_dataset and not parts.intersection(EXCLUDED_PARTS) and path.suffix.lower() not in EXCLUDED_SUFFIXES
            and name not in SECRET_NAMES
            and not any("secret" in part or "credential" in part for part in parts)
            and name != REVIEW_MANIFEST)


def collect_review_files(root: Path, *, include_experiments: bool = True) -> list[Path]:
    fixed = ["README.md", "PROGRESS.md", "DECISIONS.md", "EXPERIMENTS.md", "PROJECT_PLAN_V1.2.md",
             "PHASE5D_HANDOFF.md", "pyproject.toml",
             "PHASE5B_HANDOFF.md", "PHASE5C_HANDOFF.md", "requirements-lock.txt",
             "requirements-cuda-verification-lock.txt"]
    paths = {root / name for name in fixed if (root / name).is_file()}
    for directory in ("src", "configs", "scripts", "tests", "results/phase5d"):
        base = root / directory
        if base.exists():
            paths.update(path for path in base.rglob("*") if path.is_file())
    if include_experiments:
        base = root / "experiments/phase5d"
        if base.exists():
            paths.update(path for path in base.rglob("*") if path.is_file())
    # Include compact historical protocol and reference-result evidence needed to
    # verify the Phase 5D cohort and its classical comparisons. Never include the
    # historical run directories or checkpoint binaries.
    historical = {
        "results/phase5b": ("protocol.json", "checkpoint-registry.json", "validation-results.csv",
                            "classical-baselines.jsonl", "aggregate-results.csv"),
        "results/phase5c": ("protocol.json", "phase5c-summary.json", "checkpoint-registry.json",
                            "validation-results.csv", "evaluation-code-attestation.json"),
    }
    for directory, filenames in historical.items():
        for filename in filenames:
            path = root / directory / filename
            if path.is_file():
                paths.add(path)
    return sorted((path for path in paths if eligible_review_path(path, root)),
                  key=lambda path: path.relative_to(root).as_posix().lower())


def build_review_archive(root: Path, archive_path: Path, *, include_experiments: bool = True,
                         require_project_files: bool = True) -> dict[str, Any]:
    if archive_path.exists() or archive_path.with_suffix(archive_path.suffix + ".tmp").exists():
        raise FileExistsError(f"Refusing to overwrite Phase 5D review archive: {archive_path}")
    paths = collect_review_files(root, include_experiments=include_experiments)
    if require_project_files:
        required = {"src", "configs", "scripts", "tests", "results/phase5d", "experiments/phase5d"}
        present = set()
        for path in paths:
            rel = path.relative_to(root).as_posix()
            if rel.startswith("results/phase5d/"):
                present.add("results/phase5d")
            elif rel.startswith("experiments/phase5d/"):
                present.add("experiments/phase5d")
            else:
                present.add(path.relative_to(root).parts[0])
        missing = sorted(required - present)
        if missing:
            raise FileNotFoundError(f"Required review archive sections are missing: {missing}")
    if not paths:
        raise ValueError("No review files were selected")
    entries = [{"path": path.relative_to(root).as_posix(), "sha256": sha256_bytes(path.read_bytes()),
                "size_bytes": path.stat().st_size} for path in paths]
    manifest = {"schema_version": 1, "phase": "phase5d", "archive": archive_path.name,
                "file_count": len(entries), "files": entries, "relative_paths_preserved": True,
                "datasets_included": False, "checkpoints_included": False,
                "binary_training_states_included": False, "virtual_environments_included": False,
                "git_directory_included": False}
    temp = archive_path.with_suffix(archive_path.suffix + ".tmp")
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=6, allowZip64=True) as archive:
            for path in paths:
                archive.write(path, path.relative_to(root).as_posix())
            archive.writestr(REVIEW_MANIFEST, manifest_bytes)
        os.replace(temp, archive_path)
    finally:
        temp.unlink(missing_ok=True)
    verification = verify_review_archive(archive_path)
    if verification["manifest_file_count"] != len(entries):
        raise RuntimeError("Review archive verification returned an unexpected file count")
    return {"archive": str(archive_path.resolve()), "sha256": sha256_bytes(archive_path.read_bytes()),
            "size_bytes": archive_path.stat().st_size, **verification}


def verify_review_archive(archive_path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(archive_path, "r") as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Review archive CRC failure: {bad}")
        names = set(archive.namelist())
        if REVIEW_MANIFEST not in names:
            raise RuntimeError("Review archive is missing its SHA-256 manifest")
        manifest = json.loads(archive.read(REVIEW_MANIFEST))
        entries = manifest.get("files", [])
        expected_names = {row["path"] for row in entries} | {REVIEW_MANIFEST}
        if names != expected_names or manifest.get("file_count") != len(entries):
            raise RuntimeError("Review archive entries differ from the internal manifest")
        for row in entries:
            content = archive.read(row["path"])
            if len(content) != row["size_bytes"] or sha256_bytes(content) != row["sha256"]:
                raise RuntimeError(f"Review archive file verification failed: {row['path']}")
        prohibited = [name for name in names if name != REVIEW_MANIFEST and
                      (Path(name).suffix.lower() in EXCLUDED_SUFFIXES
                       or {part.lower() for part in Path(name).parts}.intersection(EXCLUDED_PARTS)
                       or Path(name).name.lower() in SECRET_NAMES)]
        if prohibited:
            raise RuntimeError(f"Prohibited review files were archived: {prohibited[:10]}")
        return {"manifest_file_count": len(entries), "zip_entry_count": len(names),
                "crc_verified": True, "sha256_manifest_verified": True,
                "total_uncompressed_bytes": sum(row["size_bytes"] for row in entries)}


def write_phase5d_figures(output: Path, rows: list[dict[str, Any]], *, baseline_rows: list[dict] | None = None,
                          synthetic: bool = False) -> list[dict[str, Any]]:
    """Create explicit measured or test-only plots; CSV data are saved beside each figure."""
    output.mkdir(parents=True, exist_ok=True)
    label = "SYNTHETIC PIPELINE TEST" if synthetic else "Phase 5D measured validation"
    artifacts = []
    completed = [row for row in rows if row.get("status") in {
        "completed_feasible", "completed_infeasible"}]
    variants = sorted({row["variant"] for row in completed})

    def numeric(row: dict, key: str) -> float:
        value = row.get(key)
        if value in (None, ""):
            raise ValueError(f"Completed evaluation row lacks numeric {key}")
        return float(value)

    def save(name: str, data: list[dict], draw) -> None:
        fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
        draw(fig, ax)
        ax.text(0.5, 0.02, label, transform=fig.transFigure, ha="center", va="bottom",
                fontsize=9, color="#7f1d1d" if synthetic else "#374151")
        fig.savefig(output / f"{name}.png", dpi=180)
        plt.close(fig)
        import csv
        fields = sorted(set().union(*(item.keys() for item in data))) if data else ["empty"]
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)
        artifacts.append({"figure": f"{name}.png", "data": f"{name}.csv", "rows": len(data),
                          "synthetic": synthetic})

    checkpoint_groups: dict[tuple[str, int, int], list[dict]] = {}
    for row in rows:
        checkpoint_groups.setdefault((row["variant"], int(row["seed"]), int(row["point"])), []).append(row)
    trajectory = []
    for (variant, seed, point), group in sorted(checkpoint_groups.items()):
        complete = [r for r in group if r.get("status") in {"completed_feasible", "completed_infeasible"}]
        if not complete:
            continue
        trajectory.append({"variant": variant, "seed": seed, "point": point,
                           "expected_graphs": len(group),
                           "feasibility_rate_over_expected": sum(r["status"] == "completed_feasible"
                                                                  for r in complete) / len(group),
                           "mean_common_objective": mean(numeric(r, "common_objective") for r in complete),
                           "mean_normalized_violation": mean(numeric(r, "normalized_violation") for r in complete),
                           "mean_overload": mean(numeric(r, "total_overload") for r in complete),
                           "maximum_overload": max(numeric(r, "total_overload") for r in complete),
                           "mean_cut_ratio": mean(numeric(r, "raw_cut_ratio") for r in complete),
                           "mean_imbalance": mean(numeric(r, "raw_imbalance") for r in complete),
                           "genuine_decisions": sum(int(r.get("genuine_two_action_decisions") or 0)
                                                     for r in complete),
                           "forced_decisions": sum(int(r.get("forced_nonempty_preserving_decisions") or 0)
                                                    for r in complete)})
    for metric, title, ylabel in (("mean_common_objective", "Checkpoint common objective", "Mean J"),
                                  ("feasibility_rate_over_expected", "Checkpoint feasibility", "Feasibility / expected graphs"),
                                  ("mean_overload", "Checkpoint mean overload", "Mean total overload")):
        def draw(_fig, ax, metric=metric, title=title, ylabel=ylabel):
            for variant in variants:
                subset = [r for r in trajectory if r["variant"] == variant]
                points = sorted({r["point"] for r in subset})
                values = [mean(r[metric] for r in subset if r["point"] == point) for point in points]
                errors = [stdev(r[metric] for r in subset if r["point"] == point)
                          if len([r for r in subset if r["point"] == point]) > 1 else 0 for point in points]
                ax.errorbar(points, values, yerr=errors, marker="o", capsize=3, label=variant)
            ax.set_xlabel("Environment steps")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title}; error bars are sample SD across training seeds; n=5")
            ax.legend(fontsize=8)
        save(metric, trajectory, draw)

    selected_data = []
    by_seed = {}
    for row in completed:
        key = (row["variant"], int(row["seed"]), int(row["point"]))
        by_seed.setdefault(key, []).append(row)
    for (variant, seed, point), group in sorted(by_seed.items()):
        if len(group) < 1:
            continue
        selected_data.append({"variant": variant, "seed": seed, "point": point,
                              "common_objective": mean(numeric(r, "common_objective") for r in group),
                              "training_objective": mean(numeric(r, "training_objective") for r in group),
                              "cut_ratio": mean(numeric(r, "raw_cut_ratio") for r in group),
                              "imbalance": mean(numeric(r, "raw_imbalance") for r in group),
                              "feasibility_rate": sum(r["status"] == "completed_feasible" for r in group) / len(group)})
    def draw_selected(_fig, ax):
        for variant in variants:
            group = [r for r in selected_data if r["variant"] == variant]
            ax.scatter([r["cut_ratio"] for r in group], [r["imbalance"] for r in group], label=variant)
        ax.set_xlabel("Mean raw cut ratio")
        ax.set_ylabel("Mean raw imbalance")
        ax.set_title("Observed validation trade-offs; each point is a checkpoint/seed cohort mean")
        ax.legend(fontsize=8)
    save("cut_imbalance_tradeoff", selected_data, draw_selected)
    if baseline_rows:
        data = list(baseline_rows)
        def draw_baseline(_fig, ax):
            methods = sorted({r.get("method", r.get("variant")) for r in data})
            values, errors = [], []
            for method in methods:
                group = [r for r in data if r.get("method", r.get("variant")) == method
                         and r.get("mean_common_objective") is not None]
                values.append(mean(float(r["mean_common_objective"]) for r in group) if group else float("nan"))
                # Only training-seed variation gets error bars; classical graph-cohort
                # results are single cohorts, not independent training runs.
                errors.append(stdev(float(r["mean_common_objective"]) for r in group)
                              if len(group) > 1 and all(r.get("seed") is not None for r in group) else 0)
            ax.bar(methods, values, yerr=errors, capsize=3)
            ax.set_ylabel("Common validation objective J")
            ax.set_title("Same-cohort validation comparison; learned error bars are sample SD across seeds")
            ax.tick_params(axis="x", rotation=24)
        save("baseline_comparison", data, draw_baseline)
    return artifacts
