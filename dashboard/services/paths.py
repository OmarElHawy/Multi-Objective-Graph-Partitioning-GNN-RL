"""Portable project path resolution for the dashboard."""

from pathlib import Path, PureWindowsPath


def project_root(start: str | Path) -> Path:
    """Find a project checkout from a dashboard file or directory."""
    path = Path(start).resolve()
    if path.is_file():
        path = path.parent
    for candidate in (path, *path.parents):
        if (candidate / "PROJECT_PLAN_V1.2.md").is_file() or (
            candidate / "results" / "phase5e" / "phase5e-summary.json"
        ).is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate the project root from {start!s}")


def resolve_relative(root: Path, value: str | Path) -> Path:
    """Resolve an artifact path without depending on a historical drive letter."""
    raw = str(value)
    candidate = Path(raw)
    if candidate.is_absolute() and candidate.exists():
        return candidate.resolve()
    normalized = raw.replace("\\", "/")
    marker = "/experiments/"
    if marker in normalized:
        relative = normalized.split(marker, 1)[1]
        local = root / "experiments" / Path(relative)
        if local.exists():
            return local.resolve()
    windows = PureWindowsPath(raw)
    parts = list(windows.parts)
    if "experiments" in parts:
        index = parts.index("experiments")
        local = root.joinpath("experiments", *parts[index + 1 :])
        if local.exists():
            return local.resolve()
    return (root / candidate).resolve()
