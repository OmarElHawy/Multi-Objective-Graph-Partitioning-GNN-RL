"""Shared path and configuration handling for Phase 1 entry points."""

from argparse import ArgumentParser
from pathlib import Path

from graph_partitioning.data.preprocess import load_config

ROOT = Path(__file__).resolve().parents[1]


def dataset_parser(description: str) -> ArgumentParser:
    parser = ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"),
                        help="Experiment YAML, relative to the project root")
    return parser


def settings(path: Path) -> dict:
    return load_config(ROOT / path)
