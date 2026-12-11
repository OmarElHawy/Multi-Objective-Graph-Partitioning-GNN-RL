"""Check the installed stack, configuration, and preserved raw archive."""

import gzip
import hashlib
from pathlib import Path

import gymnasium as gym
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import pytest
import streamlit as st
import torch
import yaml
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch_geometric.data import Batch, Data
from torch_geometric.nn import SAGEConv

import graph_partitioning

ROOT = Path(__file__).resolve().parents[1]


def test_installed_stack() -> None:
    """Exercise small operations from the libraries used by the project."""
    assert graph_partitioning.__file__ is not None
    graph = nx.path_graph(4)
    degrees = np.array([degree for _, degree in graph.degree()])
    np.testing.assert_array_equal(degrees, [1, 2, 2, 1])
    assert pd.Series(degrees).sum() == 6

    actions = gym.spaces.Discrete(2, seed=11)
    assert actions.sample(mask=np.array([0, 1], dtype=np.int8)) == 1

    with matplotlib.rc_context({"figure.dpi": 50}):
        figure = Figure(figsize=(2, 2))
        canvas = FigureCanvasAgg(figure)
        figure.subplots().plot(degrees)
        canvas.draw()
        assert canvas.get_width_height() == (100, 100)
    assert callable(st.write)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(
                    not torch.cuda.is_available(), reason="CUDA unavailable"
                ),
            ],
        ),
    ],
)
def test_pyg_batches_variable_size_graphs(device: str) -> None:
    """Run the library's GraphSAGE operator on two small in-memory graphs."""
    pair = Data(
        x=torch.tensor([[2.0], [4.0]]), edge_index=torch.tensor([[0, 1], [1, 0]])
    )
    singleton = Data(
        x=torch.tensor([[8.0]]), edge_index=torch.empty((2, 0), dtype=torch.long)
    )
    batch = Batch.from_data_list([pair, singleton]).to(device)
    conv = SAGEConv(1, 1, aggr="mean", bias=False).to(device)
    with torch.no_grad():
        conv.lin_l.weight.fill_(1.0)
        conv.lin_r.weight.fill_(1.0)

    output = conv(batch.x, batch.edge_index)
    assert output.device.type == device
    torch.testing.assert_close(output.cpu(), torch.tensor([[6.0], [6.0], [8.0]]))

    output.sum().backward()
    assert conv.lin_l.weight.grad is not None
    assert conv.lin_r.weight.grad is not None
    torch.testing.assert_close(conv.lin_l.weight.grad.cpu(), torch.tensor([[6.0]]))
    torch.testing.assert_close(conv.lin_r.weight.grad.cpu(), torch.tensor([[14.0]]))


def test_configuration() -> None:
    """Confirm core defaults and disjoint reserved seed blocks."""
    config_dir = ROOT / "configs"
    experiments = yaml.safe_load((config_dir / "experiments.yaml").read_bytes())
    defaults = yaml.safe_load((config_dir / experiments["defaults"]).read_bytes())
    training_config = config_dir / experiments["training_config"]
    training = yaml.safe_load(training_config.read_bytes())

    assert defaults["problem"] == {
        "partitions": 2,
        "directed": False,
        "unit_node_load": 1,
        "unit_edge_weight": 1,
        "capacity_tolerance": 0.05,
    }
    assert defaults["objective"] == {
        "lambda_cut": 0.5,
        "lambda_balance": 0.5,
        "lambda_violation": 10.0,
    }
    assert training["dqn"]["discount"] == 1.0
    training_seeds = experiments["seeds"]["training"]
    assert defaults["runtime"]["setup_seed"] == training_seeds[0]
    assert training_seeds == [11, 22, 33, 44, 55]
    assert experiments["snap"]["usage"] == "external_evaluation_only"
    assert experiments["checkpoint_selection"]["split"] == "validation"
    assert experiments["evaluation"]["common_objective_config"] == "default.yaml"

    synthetic = experiments["synthetic"]
    exact = experiments["exact_benchmark"]
    generalization = experiments["size_generalization"]
    blocks = [
        *[(split, synthetic["node_sizes"]) for split in synthetic["splits"].values()],
        (exact, exact["node_sizes"]),
        (generalization, generalization["node_sizes"]),
    ]
    seen_seeds: set[int] = set()
    for block, sizes in blocks:
        start = block["first_graph_seed"]
        family_size_count = len(synthetic["family_order"]) * len(sizes)
        count = family_size_count * block["graphs_per_family_size"]
        seeds = set(range(start, start + count))
        assert seen_seeds.isdisjoint(seeds)
        seen_seeds.update(seeds)


def test_snap_archive() -> None:
    """Confirm the gzip bytes and the format of the original directed edge rows."""
    manifest_path = ROOT / "data" / "manifests" / "email-Eu-core.raw.yaml"
    manifest = yaml.safe_load(manifest_path.read_bytes())
    archive = ROOT / manifest["raw_path"]
    compressed = archive.read_bytes()
    assert len(compressed) == manifest["compressed_bytes"]
    assert hashlib.sha256(compressed).hexdigest() == manifest["compressed_sha256"]

    edge_list = gzip.decompress(compressed)
    assert len(edge_list) == manifest["observed_uncompressed_bytes"]
    lines = edge_list.splitlines()
    assert len(lines) == manifest["observed_edge_rows"]
    for line in lines:
        endpoints = line.split()
        assert len(endpoints) == 2
        assert all(endpoint.isdigit() for endpoint in endpoints)
