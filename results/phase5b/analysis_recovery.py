from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import phase5b_analyze as analyzer

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results' / 'phase5b'


def paired_seed_differences(per_seed_rows: list[dict]) -> list[dict]:
    selected = [row for row in per_seed_rows if row['checkpoint_role'] == 'selected']
    with (RESULTS / 'validation-results.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    registry = json.loads((RESULTS / 'checkpoint-registry.json').read_text(encoding='utf-8'))
    points = {(row['method'], int(row['seed'])): int(row.get('point', row['selected_point']))
              for row in registry['selected']}
    chosen = {}
    for row in rows:
        key = row['method'], int(row['train_seed'])
        if key in points and int(row['point']) == points[key] and row['status'] == 'ok':
            chosen[key[0], key[1], row['graph_id']] = float(row['objective'])
    output, seed_means = [], []
    seeds = sorted({int(row['seed']) for row in selected if row['method'] == 'graphsage_dqn'})
    for seed in seeds:
        ids = sorted(graph_id for method, row_seed, graph_id in chosen
                     if method == 'graphsage_dqn' and row_seed == seed
                     and ('mlp_dqn', seed, graph_id) in chosen)
        differences = [chosen['graphsage_dqn', seed, graph_id] - chosen['mlp_dqn', seed, graph_id]
                       for graph_id in ids]
        if len(differences) != 180:
            raise RuntimeError(f'Incomplete paired validation cohort for seed {seed}: {len(differences)}')
        seed_mean, graph_sd = mean(differences), stdev(differences)
        seed_means.append(seed_mean)
        output.append({'comparison':'GraphSAGE-DQN minus MLP-DQN','seed':seed,'paired_graphs':len(ids),
                       'mean_objective_difference':seed_mean,
                       'sample_sd_across_graph_differences':graph_sd,
                       'standardized_paired_effect_dz':seed_mean/graph_sd if graph_sd else None,
                       'variation_unit':'graph_instances_within_training_seed'})
    avg, seed_sd = mean(seed_means), stdev(seed_means)
    half = 2.7764451051977987 * seed_sd / math.sqrt(5)
    output.append({'comparison':'GraphSAGE-DQN minus MLP-DQN','seed':'five-seed summary',
                   'paired_graphs':180,'mean_objective_difference':avg,
                   'sample_sd_across_training_seed_differences':seed_sd,
                   'descriptive_95pct_t_interval_low':avg-half,
                   'descriptive_95pct_t_interval_high':avg+half,
                   'standardized_paired_effect_dz':avg/seed_sd if seed_sd else None,
                   'variation_unit':'training_seed',
                   'qualification':'Descriptive interval with five seeds; not a claim of significance.'})
    return output


analyzer.paired_seed_differences = paired_seed_differences
_original_read_csv = analyzer.read_csv

def read_csv_with_checkpoint_sensitivity(path):
    rows = _original_read_csv(path)
    if Path(path).name == 'representation_health.csv':
        # The frozen plotting routine asks for a training-gradient field that is
        # absent at checkpoint granularity; use the measured fixed-state dQ-gap/dEmbedding sensitivity.
        for row in rows:
            row['encoder_gradient_norm_mean'] = row['q_gap_embedding_gradient_norm']
    return rows

analyzer.read_csv = read_csv_with_checkpoint_sensitivity

import matplotlib.axes
_original_set_ylabel = matplotlib.axes.Axes.set_ylabel
_original_set_title = matplotlib.axes.Axes.set_title

def set_ylabel_accurate(self, label, *args, **kwargs):
    if label == 'Mean encoder gradient norm':
        label = 'Fixed-state Q-gap sensitivity to embedding'
    return _original_set_ylabel(self, label, *args, **kwargs)

def set_title_accurate(self, label, *args, **kwargs):
    if label == 'Encoder gradient diagnostic':
        label = 'Fixed-state Q-gap sensitivity'
    return _original_set_title(self, label, *args, **kwargs)

matplotlib.axes.Axes.set_ylabel = set_ylabel_accurate
matplotlib.axes.Axes.set_title = set_title_accurate
analyzer.main()

# Keep the saved plot data's field name faithful to its measured quantity.
figure_data = RESULTS / 'figures' / 'representation_and_gradients.csv'
if figure_data.exists():
    text = figure_data.read_text(encoding='utf-8')
    figure_data.write_text(text.replace('encoder_gradient_norm_mean', 'q_gap_embedding_gradient_norm'), encoding='utf-8', newline='\n')
