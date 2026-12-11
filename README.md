# Multi-Objective Graph Partitioning with Graph Neural Networks and Reinforcement Learning

This experimental AI engineering project studies how to divide an undirected graph into two capacity-constrained partitions while keeping interacting nodes together. Edge cuts model cross-partition communication and load imbalance measures how unevenly work is distributed. The main method uses GraphSAGE with a masked DQN to assign one node at a time. An exact solver on small graphs and classical heuristics provide reference points for the learned policies.

On 225 held-out synthetic graphs, GraphSAGE-DQN achieved mean objective **0.210181** and **1,125 feasible assignments out of 1,125 attempts** across five seeds. Its official matched improvement over Random Feasible was **20.93%**. Kernighan–Lin, Greedy and MLP-DQN achieved lower mean objectives.

![Streamlit comparing two saved partitions of the same 100-node graph](assets/dashboard/side-by-side.jpg)

## Frozen held-out comparison

Lower common objective $J$ is better. Sample SD for learned methods is calculated across five training-seed means. Classical sample SD is calculated across 225 graph-level averages, with repetitions within each graph combined first. Feasibility uses the 225-graph held-out test cohort. The exact optimal solution rate uses the separate 90-graph exact cohort and includes only certified feasible matches in the numerator.

| Method | Mean $J$ ↓ | SD across seed means | SD across graph means | Feasibility | Exact optimal solution rate |
|---|---:|---:|---:|---:|---:|
| Kernighan–Lin | 0.110433 | — | 0.037136 | 100% | 98.52% |
| GraphSAGE imitation | 0.163655 | 0.002248 | — | 100% | 29.33% |
| Greedy | 0.165057 | — | 0.049161 | 100% | 24.44% |
| MLP-DQN | 0.204119 | 0.034928 | — | 100% | 23.11% |
| GraphSAGE-DQN | 0.210181 | 0.034385 | — | 100% | 15.56% |
| Random Feasible | 0.266135 | — | 0.012214 | 100% | 3.70% |

GraphSAGE imitation performed close to Greedy. The 20.93% matched improvement uses per-graph Random Feasible comparisons aggregated by training seed. It differs from dividing the two reported aggregate means. Removing overload masking reduced feasibility to **64%**. Exploratory Double DQN and label-swap augmentation achieved mean $J$ of **0.233588** and **0.223742**, respectively, both higher than the primary model. METIS was unavailable in the locked environment. These results are descriptive.

Feasibility measures constraint satisfaction. Exact optimal solution rate measures matches to a certified feasible optimum over expected evaluations. Teacher-forced imitation accuracy measures agreement with a Greedy teacher on validation decisions. Sources are the [main comparison](results/phase5e/aggregate-results.csv), [matched metrics](results/phase5e/performance-metrics-summary.csv), [exact optimality](results/phase5e/optimality-summary.csv), and [teacher agreement](results/phase5e/phase5b-imitation-accuracy.csv).

<img src="results/phase5e/figures/main-objective.png" alt="Measured held-out common objective J comparison" width="820">

### More results

- [Feasibility](results/phase5e/figures/feasibility.png), [ablation comparison](results/phase5e/figures/ablation-comparison.png), [reward sensitivity](results/phase5e/figures/reward-sensitivity-tradeoff.png)
- [Validation learning curves](results/phase5b/figures/validation_learning_curves.png), [exact optimality](results/phase5e/figures/exact-optimal-solution-rate.png), [larger-size generalization](results/phase5e/figures/size-generalization.png)
- [Representative measured partition](results/phase5e/figures/representative-partition.png), [node-order robustness](results/phase5e/figures/node-order-robustness.png), [runtime comparison](results/phase5e/figures/runtime-comparison.png)
- [Experiment index, diagnostics and graph-level tables](EXPERIMENTS.md)

## Formulation

Let $W=\sum_i w_i$ be total node load, $L_k$ the load assigned to partition $k$, and $B=W/K$ the target load. Core experiments use $K=2$ and unit node loads and edge weights. The integer capacity is $U=\max(\lceil B\rceil,\lfloor 1.05 B\rfloor)$.

| Quantity | Implemented definition |
|---|---|
| Cut ratio | Weight of edges whose endpoints are assigned to different partitions divided by total edge weight. It is zero for an edgeless graph. |
| Imbalance | $\max_k(L_k)/B-1$. |
| Normalized violation | $(\sum_k\max(0,L_k-U)+E)/W$, where $E$ is the number of empty partitions. |
| Feasibility | Every node is assigned, every partition is nonempty, and each partition load is at most $U$. |

$$J = 0.5\,\mathrm{cut\ ratio} + 0.5\,\mathrm{imbalance} + 10\,\mathrm{normalized\ violation}.$$

The [environment](src/graph_partitioning/env/partition_env.py) chooses nodes by descending degree with node ID as the tie-breaker. The agent proposes a partition under capacity and nonempty constraints. Each transition adds normalized cut cost for edges whose second endpoint was just assigned. The final transition adds balance and violation penalties. With the corresponding weights, the undiscounted return equals the negative training objective.

## Architecture

```mermaid
flowchart LR
    A["Deterministic ER, BA and SBM instances"] --> B["Training graphs"]
    B --> C["Train five seeds per learned method"]
    C --> D["Rank checkpoints on validation"]
    D --> E["Freeze checkpoints and protocol"]
    E --> F["Evaluate held-out cohorts with baselines"]
    F --> G["Graph outcomes, figures and dashboard"]
```

```mermaid
flowchart LR
    A["Graph and six node features"] --> B["Two mean GraphSAGE layers, width 64"]
    B --> C["Current-node embedding, 64 values"]
    D["Eight shared decision features"] --> E["Concatenate 72 values"]
    C --> E
    E --> F["Linear 72 → 64 → 2 with ReLU"]
    F --> G["Two partition Q-values"]
    H["Capacity and nonempty mask"] --> I["Choose a valid action"]
    G --> I
```

Node input contains normalized load, degree, weighted degree, and three assignment indicators. The decision features contain the current node's three structural inputs, two normalized partition loads, the fraction of nodes left, and two assigned-neighbor counts normalized by degree. MLP-DQN uses the shared features without graph message passing. Imitation uses GraphSAGE with masked cross-entropy on Greedy decisions.

```mermaid
flowchart LR
    A["Partial assignment and valid actions"] --> B["Masked epsilon-greedy online policy"]
    B --> C["Environment transition with incremental reward"]
    C --> D["Experience replay"]
    D --> E["Sample minibatch"]
    E --> F["Masked next-state maximum from target network"]
    E --> G["Current-action values from online network"]
    F --> H["Huber loss and Adam update"]
    G --> H
    H --> I["Sync target every 500 learner updates"]
    I --> F
```

The repository also implements Random Feasible, Greedy, Kernighan–Lin, optional METIS, an exact solver, ablations and reward sensitivity. [Training configuration](configs/train_dqn.yaml) · [Environment metrics](src/graph_partitioning/evaluation/metrics.py) · [DQN agent](src/graph_partitioning/agents/dqn.py)

## Dataset and methodology

| Split | Graphs | Nodes |
|---|---:|---|
| Training | 900 | 20, 50, 100 |
| Validation | 180 | 20, 50, 100 |
| Held-out test | 225 | 20, 50, 100 |
| Exact benchmark | 90 | 8, 12, 16 |
| Larger-size generalization | 150 | 150, 200 |
| SNAP Email-Eu-core | 1 | 1,005 |

Synthetic graphs use Erdős–Rényi independent edges, Barabási–Albert preferential attachment, and stochastic block models. Seeds and split memberships are in the [configuration](configs/experiments.yaml) and [dataset manifest](data/processed/phase1/graphs.jsonl). The repository bundles synthetic graph files. The external topology is acquired separately from [Stanford SNAP](https://snap.stanford.edu/data/email-Eu-core.html).

Final training seeds were 11, 22, 33, 44 and 55. Each DQN run used 30,000 environment steps and 7,250 learner updates. Imitation used 3,200 updates per seed. Checkpoints were ranked by validation feasibility, then mean objective, then earliest checkpoint for ties. Held-out evaluation used the frozen registry, common weights and phase-specific baselines. The recorded evaluation environment was Windows with Python 3.12.2, PyTorch 2.5.1+cu121 and PyG 2.7.0 on two CPU threads. See [reproduction notes](REPRODUCIBILITY.md) and the [frozen protocol](results/phase5e/protocol.json).

## Run the dashboard

The Streamlit app displays saved results. Navigation covers Overview, Interactive Graph Explorer, Method Comparison, Training Analysis, Exact Optimality, Generalization and Robustness, Ablations and Sensitivity, Reproducibility and Provenance, and Methodology. Live inference is disabled.

[Overview screenshot](assets/dashboard/overview.jpg) · [Graph Explorer screenshot](assets/dashboard/graph-explorer.jpg) · [Method Comparison screenshot](assets/dashboard/method-comparison.jpg)

<details>
<summary>Dashboard screenshots</summary>

![Overview](assets/dashboard/overview.jpg)
![Measured representative graph](assets/dashboard/graph-explorer.jpg)
![Method Comparison](assets/dashboard/method-comparison.jpg)

</details>

### Dashboard-only setup

PowerShell with Python 3.12:

```powershell
git clone https://github.com/OmarElHawy/Multi-Objective-Graph-Partitioning-GNN-RL.git
Set-Location Multi-Objective-Graph-Partitioning-GNN-RL
py -3.12 -m venv .venv-dashboard
& ./.venv-dashboard/Scripts/python.exe -m pip install -r dashboard/requirements-lock.txt
& ./.venv-dashboard/Scripts/python.exe -m streamlit run dashboard/app.py
```

For a POSIX shell use `python3.12 -m venv .venv-dashboard`, then run the same pip and Streamlit commands with `.venv-dashboard/bin/python`. The locked release checks used Windows.

### Full development and experiment entry points

[REPRODUCIBILITY.md](REPRODUCIBILITY.md) provides the ML dependency commands, test command, dataset generation, training and validation entry points, and the read-only frozen evaluation verification procedure. The dashboard environment requires no PyTorch.

## Repository map

```text
src/graph_partitioning/  Graph models, agents, environment, data and baselines
configs/                Graph splits, run settings and evaluation configuration
scripts/                Data, training, analysis and verification entry points
tests/                  Core implementation and artifact regression tests
dashboard/              Streamlit application and lightweight dependency lock
data/                   Synthetic instances, dataset manifest and SNAP provenance
experiments/            Selected checkpoints and retained training summaries
results/                Frozen outcomes, diagnostics, metrics and measured figures
assets/dashboard/       Four captures of the actual dashboard
docs/                   References and portable artifact provenance
```

## Limitations and provenance

Conclusions apply to the tested two-way, unit-load graph setting. Size generalization is tested on synthetic graphs of up to 200 nodes. SNAP is a single external case study. Exact enumeration is bounded to 16 nodes. The sequential policy cannot revise earlier assignments, so ordering can change the outcome. Aggregate uncertainty is descriptive, and the locked environment lacked PyMETIS.

AI tools assisted with coding, documentation, and preparation of project materials. Reported results are drawn from the frozen evaluation artifacts.

## Repository maintainer

[Omar Nasser Mahmoud](https://github.com/OmarElHawy)

## References

- Hamilton, Ying and Leskovec. *Inductive Representation Learning on Large Graphs*. NeurIPS, 2017. [Paper](https://arxiv.org/abs/1706.02216)
- Mnih et al. *Human-level control through deep reinforcement learning*. Nature, 2015. [DOI](https://doi.org/10.1038/nature14236)
- Van Hasselt, Guez and Silver. *Deep Reinforcement Learning with Double Q-learning*. AAAI, 2016. [DOI](https://doi.org/10.1609/aaai.v30i1.10295)
- Kernighan and Lin. *An Efficient Heuristic Procedure for Partitioning Graphs*. Bell System Technical Journal, 1970. [DOI](https://doi.org/10.1002/j.1538-7305.1970.tb01770.x)
- [Complete verified bibliography](docs/references.json)
