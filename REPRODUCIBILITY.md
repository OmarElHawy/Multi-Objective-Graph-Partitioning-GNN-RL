# Reproducibility

The saved tables and the dashboard can be inspected independently of the training environment. The commands below run from the repository root in Windows PowerShell. On POSIX, use the virtual environment's `bin/python` and replace the Windows path separator in `PYTHONPATH` with a colon.

## Dashboard only

```powershell
py -3.12 -m venv .venv-dashboard
& ./.venv-dashboard/Scripts/python.exe -m pip install -r dashboard/requirements-lock.txt
& ./.venv-dashboard/Scripts/python.exe -m pip check
& ./.venv-dashboard/Scripts/python.exe -m streamlit run dashboard/app.py
```

The dashboard reads the frozen tables, figures and included synthetic graph instances. Live inference is disabled. The SNAP page displays saved metrics.

## Machine learning and tests

The frozen runs used Python 3.12.2, PyTorch 2.5.1+cu121 and PyTorch Geometric 2.7.0 in CPU mode with two PyTorch threads. The original `pyproject.toml` and `requirements-lock.txt` describe the earlier Python 3.11 development stack. Use the Phase 5E lock for reproducing its software versions.

The experimental laptop used an AMD Ryzen 7 5800H, 16 GB RAM and an NVIDIA RTX 3060 Laptop GPU with 6 GiB VRAM. CUDA verification used the same 12.1-enabled build. For optional GPU development, use a compatible NVIDIA driver, confirm `torch.cuda.is_available()`, and choose `--device cuda` in a separate development run. The frozen experiments selected CPU.

Dependency locks refer to upstream distributions installed separately, each under its own license. No dependency wheels are bundled. The SNAP topology is acquired from its publisher because redistribution permission was not established. The repository has no project-wide open-source license.

```powershell
py -3.12 -m venv .venv-ml
$python = './.venv-ml/Scripts/python.exe'
& $python -m pip install -r requirements-cuda-verification-lock.txt --extra-index-url https://download.pytorch.org/whl/cu121
& $python -m pip check
$env:PYTHONPATH = 'src;.'
& $python scripts/download_data.py --config configs/experiments.yaml
& $python -m pytest -q --deselect tests/test_phase5c_algorithms.py::test_frozen_phase5c_protocol_round_trip_and_source_identity --deselect tests/test_phase5d_variants.py::test_protocol_body_freezes_full_cohort_variants_and_exact_runtime
```

These two historical verification tests are retained. The first verifies Phase 5C's exact source identity using the review archive, `results/phase5d/pre-phase5d-source-inventory.json`, and `results/phase5c/evaluation-code-attestation.json`. The second verifies the SHA-256 hashes of the original Phase 5B and 5C archives during a Phase 5D protocol preflight. To run these tests, use the original private workspace or provision these exact artifacts in a private working copy and run `python -m pytest -q`. METIS tests require a compatible PyMETIS backend.

## Verify the saved results

```powershell
py -3.12 scripts/verify_release.py
```

This reads saved outputs, verifies the frozen protocol, registry and checkpoints, and recalculates the main held-out means and feasibility from recorded graph-level results. It does not start training, inference or evaluation. [Frozen protocol](results/phase5e/protocol.json), [scientific summary](results/phase5e/phase5e-summary.json), [portable metadata lineage](docs/portable-provenance.json).

The original Phase 5E execution guard checks exact source identity, Git state, prerequisite archives and dataset bytes. This portfolio repository has its own Git history and excludes private archives and external topology. For a strict historical rerun, use the original private workspace, its attestations, the recorded software lock and the exact frozen input files. [Experiment notes](EXPERIMENTS.md), [historical reporting notes](docs/phase5e-historical-notes.md).

## Rebuild the dataset

The published synthetic instances cover all 1,545 train, validation, test, exact and size-generalization graphs. They were generated deterministically from the ER, BA and SBM settings in the configuration. The manifest carries realized graph seeds, generation parameters and labeled topology hashes. It also records the external case study. [Experiment configuration](configs/experiments.yaml), [graph manifest](data/processed/phase1/graphs.jsonl).

The SNAP Email-Eu-core archive is sourced directly from Stanford. Its expected size is 79,754 bytes and its SHA-256 is `4b47acdb80197b085fe63c819c357ae488131ee904ed93d1b219a68b0f9e245f`. The download command verifies the acquisition. The generator preprocesses the graph and writes it under the requested output directory. [Official SNAP dataset](https://snap.stanford.edu/data/email-Eu-core.html).

```powershell
& $python scripts/download_data.py --config configs/experiments.yaml
& $python scripts/generate_dataset.py --config configs/experiments.yaml --output .reproduction/phase1
& $python scripts/validate_dataset.py --config configs/experiments.yaml --dataset .reproduction/phase1
Get-FileHash data/processed/phase1/graphs.jsonl,.reproduction/phase1/graphs.jsonl -Algorithm SHA256
```

## Start a separate development run

Use an isolated output directory. The training command below uses training instances. The evaluation command uses the validation split and expects the completed run directory printed by the trainer. These commands produce new development artifacts.

```powershell
& $python scripts/train.py --method graphsage_dqn --preset smoke --seed 11 --device cpu --dataset .reproduction/phase1 --output .reproduction/smoke-runs
$run = Read-Host 'Completed run directory'
& $python scripts/evaluate.py --run $run --which best --split validation --device cpu --dataset .reproduction/phase1 --output .reproduction/smoke-validation
```
