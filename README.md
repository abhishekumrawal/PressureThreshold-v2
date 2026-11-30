# PressureThreshold-v2

A collection of Python scripts for running and analyzing pressure-threshold (PT) information diffusion experiments on cascade graphs. This repository includes utilities for building cascade-centric subgraphs, running PT/LT experiments, generating alpha optimization heatmaps, and visualizing results.

## Overview

This project is organized around the following capabilities:

- Extract retweet cascades and build subgraphs from the Higgs dataset with `Generate_Higgs_Cascade_Dictionaries.py`
- Run PT cascade experiments and save per-cascade logs with `Run_Full_Experiment_v2.py`
- Analyze alpha values and network metrics with `Optimizing_Alpha_Experiment.py`
- Generate and inspect monotonicity/submodularity example graphs with `Submodular-Example.py`
- Run sandwich approximation experiments for Higgs and random graph with
  `Sandwich_Approximation_Simulation_Higgs.py` and `Sandwich_Approximation_Simulation_Random.py`
- Visualize cascade subgraphs and spread histories with `Visualize_Graphs.py`

## Repository Structure

- `src/`
  - `Create_NonCumulative_Graph.py`
  - `Create_Subgraphs.py`
  - `Generate_Digg_Cascade_Dictionaries.py`
  - `Generate_Higgs_Cascade_Dictionaries.py`
  - `Load_Full_Graph.py`
  - `Optimizing_Alpha_Experiment.py`
  - `Run_Full_Experiment_v2.py`
  - `Run_Models.py`
  - `Run_Single_Cascade.py`
  - `Sandwich_Approximation_Simulation_Higgs.py`
  - `Sandwich_Approximation_Simulation_Random.py`
  - `Visualize_Graphs.py`
- `data/`
  - `Influence Graphs/` - contains cascades used in the paper
  - `Monotonicity and Submodularity Analysis/` - contains generated example graphs for submodular/monotone evaluations

## Data content

This repository includes example graph outputs for monotonicity and submodularity evaluation, plus the paper cascades used in the Higgs study.

- `data/Influence Graphs/Cascade 112673/`
- `data/Influence Graphs/Cascade 264716/`

These folders contain the cascade-specific artifacts and graph data used in the paper.

- `data/Monotonicity and Submodularity Analysis/S Submodular Graphs/`
- `data/Monotonicity and Submodularity Analysis/S_c Submodular Graphs/`
- `data/Monotonicity and Submodularity Analysis/T Submodular Graphs/`
- `data/Monotonicity and Submodularity Analysis/T_c Submodular Graphs/`

These directories store the generated graph snapshots used to inspect submodularity and monotonicity behavior.

## Setup

### Python environment

Create a Python virtual environment and install required packages:

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

If `requirements.txt` is not available, install the main dependencies manually:

```bash
pip install numpy pandas networkx matplotlib seaborn
```

### CyNetDiff integration

This code depends on `CyNetDiff` for LT/PT model conversion and graph utilities. This can be found at: https://github.com/curtstutsman/CyNetDiff

Configure it as follows:

1. Place the `CyNetDiff` repository at the same level as this repo, for example:
   - `../CyNetDiff`
2. Ensure the Python path includes `CyNetDiff/src`.
   - Many scripts already append the parent directory to `sys.path`.
3. Install any CyNetDiff dependencies if required.

If your local layout differs, update the `sys.path.append(...)` calls in affected scripts or set `PYTHONPATH` accordingly.

### Higgs dataset setup

You can download the Higgs graphs online from the SNAP dataset (https://snap.stanford.edu/data/higgs-twitter.html). The code is currently set up with the dataset here:

- `..\network-data\higgs`

If your dataset location differs, update the `input_file` path inside each file before running.

Note: You will first need to run `Generate_Higgs_Cascade_Dictionaries.py` to generate the pickle file with the dictionary of subgraphs before running any files related to simulating on the Higgs network.

### Digg dataset setup

You can download the Digg graphs online from Figshare (https://figshare.com/articles/dataset/Digg_2009_social_news_votes_and_graph/2062467). The code is currently set up with the dataset here:

- `..\network-data\digg`

If your dataset location differs, update the `input_file` path inside each file before running.

Note: You will first need to run `Generate_Digg_Cascade_Dictionaries.py` to generate the pickle file with the dictionary of subgraphs before running any files related to simulating on the Digg network.

## Usage

### Generate alpha optimization heatmaps

```bash
python src/Optimizing_Alpha_Experiment.py
```

This script:

- runs experiments over varying alpha on higgs subgraphs
- loads output logs from `Experiments-Data-Logs`
- aggregates loss and topology metadata
- generates heatmaps comparing alpha values against metrics such as density, centrality, clustering coefficient, average path length, hub score, and bridge count
- saves an image called `Comprehensive_Topology_Heatmaps.png`

### Generate monotonicity/submodularity example graphs

```bash
python src/Submodular-Example.py
```

This script creates the sample S/T seed set runs used for non-monotonicity and non-submodularity proofs, and saves the output graph snapshots to:

- `S Submodular Graphs/`
- `S_c Submodular Graphs/`
- `T Submodular Graphs/`
- `T_c Submodular Graphs/`

### Inspect the paper cascades

The cascades used in the paper are stored in:

- `data/Influence Graphs/Cascade 112673/`
- `data/Influence Graphs/Cascade 264716/`

Use these folders to find the prepared cascade graphs.

### Run a Sandwich Approximation on a Random Graph

```bash
python src/Sandwich_Approximation_Simulation_Random.py
```

## Function Reference

### `Create_Subgraphs.py`

- `get_retweet_cascade(df, seed_nodes, max_size=None)`
  - Traces the propagation of a cascade from seed node(s), optionally limiting total size.
- `get_cascade_subgraph(full_df, cascade_df, neighbor_count=300)`
  - Builds a directed subgraph containing the cascade and nearby context edges.
- `get_actual_influence_spread(df, time_interval_seconds=3600*24)`
  - Computes actual cumulative spread over fixed time windows.

### `Run_Full_Experiment_v2.py`

- `run_full_experiment(alpha, input_file, real_time_interval=3600*10)`
  - Loads a cascade dictionary pickle and runs PT simulations for every cascade.
  - Saves results and loss data to disk.

### `Optimizing_Alpha_Experiment.py`

- `load_and_aggregate_results(log_folder)`
  - Loads pickle logs and aggregates alpha/loss/topology data.
- `generate_all_heatmaps(log_folder)`
  - Plots heatmaps showing mean loss across alpha values for multiple topology metrics.

### `Visualize_Graphs.py`

- `visualize_cascades(cascade_dict, output_folder='cascade_plots')`
  - Saves a colored PNG image of the cascade subgraph.
- `get_actual_influence_spread_visualized(cascade_info, time_interval_seconds=3600*24, output_dir='act_graphs')`
  - Generates time-step visualization frames showing active spread.

### Sandwich approximation scripts

- `Sandwich_Approximation_Simulation_Higgs.py`
  - Runs the sandwich approximation experiment using the Higgs dataset.
- `Sandwich_Approximation_Simulation_Random.py`
  - Runs the same process on a randomly generated graph.

## Notes

- Scripts expect `networkx`, `numpy`, `pandas`, `matplotlib`, and `seaborn`.
- Adjust dataset and CyNetDiff paths before running if your directory layout differs.
- The repository is intended to support both experiment execution and post-hoc analysis.

## Troubleshooting

- `ImportError: No module named CyNetDiff`
  - Verify `CyNetDiff` is available at the expected path and that `sys.path` is configured correctly.
- `FileNotFoundError` for the Higgs pickle
  - Verify the dataset path and update the `input_file` variable in `src/Run_Full_Experiment_v2.py`.
- `KeyError` or missing columns
  - Ensure input dataframes contain the expected columns such as `source`, `target`, and `timestamp`.
