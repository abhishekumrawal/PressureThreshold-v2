import numpy as np
import heapq
import pickle
import os, sys
import math
import array

grandparent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(grandparent)
from CyNetDiff.src.cynetdiff.utils import networkx_to_lt_model

from Run_Models import run_pt_cascade_experiment_from_graph

"""
Run CELF-based influence spread comparisons for M+, LT, and PT.

This file provides helper functions to simulate influence spread under the
M+ and LT/PT models, select seed nodes using the CELF optimization method,
and compare candidate seed sets on a single example cascade graph loaded from
pickle data.

The bottom section of the script runs the sandwhich approximation strategy
presented in the paper. Specifically, it loads a benchmark cascade graph, runs CELF
for the M+ variant, standard LT, and PT, then evaluates candidate seed sets and
reports the final data-dependent greedy approximation guarantee.
"""

def run_M_plus(G, seeds, alpha, thresholds_buffers):
    """Compute M+ influence spread using 1000 Monte Carlo LT simulations.

    The M+ variant statically inflates edge influence weights by alpha before
    running a standard linear threshold process on the resulting graph.

    Parameters:
        G (networkx.Graph): Original directed or undirected graph to simulate.
        seeds (list): Seed node list for influence propagation.
        alpha (float): Inflation parameter added to baseline edge influence.
        thresholds_buffers (numpy.ndarray): Pre-sampled threshold values for
            the Monte Carlo runs, shape (num_runs, num_nodes).

    Returns:
        numpy.ndarray: Average spread history across all Monte Carlo runs.
    """
    # Create a copy so we don't permanently alter the original graph's weights
    G_plus = G.copy()

    # alter the graph weights according to M+ definition: w^+_uv = min(1, w_uv + alpha)
    for _, to_node, edge_data in G_plus.edges(data=True):
        baseline_weight = 1 / (G_plus.in_degree(to_node))

        edge_data["influence"] = min(1, baseline_weight + alpha)
    
    # Run standard LT (alpha=0) on the pre-inflated M+ graph
    model, _ = networkx_to_lt_model(G_plus)

    # convert seed nodes to seeds with respect to to Cynetdif graph labeling
    node_to_idx = {node: i for i, node in enumerate(G.nodes())}
    seeds_idx = []
    for s in seeds:
        seeds_idx.append(node_to_idx[s])
    model.set_seeds(seeds_idx)

    all_runs = []
    for i in range(1000):
        # reset model so that only seed nodes are activated
        model.reset_model()

        thresholds_buffer = array.array('f', thresholds_buffers[i])
        model._assign_thresholds(thresholds_buffer)
        
        # start history at beginning
        new_nodes = [model.get_newly_activated_nodes()]
        activated_nodes = set(model.get_activated_nodes())
        history = []

        # run LT Model
        while(new_nodes):
            activated_nodes = set(map(int, model.get_activated_nodes()))
            history.append(len(activated_nodes))
            model.advance_model()

            new_nodes = list(model.get_newly_activated_nodes())
        
        # save influence spread
        all_runs.append(history)

    # pad the shorter runs with their final value
    max_steps = max(len(run) for run in all_runs)
    padded_runs = [run + [run[-1]] * (max_steps - len(run)) for run in all_runs]

    # convert padded runs to a numpy array and perform average
    runs_array = np.array(padded_runs)
    return np.mean(runs_array, axis=0)


def get_celf_nodes(G, k, alpha, run_function, thresholds_buffers):
    """Select seed nodes using the CELF approximation for influence maximization.

    Parameters:
        G (networkx.Graph): Graph on which to perform influence spread.
        k (int): Number of seeds to select.
        alpha (float): Parameter forwarded to the spread function.
        run_function (callable): A function that accepts (G, seeds, alpha,
            thresholds_buffers) and returns spread history.
        thresholds_buffers (numpy.ndarray): Threshold samples used by the model.

    Returns:
        tuple[list, float]: Selected seed set and the estimated spread for that
            set.
    """
    q = []
    count = 0
    for node in G.nodes():
        spread = run_function(G, [node], alpha, thresholds_buffers)[-1]
        heapq.heappush(q, (-spread, node, 0))
        count += 1
    
    neg_gain, first_node, _ = heapq.heappop(q)
    S = [first_node]
    current_spread = -neg_gain
    
    for i in range(1, k):
        print(f"checking {i}...")
        matched = False
        while not matched:
            neg_gain, node, last_iter = heapq.heappop(q)
            if last_iter == i:
                S.append(node)
                current_spread += (-neg_gain)
                matched = True
            else:
                new_spread = run_function(G, S + [node], alpha, thresholds_buffers)[-1]
                new_gain = new_spread - current_spread
                heapq.heappush(q, (-new_gain, node, i))
    return S, current_spread

# --- Setup ---
# Load a single example cascade dictionary from the Higgs dataset for analysis.
input_file = '../network-data/higgs/cascades_dictionary_4_13.pkl'
if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
with open(input_file, 'rb') as f:
    main_dict = pickle.load(f)

# Select a specific cascade and associated graph for seed selection experiments.
curr_dict = main_dict[112673]
G = curr_dict['subgraph']
n = len(list(G.nodes()))
k = 5

# Pre-generate random threshold buffers for the Monte Carlo LT runs.
rng = np.random.default_rng()
thresholds_buffers = rng.random((1000, n)) 

alpha = 0.5

print(f"Graph has {n} nodes")
print(f"Graph has {len(list(G.edges()))} edges")

# --- Run CELF for the three bounding models ---
# Compare seed selection for M+, standard LT, and PT.
print("Running Mplus")
mplus_S, mplus_current_spread = get_celf_nodes(G, k, alpha, run_M_plus, thresholds_buffers)
print(f"M+ Seeds: {mplus_S}")
print(f"M+ current spread: {mplus_current_spread}")

print("Running LT")
lt_S, lt_current_spread = get_celf_nodes(G, k, 0, run_pt_cascade_experiment_from_graph, thresholds_buffers)
print(f"LT Seeds: {lt_S}")
print(f"LT current spread: {lt_current_spread}")

print("Running PT")
pt_S, pt_current_spread = get_celf_nodes(G, k, alpha, run_pt_cascade_experiment_from_graph, thresholds_buffers)
print(f"PT Seeds: {pt_S}")
print(f"PT current spread: {pt_current_spread}")

# --- Find S_sand ---
# Evaluate the three CELF-produced candidate seed sets using the true PT model.
print("\nEvaluating candidate sets for S_sand...")
candidate_sets = {
    "PT_Seeds": pt_S,
    "LT_Seeds": lt_S,
    "Mplus_Seeds": mplus_S
}

best_spread = -1
S_sand = None
S_sand_name = ""

for name, combo in candidate_sets.items():
    # Compute the actual PT spread for each candidate seed set.
    spread = run_pt_cascade_experiment_from_graph(G, combo, alpha, thresholds_buffers)[-1]
    print(f"Spread of {name} under PT: {spread}")
    
    if spread > best_spread:
        best_spread = spread
        S_sand = combo
        S_sand_name = name

print(f"\nS_sand is {S_sand_name} with seeds: {S_sand}")

# --- Calculate Data-Dependent Bound Ratio ---
# Compare PT performance on M+ seeds versus M+ performance on the same seeds.
pt_on_mplus = run_pt_cascade_experiment_from_graph(G, mplus_S, alpha, thresholds_buffers)[-1]
# M+ spread for the same seed set.
mplus_on_mplus = run_M_plus(G, mplus_S, alpha, thresholds_buffers)[-1]

# Calculate Sandwhich Approximation Data-Dependent Bound Ratio and Approximation Guarantee
ratio = pt_on_mplus / mplus_on_mplus
final_bound = ratio * (1 - 1/math.e)

print(f"\nnumerator (PT spread of M+ seeds): {pt_on_mplus}")
print(f"denominator (M+ spread of M+ seeds): {mplus_on_mplus}")
print(f"Ratio: {ratio}")
print(f"Final Data-Dependent Bound: {final_bound}")