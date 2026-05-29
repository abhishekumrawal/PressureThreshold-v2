import numpy as np
import array
import sys
import os
import matplotlib.pyplot as plt
import networkx as nx

# imports CyNetDiff functions (assumes repo is cloned on same level)
grandparent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(grandparent)
from CyNetDiff.src.cynetdiff.utils import networkx_to_lt_model, networkx_to_pt_model, set_activation_weighted_cascade
"""
    This file includes helper functions for running PT experiments
"""
# helper function for padding numpy arrays
def pad_to_length(arr, target_len):
    """Pad a one-dimensional array to a target length.

    If the input array is shorter than the target length, the final element is repeated
    until the desired length is reached. If the array is already at or above the target
    length, it is returned unchanged.

    Args:
        arr: One-dimensional array-like object.
        target_len: Desired output length.

    Returns:
        A numpy array padded to the requested length.
    """
    current_len = len(arr)
    if current_len < target_len:
        return np.pad(arr, (0, target_len - current_len), mode='edge')
    return arr

# Runs MC simulation of PT or LT based on information in input dictionary
# - alpha: setting of the paramter (if alpha = 0, LT model will be run)
# - visualize: the first run into graphs at each time step if asserted true
# - num_simulations: number of MC simulations ran on each experiment
def run_cascade_experiment_from_dict( cascade_dict,
                            alpha = 0,
                            visualize = False,
                            num_simulations = 1000
                            ):
    """Run a cascade experiment from a dictionary containing a subgraph and seed.

    This helper function converts a NetworkX subgraph into either a pressure-threshold (PT)
    or linear-threshold (LT) model, assigns seed nodes, and executes multiple Monte Carlo
    simulations. Each simulation assigns new random thresholds and tracks activation history
    until the cascade terminates.

    Args:
        cascade_dict: Dictionary with keys 'subgraph' and 'seed_node'.
        alpha: PT parameter; if 0 the LT model is used, otherwise PT is used.
        visualize: Whether to save network visualizations for the first simulation.
        num_simulations: Number of Monte Carlo simulations to run.

    Returns:
        A numpy array of shape (num_simulations, num_steps) containing activation counts
        at every time step for each simulation.
    """

    # subgraph representing this cascade and surounding neighbors
    subgraph = cascade_dict['subgraph']
    seed_id = cascade_dict['seed_node']

    # remove cycles from subgraph
    subgraph.remove_edges_from(list(nx.selfloop_edges(subgraph)))

    # set edge weights (3 options)
    #set_activation_uniformly_random(subgraph)
    #set_activation_random_sample(subgraph, {0.1,0.01,0.001})
    set_activation_weighted_cascade(subgraph)   # how was set in original experiment

    # convert to a cynetdiff graph
    if (alpha != 0) :
        model, _ = networkx_to_pt_model(subgraph, alpha)
        model_type = "PT"
    else:
        model, _ = networkx_to_lt_model(subgraph)
        model_type = "LT"

    print(f"Running {model_type} experiment on {cascade_dict['seed_node']}...")

    # allow for changes between cynetdiff model and nx subgraph 
    node_to_idx = {node: i for i, node in enumerate(subgraph.nodes())}

    # set seed nodes
    seed_idx = node_to_idx[cascade_dict['seed_node']]
    model.set_seeds([seed_idx])

    # use spring_layout for a balanced look
    # outside of loop so that graph stays constant
    pos = nx.spring_layout(subgraph, seed=42)

    if (visualize):
        # open folder for saving graph to memory
        output_folder = f'{model_type}-Cascade Graphs'
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

    # list where each is the history of a simulation
    all_runs = []
    for _ in range(num_simulations):
        # reset model so that only seed nodes are activated
        model.reset_model()
        # reset random thresholds each time
        num_nodes = len(subgraph.nodes)
        rand_vals = np.random.random(num_nodes)
        thresholds_buffer = array.array('f', rand_vals)
        model._assign_thresholds(thresholds_buffer)
        
        # start history at beginning
        new_nodes = [model.get_newly_activated_nodes()]
        activated_nodes = set(model.get_activated_nodes())
        history = []

        # run LT Model
        while(new_nodes):

            # only create pictures of graph on the first run and if visualize was selected
            if (visualize and len(all_runs) == 0):
                # print(f"outputting graph with {history[-1]} active nodes")

                color_map = []
                for node in subgraph.nodes():
                    node_idx = node_to_idx[node]

                    if node_idx == seed_idx:
                        color_map.append('red')        # color seed nodes red
                    elif node_idx in activated_nodes:
                        color_map.append('orange')     # color active nodes orange
                    else:
                        color_map.append('skyblue')    # other nodes are light blue

                # draw the graph
                plt.figure(figsize=(10, 8))
                
                nx.draw(subgraph, pos, 
                        node_color=color_map, 
                        with_labels=False, 
                        node_size=50, 
                        edge_color='gray', 
                        alpha=0.6,
                        width=0.5,
                        arrowsize=7)

                plt.title(f"Cascade Subgraph: Seed {seed_id}\n(Red: Seed, Orange: Cascade, Blue: Neighbors)")

                save_path = os.path.join(output_folder, f"{model_type}_graph_{seed_id}_{len(history)}.png")
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                plt.close() # close plot to free up memory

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

    return runs_array

# Run PT from a given graph, seed nodes, and alpha
# - thresholds_buffers: optional input to provide sets of the thresholds for each run
#   - this allows for reproducability
# - num_simulations: optional input to specify number of MC simulations
def run_pt_cascade_experiment_from_graph(subgraph, seeds, alpha, 
                                         thresholds_buffers = np.array(0),
                                         num_simulations = 1000):
    """Run PT or LT cascade experiments on a given subgraph and seed set.

    The function prepares the subgraph by removing self-loops, assigning weighted
    cascade activation probabilities, converting the graph to a CynetDiff model, and
    then running repeated simulations. Threshold buffers can be provided for reproducible
    results.

    Args:
        subgraph: NetworkX graph representing the cascade environment.
        seeds: Iterable of seed node IDs in the subgraph.
        alpha: PT parameter; if zero the LT model is used.
        thresholds_buffers: Optional array of threshold vectors for each simulation.
        num_simulations: Number of Monte Carlo simulations to run.

    Returns:
        A numpy array containing the mean activation count per time step across simulations.
    """
    #print(f"running test on {len(seeds)} seeds")

    # remove cycles from subgraph
    subgraph.remove_edges_from(list(nx.selfloop_edges(subgraph)))
    set_activation_weighted_cascade(subgraph)

    if (alpha > 0):
        model, _ = networkx_to_pt_model(subgraph, alpha)
    else:
        model, _ = networkx_to_lt_model(subgraph)

    # convert seed nodes to seeds with respect to to Cynetdif graph labeling
    node_to_idx = {node: i for i, node in enumerate(subgraph.nodes())}
    seeds_idx = []
    for s in seeds:
        seeds_idx.append(node_to_idx[s])
    model.set_seeds(seeds_idx)

    all_runs = []
    for i in range(num_simulations):
        # reset model so that only seed nodes are activated
        model.reset_model()

        if (thresholds_buffers.any()):
            # if inputted threshold buffers, use those
            thresholds_buffer = array.array('f', thresholds_buffers[i])
        else:
            # reset random thresholds each time
            num_nodes = len(subgraph.nodes)
            rand_vals = np.random.random(num_nodes)
            thresholds_buffer = array.array('f', rand_vals)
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

# outputs the loss function with 90% error bars
def save_loss_plot(lt_data, pt_data, title, filename):
    """Create and save a loss plot for LT and PT model results.

    The function pads each run to the longest time series, computes the mean loss per
    time step, builds 90% percentile confidence intervals, and saves the plot to the
    `Loss-Functions` directory.

    Args:
        lt_data: Iterable of LT loss sequences, each a list or array of loss values.
        pt_data: Iterable of PT loss sequences, each a list or array of loss values.
        title: Plot title.
        filename: Output filename for the saved PNG file.
    """
    # average all losses
    # pad the shorter runs with their final value
    LT_max_steps = max(len(run) for run in lt_data)
    LT_padded_losses = [np.pad(run, (0, LT_max_steps - len(run)), mode='edge') for run in lt_data]
    # convert padded runs to a numpy array and perform average
    LT_losses_array = np.array(LT_padded_losses)
    LT_average_losses = np.mean(LT_losses_array, axis=0)

    # pad the shorter runs with their final value
    PT_max_steps = max(len(run) for run in pt_data)
    PT_padded_losses = [np.pad(run, (0, PT_max_steps - len(run)), mode='edge') for run in pt_data]
    # convert padded runs to a numpy array and perform average
    PT_losses_array = np.array(PT_padded_losses)
    PT_average_losses = np.mean(PT_losses_array, axis=0)

    # set x_axis of plots
    x_axis = range(len(PT_average_losses))

    # # calculate std for error bars
    # PT_std = np.std(PT_losses_array, axis=0) 
    # LT_std = np.std(LT_losses_array, axis=0)

    # calculate error bars with percentiles
    pt_lower = np.percentile(PT_losses_array, 5, axis=0)  # 5th percentile
    pt_upper = np.percentile(PT_losses_array, 95, axis=0) # 95th percentile

    lt_lower = np.percentile(LT_losses_array, 5, axis=0)  # 5th percentile
    lt_upper = np.percentile(LT_losses_array, 95, axis=0) # 95th percentile

    # Plot PT Model Loss Function
    # Plot the mean line
    plt.plot(x_axis, PT_average_losses, color='green', 
            marker='o', linestyle='--',
            label='PT Model (Loss)', linewidth=2)
    # Calculate bounds (half a standard deviation on each side)
    # pt_upper = PT_average_losses + PT_std
    # pt_lower = PT_average_losses - PT_std
    # Fill the interval
    plt.fill_between(x_axis, pt_lower, pt_upper, color='green', alpha=0.2, label='PT Confidence')

    # Plot LT Model Loss Function
    # Plot the mean line (half a standard deviation on each side)
    plt.plot(x_axis, LT_average_losses, color='blue',
            marker='o', linestyle='--', 
            label='LT Model (Loss)', linewidth=2)
    # Calculate bounds
    # lt_upper = LT_average_losses + LT_std
    # lt_lower = LT_average_losses - LT_std
    # Fill the interval
    plt.fill_between(x_axis, lt_lower, lt_upper, color='blue', alpha=0.2, label='LT Confidence')

    plt.title(title)
    plt.xlabel("Time Steps")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    # save to file
    output_folder = 'Loss-Functions'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    save_path = os.path.join(output_folder, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # close plot to free up memory