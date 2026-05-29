import os
import pickle
from Create_Subgraphs import get_actual_influence_spread
import matplotlib.pyplot as plt
from Run_Models import run_cascade_experiment_from_dict, pad_to_length
import numpy as np
from statistics import median

"""Run full PT experiment workflows for cascade dictionary inputs.

This module defines utilities to execute a full pressure-threshold (PT)
information diffusion experiment for a set of cascade dictionaries stored in a
pickle file. It loads cascade data, simulates the PT model for each cascade,
compares PT predictions against actual observed spread, saves result plots, and
serializes per-cascade outputs to disk.

The primary function is `run_full_experiment`, which processes every cascade in
an input file and writes detailed experiment logs into `Experiments-Data-Logs`.
"""


def run_full_experiment(alpha, input_file, real_time_interval=3600*10):    
    """Run a full PT model experiment for every cascade in a pickle file.

    Parameters:
        alpha (float): The PT model alpha parameter to use for every cascade.
        input_file (str): Path to a pickle file containing cascade dictionaries.
        real_time_interval (int): Time interval used for converting actual cascade
            timestamps into spread counts. Defaults to 3600*10 seconds.

    Behavior:
        - Loads the cascade dictionary from `input_file`.
        - Runs the PT cascade experiment for each seed cascade.
        - Compares PT predictions to actual observed spread.
        - Saves per-cascade result plots under `Combined-Graphs/a{alpha}`.
        - Writes a pickle log for each cascade into `Experiments-Data-Logs`.
    """
    # import cascade dictionary from pickle file
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
    with open(input_file, 'rb') as f:
        main_dict = pickle.load(f)

    # set up output pickle file
    log_folder = 'Experiments-Data-Logs'
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)

    all_PT_losses = []

    for seed_dict in main_dict.values():

        # run cascade
        PT_steps = run_cascade_experiment_from_dict(seed_dict, alpha=alpha)

        # calculate data for PT
        PT_mean = np.mean(PT_steps, axis=0) 
        PT_std_sim = np.std(PT_steps, axis=0)

        # visualize subgraph
        # visualize_cascades(cascade_dict, 'Cascade-Graphs')

        # visualize cascade using matplotlib
        # get the actual cascade data from your dictionary
        actual_spread = get_actual_influence_spread(seed_dict['dataframe'], real_time_interval)
        N = actual_spread[-1] if actual_spread else 1

        # calculate range of x-axis
        max_len = max(len(actual_spread), len(PT_mean))
        # apply padding so that PT, LT, and actual spread are all the same length
        PT_mean_padded = pad_to_length(PT_mean, max_len)
        PT_std_padded  = pad_to_length(PT_std_sim, max_len)
        actual_spread_padded = pad_to_length(np.array(actual_spread), max_len)

        # calculate loss function with normalized mean squeared error
        PT_loss = ((PT_mean_padded - actual_spread_padded) / N)**2
        
        all_PT_losses.append(PT_loss)

        # create the Plot
        plt.figure(figsize=(10, 6))

        # plot all curves on same x
        steps_x = range(max_len)

        # grab 5th and 95th percentile runs
        pt_lower_raw = np.percentile(PT_steps, 5, axis=0)  # 5th percentile
        pt_upper_raw = np.percentile(PT_steps, 95, axis=0) # 95th percentile

        # pad them for graphing
        pt_lower = pad_to_length(pt_lower_raw, max_len)
        pt_upper = pad_to_length(pt_upper_raw, max_len)
        
        # plot PT data
        plt.plot(steps_x, PT_mean_padded, color='green', 
                marker='o', linestyle='--',
                label='PT Model (Simulated Avg)', linewidth=2)
        plt.fill_between(steps_x, 
                        pt_lower, 
                        pt_upper, 
                        color='green', alpha=0.2)

        # plot actual data
        plt.plot(steps_x, actual_spread_padded, color='red', 
                marker='o', linestyle='--', label='Actual Retweet Cascade', linewidth=2)


        plt.title(f"Information Spread: PT Model vs Actual (Cascade {seed_dict.get('seed_node', 'N/A')})")
        plt.xlabel("Time Steps")
        plt.ylabel("Number of Activated Nodes")
        plt.yscale('log') # Set the y-axis to a logarithmic scale
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)

        # save to file
        output_folder = f'Combined-Graphs/a{alpha}'
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        save_path = os.path.join(output_folder, f"cascade_{seed_dict['seed_node']}_a{alpha}.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close() # close plot to free up memory

        # save all results in a dictionary
        cascade_results = {
            'seed_node': seed_dict['seed_node'],
            'PT_mean': PT_mean_padded,
            'PT_std': PT_std_padded,
            'actual_spread': actual_spread_padded,
            'PT_loss': PT_loss,
            'alpha': alpha,
            'metadata': {
                'density': seed_dict['density'],
                'centrality': seed_dict['seed_centrality'],
                'clustering_coeff': seed_dict['clustering_coeff'],
                'avg_path_length': seed_dict['avg_path_length'],
                'hub_score': seed_dict['hub_score'],
                'num_bridges': seed_dict['num_bridges']
            },
            'percentiles': {
                'pt_5': pt_lower,
                'pt_95': pt_upper,
            }
        }

        # save cascade information to pickle file
        log_filename = f"data_cascade_{seed_dict['seed_node']}_a{alpha}.pkl"
        with open(os.path.join(log_folder, log_filename), 'wb') as f:
            pickle.dump(cascade_results, f)