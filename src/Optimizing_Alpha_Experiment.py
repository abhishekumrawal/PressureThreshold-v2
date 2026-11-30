import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from Run_Full_Experiment_v2 import run_full_experiment

"""Optimize alpha experiment utilities.

This module provides helper functions for loading and aggregating pressure-threshold
experiment results stored as pickle files, and for generating heatmap visualizations
that compare alpha values against topology metrics.

The bottom of the script also runs a series of full experiments for a predefined
range of alpha values and produces a combined heatmap for the resulting logs.
"""

def load_and_aggregate_results(log_folder):
    """Load experiment result pickles and aggregate relevant fields.

    Parameters:
        log_folder (str): Path to a folder containing saved experiment `.pkl` files.

    Returns:
        pandas.DataFrame: Aggregated results with one row per log file and columns
            for alpha, loss, density, centrality, clustering coefficient, average
            path length, hub score, and bridge count.
    """

    all_data = []
    
    # Iterate through all saved simulation logs
    for filename in os.listdir(log_folder):
        if filename.endswith(".pkl"):
            with open(os.path.join(log_folder, filename), 'rb') as f:
                data = pickle.load(f)
                
                # Flatten the data for a DataFrame
                record = {
                    'alpha': float(data['alpha']),
                    'loss': np.mean(data['PT_loss'][-1]),
                    'density': float(data['metadata']['density']),
                    'centrality': float(data['metadata']['centrality']),
                    'clustering_coeff': float(data['metadata']['clustering_coeff']),
                    'avg_path_length': float(data['metadata']['avg_path_length']),
                    'hub_score': float(data['metadata']['hub_score']),
                    'bridge_count': float(data['metadata']['num_bridges'])
                }
                all_data.append(record)
                
    return pd.DataFrame(all_data)

def generate_all_heatmaps(log_folder):
    """Generate comprehensive heatmaps of loss by alpha and topology metrics.

    Parameters:
        log_folder (str): Path to a folder containing saved experiment `.pkl` files.

    This function loads aggregated experiment data, groups each topology metric into
    quantile-based buckets, and plots a heatmap for each metric showing the mean
    loss for each alpha. It also creates an overall heatmap across all data and
    highlights the alpha value with the minimum loss.

    The final figure is saved as `Comprehensive_Topology_Heatmaps.png`.
    """
    df = load_and_aggregate_results(log_folder)
    
    # Define the metrics we want to visualize
    metrics = ['density', 'centrality', 'clustering_coeff', 'avg_path_length', 'hub_score', 'bridge_count', 'all']
    
    # Create a figure with a grid of subplots
    fig, axes = plt.subplots(len(metrics), 1, figsize=(36, 6 * len(metrics)))
    
    for i, metric in enumerate(metrics):
        print(f"generative for {metric}")

        if metric == 'all':
            # No grouping — just overall average loss per alpha
            pivot = df.pivot_table(values='loss', columns='alpha', aggfunc='mean')
            pivot.index = ['All']  # single row for consistency
            
            sns.heatmap(
                pivot, annot=True, fmt=".4f",
                cmap='YlGnBu_r', ax=axes[i],
                cbar_kws={'label': 'MSE Loss'}
            )
            
            # Highlight global best alpha
            row_data = pivot.loc['All']
            min_alpha_col = pivot.columns.get_loc(row_data.idxmin())
            axes[i].add_patch(
                plt.Rectangle((min_alpha_col, 0), 1, 1,
                            fill=False, edgecolor='red', lw=4)
            )
            
            axes[i].set_title('PT Model Accuracy: Alpha vs. All Data')
            axes[i].set_xlabel('Alpha')
            axes[i].set_ylabel('All')
            
            continue

        # Bin the metric into Low, Medium, High (3 groups)
        quartiles = df[metric].quantile([0, 1/3, 2/3, 1]).unique()
        num_bins = len(quartiles) - 1
        
        # Map labels based on the number of resulting bins
        if num_bins >= 3:
            current_labels = ['Low', 'Medium', 'High']
            n_to_cut = 3
        elif num_bins == 2:
            current_labels = ['Low', 'High']
            n_to_cut = 2
        else:
            current_labels = ['All']
            n_to_cut = 1

        # Perform the qcut with the correct number of labels
        df[f'{metric}_group'] = pd.qcut(
            df[metric], 
            n_to_cut, 
            labels=current_labels, 
            duplicates='drop'
        )
        
        # Create pivot table for the heatmap
        pivot = df.pivot_table(values='loss', index=f'{metric}_group', columns='alpha', aggfunc='mean')
        
        # Plot heatmap on the corresponding subplot
        sns.heatmap(pivot, annot=True, fmt=".4f", cmap='YlGnBu_r', ax=axes[i], cbar_kws={'label': 'MSE Loss'})
        
        # Highlight the minimum loss (Optimal Alpha) for each row
        for row_idx, group in enumerate(pivot.index):
            row_data = pivot.loc[group]
            min_alpha_col = pivot.columns.get_loc(row_data.idxmin())
            axes[i].add_patch(plt.Rectangle((min_alpha_col, row_idx), 1, 1, fill=False, edgecolor='red', lw=4))
        
        axes[i].set_title(f'PT Model Accuracy: Alpha vs. {metric.capitalize()}')
        axes[i].set_xlabel('Alpha')
        axes[i].set_ylabel(f'{metric.capitalize()} Group')

    plt.tight_layout()
    plt.savefig('Comprehensive_Topology_Heatmaps.png', dpi=300)
    print("Heatmaps saved to Comprehensive_Topology_Heatmaps.png")

if __name__ == "__main__":
    # run full experiment for range of alphas
    input_file = '../network-data/higgs/cascades_dictionary.pkl'
    alpha_range = [0,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,.5,.55,.6,.65,.7,.75,.8,.85,.9,.95,1]
    alpha_range += [1.05,1.1,1.15,1.2,1.25,1.3,1.35,1.4,1.45,1.5]
    alpha_range += [1.55,1.6,1.65,1.7,1.75,1.8,1.85,1.9,1.95,2]
    for a in alpha_range:
        print(f"Testing Alpha: {a}")
        run_full_experiment(a, input_file)

    # export data to heatmap
    generate_all_heatmaps('Experiments-Data-Logs')