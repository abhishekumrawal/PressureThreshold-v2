import pickle
import numpy as np
import matplotlib.pyplot as plt
import os
from Run_Models import pad_to_length

"""
This file graphs the non-cumulative influence of a given seed node (set at bottom of file)
with varying alpha levels. 
It assumes that the cascade has already been stored in file location: ./Experiments-Data-Logs/data_cascade_{seed_id}_a{alpha-value}.pkl
It outputs graphs to file location: ./NonCumulativeGraphs/cascade_{seed_id}_non-cumulative_influence.png
"""

def plot_cascade_results(seed_id):
    file_path = f'./Experiments-Data-Logs/data_cascade_{seed_id}_a0.2.pkl'
    with open(file_path, 'rb') as f:
        data_2 = pickle.load(f)

    file_path = f"./Experiments-Data-Logs/data_cascade_{seed_id}_a0.5.pkl"
    with open(file_path, 'rb') as f:
        data_5 = pickle.load(f)

    file_path = f"./Experiments-Data-Logs/data_cascade_{seed_id}_a0.8.pkl"
    with open(file_path, 'rb') as f:
        data_8 = pickle.load(f)

    file_path = f"./Experiments-Data-Logs/data_cascade_{seed_id}_a0.pkl"
    with open(file_path, 'rb') as f:
        lt_data = pickle.load(f)

    # Extract time series data
    actual = np.diff(np.array(data_2['actual_spread']), prepend=0)
    pt_2_mean = np.diff(np.array(data_2['PT_mean']), prepend=0)
    pt_5_mean = np.diff(np.array(data_5['PT_mean']), prepend=0)
    pt_8_mean = np.diff(np.array(data_8['PT_mean']), prepend=0)
    lt_mean = np.diff(np.array(lt_data['PT_mean']), prepend=0)

    # pad to length
    max_len = max(len(actual), len(pt_2_mean), len(pt_5_mean), len(pt_8_mean), len(lt_mean))
    # apply padding so that PT, LT, and actual spread are all the same length
    pt_2_mean = pad_to_length(pt_2_mean, max_len)
    pt_5_mean = pad_to_length(np.array(pt_5_mean), max_len)
    pt_8_mean = pad_to_length(np.array(pt_8_mean), max_len)
    lt_mean  = pad_to_length(lt_mean, max_len)
    actual = pad_to_length(np.array(actual), max_len)
    time_steps = np.arange(len(actual))

    plt.figure(figsize=(10, 6), dpi=120)

    # Actual spread
    plt.plot(time_steps, actual, label='Actual Adopters', color='blue', linewidth=2, marker='o', linestyle='--',)

    # PT Model
    plt.plot(time_steps, pt_2_mean, label='Pressure Threshold (\u03B1 = 0.05)', color='green',marker='o', linestyle='--', linewidth=2)
    plt.plot(time_steps, pt_5_mean, label='PT Prediction (\u03B1 = 0.5)', color='purple',marker='o', linestyle='--', linewidth=2)
    plt.plot(time_steps, pt_8_mean, label='PT Prediction (\u03B1 = 0.8)', color='red',marker='o', linestyle='--', linewidth=2)

    # LT Model
    plt.plot(time_steps, lt_mean, label='LT Prediction', color='#ff7f0e', linewidth=2, marker='o', linestyle='--',)

    # Formatting
    plt.title(f'Cascade Adoption Over Time (Seed: {seed_id})')
    plt.xlabel('Time Step (t)')
    plt.ylabel('New Adopters')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    output_folder = f'NonCumulativeGraphs'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    save_path = os.path.join(output_folder, f"cascade_{seed_id}_non-cumulative_influence.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() 

if __name__ == "__main__":
    # TODO: adjust seed_id for cascade of interest
    plot_cascade_results(258751)