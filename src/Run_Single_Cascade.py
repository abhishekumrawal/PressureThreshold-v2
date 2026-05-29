from Visualize_Graphs import get_actual_influence_spread_visualized
from Run_Models import run_cascade_experiment, pad_to_length
import pickle
import os
import numpy as np
import matplotlib.pyplot as plt

"""
    This file runs a full PT vs. LT vs. actual for a single dictionary
"""

# load in dictionary
input_file = '../network-data/higgs/cascades_dictionary.pkl'
if not os.path.exists(input_file):
    print(f"Error: {input_file} not found.")
with open(input_file, 'rb') as f:
    main_dict = pickle.load(f)

# get desired dictionary
seed_node = 35344
alpha = .5
cascade_dict = main_dict[seed_node]

# run cascade
LT_steps = run_cascade_experiment(cascade_dict, visualize = True)
PT_steps = run_cascade_experiment(cascade_dict, is_PT = True, visualize = True, alpha=alpha)

# calculate data for LT
LT_mean = np.mean(LT_steps, axis=0) 
LT_std_sim = np.std(LT_steps, axis=0)
# calculate data for PT
PT_mean = np.mean(PT_steps, axis=0) 
PT_std_sim = np.std(PT_steps, axis=0)

# get the actual cascade data from your dictionary
actual_spread = get_actual_influence_spread_visualized(cascade_dict, 3600*10)

# calculate loss function
PT_loss = []
LT_loss = []
for i in range(max(len(actual_spread), max(len(LT_mean), len(PT_mean)))):

    actual_val = actual_spread[i] if i < len(actual_spread) else actual_spread[-1]
    LT_val = LT_mean[i] if i < len(LT_mean) else LT_mean[-1]
    PT_val = PT_mean[i] if i < len(PT_mean) else PT_mean[-1]

    PT_loss.append((PT_val - actual_val)**2)
    LT_loss.append((LT_val - actual_val)**2)


# create the Plot
plt.figure(figsize=(10, 6))

# calculate range of x-axis
max_len = max(len(LT_mean), len(PT_mean))
if actual_spread:
    max_len = max(max_len, len(actual_spread))

# apply padding
LT_mean_padded = pad_to_length(LT_mean, max_len)
LT_std_padded  = pad_to_length(LT_std_sim, max_len) 
PT_mean_padded = pad_to_length(PT_mean, max_len)
PT_std_padded  = pad_to_length(PT_std_sim, max_len)

# plot all curves on same x
steps_x = range(max_len)
        
# plot LT data
plt.plot(steps_x, LT_mean_padded, color='blue', 
            marker='o', linestyle='--',
            label='LT Model (Simulated Avg)', linewidth=2)
plt.fill_between(steps_x, 
                    LT_mean_padded - LT_std_padded, 
                    LT_mean_padded + LT_std_padded,
                    color='blue', alpha=0.2)


# plot PT data
plt.plot(steps_x, PT_mean_padded, color='green', 
            marker='o', linestyle='--',
            label='PT Model (Simulated Avg)', linewidth=2)
plt.fill_between(steps_x, 
                    PT_mean_padded - PT_std_padded, 
                    PT_mean_padded + PT_std_padded, 
                    color='green', alpha=0.2)

# plot actual data
if actual_spread:
    actual_spread_padded = pad_to_length(np.array(actual_spread), max_len)
    plt.plot(steps_x, actual_spread_padded, color='red', 
            marker='o', linestyle='--', label='Actual Retweet Cascade', linewidth=2)


plt.title(f"Information Spread: LT Model vs PT Model vs Actual (Cascade {cascade_dict.get('seed_node', 'N/A')})")
plt.xlabel("Time Steps")
plt.ylabel("Number of Activated Nodes")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# save to file
output_folder = 'Combined-Graphs-Single-Run'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

save_path = os.path.join(output_folder, f"cascade_{cascade_dict['seed_node']}_{alpha}.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close() # close plot to free up memory

# Plot loss function
plt.figure(figsize=(10, 6))
x_axis = range(len(PT_loss))

# Plot PT Model Loss Function
# Plot the mean line
plt.plot(x_axis, PT_loss, color='green', 
        marker='o', linestyle='--',
        label='PT Model (Loss)', linewidth=2)


# Plot LT Model Loss Function
# Plot the mean line (half a standard deviation on each side)
plt.plot(x_axis, LT_loss, color='blue',
         marker='o', linestyle='--', 
         label='LT Model (Loss)', linewidth=2)

plt.title(f"Loss: Models vs Actual")
plt.xlabel("Time Steps")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# save to file
output_folder = 'Combined-Graphs-Single-Run'
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

save_path = os.path.join(output_folder, f"loss_{seed_node}_{alpha}.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close() # close plot to free up memory


# plot the first run for both models
max_len = max(len(LT_steps[0]), max(len(PT_steps[0]), len(actual_spread)))
LT_run_padded = pad_to_length(LT_steps[0], max_len)
PT_run_padded = pad_to_length(PT_steps[0], max_len)
actual_spread_padded = pad_to_length(actual_spread_padded, max_len)

# create the Plot
plt.figure(figsize=(10, 6))

# plot all curves on same x
steps_x = range(max_len)
        
# plot LT data
plt.plot(steps_x, LT_run_padded, color='blue', 
            marker='o', linestyle='--',
            label='LT Model First Run', linewidth=2)

# plot PT data
plt.plot(steps_x, PT_run_padded, color='green', 
            marker='o', linestyle='--',
            label='PT Model First Run', linewidth=2)

# plot actual data
if actual_spread:
    actual_spread_padded = pad_to_length(np.array(actual_spread), max_len)
    plt.plot(steps_x, actual_spread_padded, color='red', 
            marker='o', linestyle='--', label='Actual Retweet Cascade', linewidth=2)


plt.title(f"Information Spread: LT Model vs PT Model vs Actual (Cascade {cascade_dict.get('seed_node', 'N/A')})")
plt.xlabel("Time Steps")
plt.ylabel("Number of Activated Nodes")
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

save_path = os.path.join(output_folder, f"cascade_run_one_{cascade_dict['seed_node']}_{alpha}.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
plt.close() # close plot to free up memory