import matplotlib.pyplot as plt
import networkx as nx
import os
import pandas as pd

"""Graph visualization utilities for cascade analysis.

This module provides helpers to visualize cascade subgraphs and to generate
time-step visualizations of actual influence spread. The main functions are
`visualize_cascades`, which draws and saves a colored cascade subgraph, and
`get_actual_influence_spread_visualized`, which creates snapshots of cascade
growth over time.
"""
def visualize_cascades(cascade_dict, output_folder='cascade_plots'):
    """Draw and save a colored cascade subgraph image.

    Parameters:
        cascade_dict (dict): Dictionary containing at least 'seed_node',
            'subgraph', and 'dataframe'.
        output_folder (str): Directory where output PNG files will be saved.

    Returns:
        None
    """
    # load the dictionary

    # create output directory
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    seed_id = cascade_dict['seed_node']
    G = cascade_dict['subgraph']

    nodes_to_remove = [n for n in G.nodes() if pd.isna(n) or n is None or str(n).lower() == 'nan']
    if nodes_to_remove:
        G.remove_nodes_from(nodes_to_remove)


    cascade_df = cascade_dict['dataframe']
    
    # identify nodes for coloring
    cascade_nodes = set(cascade_df['source']).union(set(cascade_df['target']))
    
    color_map = []
    for node in G.nodes():
        if node == seed_id:
            color_map.append('red')        # color seed nodes red
        elif node in cascade_nodes:
            color_map.append('orange')     # color nodes in cascade orange
        else:
            color_map.append('skyblue')    # other nodes are light blue

    # draw the graph
    plt.figure(figsize=(10, 8))
    
    # use spring_layout for a balanced "social" look
    print(f"Output graph picture of {len(G.nodes())} nodes...")
    #print(f"Nodes in graph: {list(G.nodes())}") # Check if 'nan' appears in the list
    #print(f"Edges in graph: {list(G.edges())}")
    pos = nx.spring_layout(G, k=0.15, iterations=20)
    
    nx.draw(G, pos, 
            node_color=color_map, 
            with_labels=False, 
            node_size=50, 
            edge_color='gray', 
            alpha=0.6,
            width=0.5,
            arrowsize=7)

    plt.title(f"Cascade Subgraph: Seed {seed_id}\n(Red: Seed, Orange: Cascade, Blue: Neighbors)")
    
    # save to file
    save_path = os.path.join(output_folder, f"cascade_{seed_id}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # close plot to free up memory

    print(f"Done! Photos saved in /{output_folder}")


def get_actual_influence_spread_visualized(cascade_info, time_interval_seconds=3600*24, output_dir="act_graphs"):
    """Create time-step visualizations of actual cascade spread.

    Parameters:
        cascade_info (dict): Dictionary containing 'subgraph' (NetworkX graph),
            'seed_node' (node ID), and 'dataframe' (cascade edge data).
        time_interval_seconds (int): Length of each time step in seconds.
        output_dir (str): Directory where step images are saved.

    Returns:
        list[int]: Cumulative activated user counts at each time step.
    """
    df = cascade_info['dataframe']

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    if df.empty:
        return [1]

    # Identify columns
    target_col = 'target' if 'target' in df.columns else df.columns[1]
    time_col = 'timestamp' if 'timestamp' in df.columns else df.columns[2]
    
    df = df.sort_values(by=time_col)
    start_time, end_time = df[time_col].min(), df[time_col].max()
    
    # Setup for visualization
    full_G = cascade_info['subgraph']
    # find the local index of your global seed_node
    nodes = list(full_G.nodes)
    global_seed = cascade_info['seed_node']
    seed_node = nodes.index(global_seed)
    pos = nx.spring_layout(full_G, seed=42) # Fixed layout so nodes don't jump around
    
    actual_history = [1]
    current_time_cutoff = start_time
    step = 0

    while current_time_cutoff <= end_time:
        # Filter data up to now
        mask = df[time_col] <= current_time_cutoff
        active_edges = df[mask]
        activated_users = set(active_edges[target_col]) | {seed_node}
        
        # Update history
        actual_history.append(len(activated_users))
        
        # Color nodes: Red for seed, Green for activated, Grey for others
        node_colors = []
        for node in full_G.nodes():
            if node == seed_node:
                node_colors.append('red')
            elif node in activated_users:
                node_colors.append('orange')
            else:
                node_colors.append('skyblue')

        # Create and save the graph snapshot
        plt.figure(figsize=(10, 8))

        nx.draw(full_G, pos, 
                node_color=node_colors, 
                with_labels=False, 
                node_size=50, 
                edge_color='gray', 
                alpha=0.6,
                width = 0.5,
                arrowsize = 7)
        
        # Draw edges that have actually "fired" in a darker color
        # current_edges = list(zip(active_edges[source_col], active_edges[target_col]))
        # nx.draw_networkx_edges(full_G, pos, edgelist=current_edges, edge_color='black', width=1.5)

        plt.title(f"Cascade at T + {step} intervals\nActive Users: {len(activated_users)}")
        plt.savefig(f"{output_dir}/step_{step:03d}.png")
        plt.close()

        current_time_cutoff += time_interval_seconds
        step += 1
        
    return actual_history