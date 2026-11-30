import networkx as nx
import array
import os
import sys
import pickle
import matplotlib.pyplot as plt

"""
This file creates a random graph and evaluates if it contains an example of non-submodularity
under the PT model. If it does, it outputs the graphs and metadata. 
"""

grandparent = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(grandparent)
from CyNetDiff.src.cynetdiff.utils import networkx_to_pt_model

# set for reproducibility
alpha = 0.5
seed = 60

def output(G, seeds, active, run, count):
    """Save a colored visualization of the graph state."""

    output_folder = f'{run} Submodular Graphs'
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    pos = nx.spring_layout(G, seed=42)
    color_map = []
    for node in G.nodes():

        if node in seeds:
            color_map.append('red')        # color seed nodes red
        elif node in active:
            color_map.append('orange')     # color active nodes orange
        else:
            color_map.append('skyblue')    # other nodes are light blue

    # draw the graph
    plt.figure(figsize=(10, 8))
    
    nx.draw(G, pos, 
            node_color=color_map, 
            with_labels=True, 
            node_size=50, 
            edge_color='gray', 
            alpha=0.6,
            width=0.5,
            arrowsize=7)
    edge_labels = nx.get_edge_attributes(G, 'weight')
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, label_pos=0.5, font_color='red')


    plt.title(f"Cascade Subgraph: Seed {seeds}\n(Red: Seed, Orange: Cascade, Blue: Neighbors)")

    save_path = os.path.join(output_folder, f"graph_{count}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close() # close plot to free up memory

def run_once(G, alpha, seeds, thresholds_buffer):
    """Run one PT simulation and return activated node sets per step."""

    model, _ = networkx_to_pt_model(G, alpha)

    node_to_idx = {node: i for i, node in enumerate(G.nodes())}
    seed_idx = [node_to_idx[s] for s in seeds]
    model.set_seeds(seed_idx)

    # reset random thresholds each time
    model._assign_thresholds(thresholds_buffer)

    # start history at beginning
    new_nodes = [model.get_newly_activated_nodes()]
    activated_nodes = set(model.get_activated_nodes())
    history = []

    # run LT Model
    while(new_nodes):

        activated_nodes = set(map(int, model.get_activated_nodes()))
        history.append(activated_nodes)
        model.advance_model()

        new_nodes = list(model.get_newly_activated_nodes())

    return history

def build_example_graph():
    """Return a small directed example graph for submodularity testing."""
    G = nx.DiGraph()
    G.add_nodes_from([0, 1, 2, 3, 4])
    G.add_edges_from([(1, 3), (4, 1), (1, 2), (2, 0), (0, 1)])
    return G
G = build_example_graph()


thresholds_buffer = array.array("f", [0.6, 0.7, 0.4, 0.6, 0.2])

seed_set = [2, 0, 1]
S = [seed_set[0]]
T = [seed_set[0], seed_set[1]]
c = [seed_set[2]]

# run PT on each graph
run_1 = run_once(G, alpha, S, thresholds_buffer)
run_2 = run_once(G, alpha, S + c, thresholds_buffer)
run_3 = run_once(G, alpha, T, thresholds_buffer)
run_4 = run_once(G, alpha, T + c, thresholds_buffer)

# calculate counts and gains for each run
run_1_count = [len(r) for r in run_1]
run_2_count = [len(r) for r in run_2]
run_3_count = [len(r) for r in run_3]
run_4_count = [len(r) for r in run_4]

gain_1 = run_2_count[-1] - run_1_count[-1]
gain_2 = run_4_count[-1] - run_3_count[-1]

# output results and graphs if we find a non-submodular example
print("Run 1:", run_1)
print("Run 1 counts:", run_1_count)
print("Run 2:", run_2)
print("Run 2 counts:", run_2_count)
print("Run 3:", run_3)
print("Run 3 counts:", run_3_count)
print("Run 4:", run_4)
print("Run 4 counts:", run_4_count)
print("gain_1:", gain_1)
print("gain_2:", gain_2)

if gain_2 > gain_1 >= 0:
    print("outputting graphs...")
    print("seeds:", seed_set)
    print("thresholds:", thresholds_buffer)
    print("random seed:", seed)

    for i in range(len(run_1_count)):
        output(G, S, run_1[i], "S", i)
    for i in range(len(run_2_count)):
        output(G, S + c, run_2[i], "S_c", i)
    for i in range(len(run_3_count)):
        output(G, T, run_3[i], "T", i)
    for i in range(len(run_4_count)):
        output(G, T + c, run_4[i], "T_c", i)
else:
    output(G, [], [], "Submodular", 0)

# save results to a pickle file for later analysis
results = {
    "graph": G,
    "S": S,
    "T": T,
    "c": c,
    "Run S": run_1,
    "Run S_c": run_2,
    "Run T": run_3,
    "Run T_c": run_4,
    "Thresholds": thresholds_buffer,
    "seed": seed,
}
with open("submodular_data.pkl", "wb") as f:
    pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Save complete")