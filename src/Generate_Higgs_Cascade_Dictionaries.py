import pandas as pd
from Load_Full_Graph import *
from Create_Subgraphs import *

"""
    This file runs the code to create subgraphs from a variable amount of seed nodes and load them into a dictionary
    cascade_dict{
        seed id: seed_dict {
            'dataframe': data frame representing the realworld cascade
            'subgraph': network x sub graph
            'density': density of the graph
            'seed_centrality': eigenvector or pagerank density of the 
        }
    }
"""

# read in follower/followee dataframe
graph = create_graph('../network-data/higgs/higgs_graph.pkl')
follower_df = pd.read_csv('../network-data/higgs/higgs-social_network.edgelist/higgs-social_network.edgelist', sep=' ', header=None, names=['src', 'dst'])
# load in retweet information and organize chronologically
file_path = '../network-data/higgs/higgs-activity_time.txt/higgs-activity_time.txt'
print("Reading retweet data...")
activity_df = pd.read_csv(file_path, sep=' ', header=None, names=['source', 'target', 'timestamp', 'interaction'])
retweet_df = activity_df.query("interaction == 'RT'")
retweet_df = retweet_df.sort_values('timestamp')

# Clean the retweet data
retweet_df = retweet_df.dropna(subset=['source', 'target'])
# Clean the follower data
follower_df = follower_df.dropna(subset=['src', 'dst'])

# correct the slice (len // 2)
half_index = len(retweet_df) // 2
first_half_df = retweet_df.iloc[:half_index]

# count ONLY from the first half so seeds are 'early'
early_counts = first_half_df.groupby('source').size()

# group by 'viral' status
viral_candidates = early_counts[early_counts > 5].index.tolist()
non_viral_candidates = early_counts[early_counts <= 5].index.tolist()

# randomly select 100 seeds from each group
seeds_v = random.sample(viral_candidates, 100) # take only viral candidates
seeds_nv = random.sample(non_viral_candidates, 0)
study_seeds = seeds_v + seeds_nv

# initialize dictionary
main_dict = {}
for seed in study_seeds:
    # create dictionary for each cascade
    seed_dict = {}

    # Store the starter node explicitly
    seed_dict['seed_node'] = seed

    # initialize cascade each cascade with a data frame
    seed_df = get_retweet_cascade(retweet_df, [seed], None)
    print(f"Dataframe: {len(seed_df)}")
    seed_dict['dataframe'] = seed_df 

    # create a subgraph of (100-500 nodes) surrounding each cascade
    seed_graph = get_cascade_subgraph(follower_df, seed_df, 500)
    seed_dict['subgraph'] = seed_graph
    print(f"Subgraph: {len(seed_graph.nodes())}\n")

    # get characteristics of the graphs
    seed_dict['density'] = nx.density(seed_graph)

    try: # try using eigenvector_centrality
        centrality = nx.eigenvector_centrality_numpy(seed_graph)
        seed_dict['seed_centrality'] = centrality.get(seed, 0)
    except: # if this doesn't converge, use pagerank
        seed_dict['seed_centrality'] = nx.pagerank(seed_graph).get(seed,0)

    seed_dict['clustering_coeff'] = nx.average_clustering(seed_graph)

    if not nx.is_weakly_connected(seed_graph):
        largest_cc = max(nx.weakly_connected_components(seed_graph), key=len)
        lwcc_subgraph = seed_graph.subgraph(largest_cc)
    else:
        lwcc_subgraph = seed_graph
    try:
        seed_dict['avg_path_length'] = nx.average_shortest_path_length(lwcc_subgraph)
    except nx.NetworkXError:
        seed_dict['avg_path_length'] = 0 # Handle cases with isolated nodes

    hubs, _ = nx.hits(seed_graph, max_iter=100) 
    seed_dict['hub_score'] = hubs[seed]

    undirected_sub = seed_graph.to_undirected()
    seed_dict['num_bridges'] = len(list(nx.bridges(undirected_sub)))

    # add to total dictionary
    main_dict[seed] = seed_dict

    print(f"Story {seed}: |V|={seed_graph.number_of_nodes()}, "
                  f"|E|={seed_graph.number_of_edges()}")

# safe dictionary to file
output_file = '../network-data/higgs/cascades_dictionary.pkl'
with open(output_file, 'wb') as f:
    pickle.dump(main_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Save complete")