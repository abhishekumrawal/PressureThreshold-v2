import pandas as pd
import networkx as nx
import pickle, random
from Load_Full_Graph import *
from Create_Subgraphs import *

"""
    This file runs the code to create subgraphs from a variable amount of seed nodes and load them into a dictionary.
    The format of these subgraphs is specifically for the Diggs subgraphs.
    cascade_dict{
        seed id: seed_dict {
            'dataframe': data frame representing the realworld cascade
            'subgraph': network x sub graph
            'density': density of the graph
            'seed_centrality': eigenvector or pagerank density of the 
        }
    }
"""

min_cascade_size = 100
num_stories = 100
max_susceptible_per_voter = 5

# Load Digg Friendship Links (The Social Graph)
# Schema: mutual, friend_date, user_id, friend_id
friend_df = pd.read_csv(
    '../../network-data/digg/digg_friends.csv', 
    header=None, 
    names=['mutual', 'friend_date', 'user_id', 'friend_id']
)

# Load Digg Votes (The Activity/Cascades)
# Schema: vote_date, voter_id, story_id
votes_df = pd.read_csv(
    '../../network-data/digg/digg_votes1.csv', 
    header=None, 
    names=['vote_date', 'voter_id', 'story_id']
)

# Identify Seeds and Viral Stories
# The 'seed' is the first person to vote (the submitter)
story_sizes = votes_df.groupby("story_id").size()
eligible_stories = story_sizes[story_sizes >= min_cascade_size].index.to_series()

selected_stories = eligible_stories.sample(
    n=num_stories,
).tolist()
print(f"Sampled stories: {selected_stories}")

# Initialize dictionary
main_dict = {}
for s_id in selected_stories:
    # Create dictionary for each cascade
    seed_dict = {}

    # Extract and chronologically sort votes for this story
    story_votes = (
        votes_df[votes_df["story_id"] == s_id]
        .sort_values("vote_date")
        .copy()
    )
    seed_node = story_votes.iloc[0]["voter_id"]

    # Map: voter_id -> timestamp of first activation
    vote_times = story_votes.groupby("voter_id")["vote_date"].min().to_dict()
    cascade_nodes = set(vote_times.keys())
    first_vote_time = story_votes["vote_date"].min()

    # Filter valid social ties that existed prior to/during diffusion
    # user_id produces content -> friend_id consumes content (user_id -> friend_id)
    valid_friends = friend_df[
        (friend_df["friend_date"].isna()) | 
        (friend_df["friend_date"] <= story_votes["vote_date"].max())
    ]

    # Construct Subgraph Nodes (Voters + 1-hop out-neighbors exposed)
    out_edges = valid_friends[valid_friends["user_id"].isin(cascade_nodes)].copy()
    voter_to_voter = out_edges[out_edges["friend_id"].isin(cascade_nodes)]
    voter_to_non_voter = out_edges[~out_edges["friend_id"].isin(cascade_nodes)]
    if max_susceptible_per_voter is not None:
        voter_to_non_voter = (
            voter_to_non_voter.groupby("user_id", group_keys=False)
            .apply(lambda g: g.sample(n=min(len(g), max_susceptible_per_voter)))
        )
    subgraph_edges_df = pd.concat([voter_to_voter, voter_to_non_voter], ignore_index=True)
    subgraph_nodes = cascade_nodes.union(set(subgraph_edges_df["friend_id"]))

    # Induce edges within this subgraph
    subgraph_edges_df = valid_friends[
        valid_friends["user_id"].isin(subgraph_nodes) & 
        valid_friends["friend_id"].isin(subgraph_nodes)
    ]

    # Build NetworkX DiGraph
    G_sub = nx.from_pandas_edgelist(
        subgraph_edges_df,
        source="user_id",
        target="friend_id",
        create_using=nx.DiGraph()
    )
    G_sub.add_nodes_from(subgraph_nodes)

    diffusion_events = []
    # Look only at edges where source is an adopted node
    voter_edges = subgraph_edges_df[
        subgraph_edges_df["user_id"].isin(cascade_nodes) &
        subgraph_edges_df["friend_id"].isin(cascade_nodes)
    ]

    for _, row in voter_edges.iterrows():
        u, v = int(row["user_id"]), int(row["friend_id"])
        t_u = vote_times[u]
        t_v = vote_times[v]
        
        # Exposure condition: u adopted strictly before v
        if t_u < t_v:
            diffusion_events.append({
                "source": u,
                "target": v,
                "timestamp": t_v  # Time target was activated/influenced
            })

    diff_df = pd.DataFrame(diffusion_events)
    if not diff_df.empty:
        diff_df = diff_df.sort_values("timestamp").reset_index(drop=True)
    else:
        diff_df = pd.DataFrame(columns=["source", "target", "timestamp"])

    seed_dict["seed_node"] = seed_node
    seed_dict["dataframe"] = diff_df
    seed_dict["subgraph"] = G_sub
    
    # Metrics (Identical to Higgs Logic)
    # TODO: Uncomment below if you want more metadata on subgraphs
    seed_dict['density'] = nx.density(G_sub)
    
    # try:
    #     centrality = nx.eigenvector_centrality_numpy(G_sub)
    #     seed_dict['seed_centrality'] = centrality.get(G_sub, 0)
    # except:
    #     seed_dict['seed_centrality'] = nx.pagerank(G_sub).get(seed_node, 0)

    # seed_dict['clustering_coeff'] = nx.average_clustering(G_sub)

    # if not nx.is_weakly_connected(G_sub):
    #     largest_cc = max(nx.weakly_connected_components(G_sub), key=len)
    #     lwcc_subgraph = G_sub.subgraph(largest_cc)
    # else:
    #     lwcc_subgraph = G_sub
    # try:
    #     seed_dict['avg_path_length'] = nx.average_shortest_path_length(lwcc_subgraph)
    # except nx.NetworkXError:
    #     seed_dict['avg_path_length'] = 0 # Handle cases with isolated nodes

    # hubs, _ = nx.hits(G_sub, max_iter=100) 
    # seed_dict['hub_score'] = hubs.get(seed_node, 0)

    # undirected_sub = G_sub.to_undirected()
    # seed_dict['num_bridges'] = len(list(nx.bridges(undirected_sub)))

    # add to total dictionary
    main_dict[seed_node] = seed_dict

    print(f"Story {s_id}: |V|={G_sub.number_of_nodes()}, "
              f"|E|={G_sub.number_of_edges()}, "
              f"Observed Transmissions={len(diff_df)}")

# safe dictionary to file
output_file = '../../network-data/digg/cascades_dictionary.pkl'
with open(output_file, 'wb') as f:
    pickle.dump(main_dict, f, protocol=pickle.HIGHEST_PROTOCOL)

print("Save complete")