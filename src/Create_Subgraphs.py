"""Utilities for extracting retweet cascades and building cascade-centric subgraphs.

This module contains helpers that work with retweet edge data and follower
networks to construct subgraphs around cascades and compute actual influence spread histories.
"""

import random
import networkx as nx
import pandas as pd


def get_retweet_cascade(df, seed_nodes, max_size=None):
    """Trace the propagation of a retweet cascade from one or more seed nodes.

    Parameters:
        df (pd.DataFrame): Retweet edge dataframe with columns ['source', 'target'].
        seed_nodes (iterable): Seed nodes where the cascade begins.
        max_size (int, optional): Maximum number of nodes to include in the cascade.

    Returns:
        pd.DataFrame: Dataframe containing edges from the cascade expansion.
    """
    # list of all nodes in the cascade
    nodes_in_cascade = set(seed_nodes)
    cascade_edges = []

    # start looking for diffusion starting at the seed_node
    current_layer = set(seed_nodes)

    while current_layer:
        # Check if we've already hit the limit before searching deeper
        if max_size and len(nodes_in_cascade) >= max_size:
            break

        # find all rows where the source is in our current layer
        mask = df['source'].isin(current_layer)
        next_level_df = df[mask]

        # if our current layer creates no diffusion (cascade is done), break
        if next_level_df.empty:
            break

        # Enforce max_size limit if specified
        if max_size:
            # Determine which nodes in this layer are actually new
            potential_new_targets = set(next_level_df['target'].unique()) - nodes_in_cascade
            
            # If adding all new nodes would exceed the limit
            if len(nodes_in_cascade) + len(potential_new_targets) > max_size:
                remaining_slots = max_size - len(nodes_in_cascade)
                
                if remaining_slots > 0:
                    # Randomly sample nodes to fill the remaining slots
                    allowed_new_nodes = set(random.sample(list(potential_new_targets), remaining_slots))
                    
                    # We keep edges that point to:
                    # 1. Existing nodes (don't increase size)
                    # 2. The allowed new nodes
                    valid_targets = nodes_in_cascade.union(allowed_new_nodes)
                    
                    # Filter the dataframe
                    next_level_df = next_level_df[next_level_df['target'].isin(valid_targets)]
                    
                    cascade_edges.append(next_level_df)
                    nodes_in_cascade.update(allowed_new_nodes)
                
                # Stop processing further layers as we are full
                break

        # add these edges to our cascade list
        cascade_edges.append(next_level_df)

        # set current layer to look at next layer, protecting against duplicates
        new_targets = set(next_level_df['target'].unique())
        current_layer = new_targets - nodes_in_cascade

        # update the master list of nodes involved
        nodes_in_cascade.update(new_targets)
    
    # if the seed node got no retweets, return a blank dataframe
    if not cascade_edges:
        return pd.DataFrame(columns=df.columns)

    # combine all found layers into one dataframe
    df = pd.concat(cascade_edges).drop_duplicates()
    return df

def get_cascade_subgraph(full_df, cascade_df, neighbor_count=300):
    """Build a directed subgraph containing a cascade plus contextual neighbors.

    Parameters:
        full_df (pd.DataFrame): Full edge list dataframe with columns ['src', 'dst'].
        cascade_df (pd.DataFrame): Retweet cascade dataframe with columns
            ['source', 'target'] representing the cascade edges.
        neighbor_count (int): Maximum number of additional context edges to include.

    Returns:
        networkx.DiGraph: A directed subgraph containing the cascade edges and a
            sampled set of neighboring edges from the full network.
    """

    # Identify seed nodes
    cascade_nodes = set(cascade_df['source']).union(set(cascade_df['target']))
    
    # Step 1 Expansion
    mask_1 = (full_df['src'].isin(cascade_nodes)) | (full_df['dst'].isin(cascade_nodes))
    neighbors_step1_df = full_df[mask_1]
    nodes_step1 = set(neighbors_step1_df['src']).union(set(neighbors_step1_df['dst']))
    
    # Step 2 Expansion 
    mask_2 = (full_df['src'].isin(nodes_step1)) | (full_df['dst'].isin(nodes_step1))
    neighbors_step2_df = full_df[mask_2]
    
    # Combine and Remove Existing Cascade Edges
    # We combine first to avoid doing the expensive merge twice
    combined_neighbors = pd.concat([neighbors_step1_df, neighbors_step2_df]).drop_duplicates()
    
    # Identify edges to exclude (the ones already in the cascade)
    # Using a join or a multi-column 'isin' check is usually cleaner
    exclude_keys = cascade_df.set_index(['source', 'target']).index
    combined_neighbors['edge_key'] = list(zip(combined_neighbors['src'], combined_neighbors['dst']))
    
    context_candidates = combined_neighbors[~combined_neighbors['edge_key'].isin(exclude_keys)]

    # Sample and Clean
    actual_sample_size = min(len(context_candidates), neighbor_count)
    sampled_context = context_candidates.sample(n=actual_sample_size)
    
    sampled_context_clean = sampled_context[['src', 'dst']].rename(
        columns={'src': 'source', 'dst': 'target'}
    )
    
    # Final Subgraph Construction
    final_edges_df = pd.concat([cascade_df[['source', 'target']], sampled_context_clean]).drop_duplicates()
    
    return nx.from_pandas_edgelist(
        final_edges_df, 
        source='source', 
        target='target', 
        create_using=nx.DiGraph()
    )


def get_actual_influence_spread(df, time_interval_seconds=3600*24):
    """Compute actual cumulative influence spread over fixed time intervals.

    Parameters:
        df (pd.DataFrame): A cascade dataframe containing at least two columns
            representing source/target and a timestamp column.
        time_interval_seconds (int): The time window size for each step.

    Returns:
        list[int]: Cumulative counts of unique activated target users at each
            interval, including the seed node.
    """
    if df.empty:
        return [1] # Only the seed node exists
    
    #time_interval = pd.Timedelta(seconds=time_interval_seconds)
    time_interval = time_interval_seconds

    # ensure the dataframe is sorted by the timestamp
    time_col = 'timestamp' if 'timestamp' in df.columns else df.columns[2]
    target_col = 'target' if 'target' in df.columns else df.columns[1]
    
    df = df.sort_values(by=time_col)
    
    start_time = df[time_col].min()
    end_time = df[time_col].max()
    
    # define our cumulative spread list
    actual_history = [1]
    
    # iterate through time in windows
    current_time_cutoff = start_time
    
    while current_time_cutoff <= end_time:
        mask = df[time_col] <= current_time_cutoff
        users_at_step = set(df[mask][target_col])
        actual_history.append(len(users_at_step) + 1)
        current_time_cutoff += time_interval
        
    return actual_history