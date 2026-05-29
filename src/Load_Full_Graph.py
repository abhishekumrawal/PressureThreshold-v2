import networkx as nx
import pandas as pd
import pickle
import os

def load_graph(file_path):
    """
    Parses a raw edgelist file and constructs a cleaned NetworkX directed graph.

    Inputs:
    - file_path (str): The system path to the Higgs social network edgelist file.

    Outputs:
    - G (nx.DiGraph): A directed graph with NaNs removed, node IDs cast to integers, 
      and isolated nodes removed.
    """
    # Initialize an empty directed graph
    G = nx.DiGraph()

    # Load in chunks of 100,000 rows to be safe
    print("Loading data...")
    # Read the file
    df = pd.read_csv(file_path, sep=' ', header=None, names=['src', 'dst'])
    
    # 1. Drop NaNs
    df = df.dropna(subset=['src', 'dst'])
    
    # 2. Force to Integer (saves RAM and prevents float-based KeyErrors)
    df['src'] = df['src'].astype(int)
    df['dst'] = df['dst'].astype(int)

    # 3. Add edges directly from the values
    G.add_edges_from(df.values)

    print(f"Graph loaded! Total nodes: {G.number_of_nodes()}")

    # ensure no nodes without edges remain
    isolates = list(nx.isolates(G))
    G.remove_nodes_from(isolates)

    return G

def create_graph(file_name):
    """
    Manages graph persistence by loading a cached pickle file or triggering a fresh load.

    Inputs:
    - file_name (str): The filename/path where the pickled graph is stored.

    Outputs:
    - G (nx.DiGraph): The loaded social network graph.
    """
    if os.path.exists(file_name):
        print("Loading cached graph...")
        with open(file_name, 'rb') as f:
            G = pickle.load(f)
    else:
        print("Cached file not found. Processing raw data (this will take a moment)...")
        G = load_graph('../network-data/higgs/higgs-social_network.edgelist/higgs-social_network.edgelist')
        with open(file_name, 'wb') as f:
            pickle.dump(G, f)
    print(f"Ready! Graph has {G.number_of_nodes()} nodes.")
    return G