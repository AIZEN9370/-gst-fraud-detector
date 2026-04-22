import networkx as nx
import pandas as pd
from graph.dsa_algorithms import DSA_Graph

def build_nx_graph(df):
    """
    Builds a networkx DiGraph from the transactions dataframe.
    """
    G = nx.DiGraph()
    for _, row in df.iterrows():
        u = row['seller_id']
        v = row['buyer_id']
        amount = row['transaction_amount']
        
        if G.has_edge(u, v):
            G[u][v]['weight'] += amount
            G[u][v]['count'] += 1
        else:
            G.add_edge(u, v, weight=amount, count=1)
            
    return G

def build_dsa_graph(df):
    """
    Builds our custom DSA graph for core algorithms.
    """
    dsa_g = DSA_Graph(directed=True)
    # Using set to avoid duplicate simple edges to save memory/time in DFS
    edges = set()
    for _, row in df.iterrows():
        u = row['seller_id']
        v = row['buyer_id']
        if (u, v) not in edges:
            dsa_g.add_edge(u, v)
            edges.add((u, v))
    return dsa_g

def get_node_basic_metrics(G, df):
    """
    Calculates basic networkx-driven node metrics.
    """
    in_degrees = dict(G.in_degree())
    out_degrees = dict(G.out_degree())
    clustering = nx.clustering(G) # Treats as undirected for clustering
    
    # Precompute edge counts per node from dataframe
    node_transactions = {}
    node_unique_partners = {}
    node_transaction_amounts = {}
    node_pairs = {}
    
    for _, row in df.iterrows():
        u = row['seller_id']
        v = row['buyer_id']
        amount = row['transaction_amount']
        
        for node in [u, v]:
            if node not in node_transactions:
                node_transactions[node] = 0
                node_unique_partners[node] = set()
                node_transaction_amounts[node] = []
                node_pairs[node] = []
                
            node_transactions[node] += 1
            partner = v if node == u else u
            node_unique_partners[node].add(partner)
            node_transaction_amounts[node].append(amount)
            
            # To track repeated ratio, sorting so direction doesn't matter
            pair = tuple(sorted([u, v]))
            node_pairs[node].append(pair)
            
    metrics = {}
    for node in G.nodes():
        tx_count = node_transactions.get(node, 0)
        unique_partners_count = len(node_unique_partners.get(node, set()))
        amounts = node_transaction_amounts.get(node, [0])
        
        # Calculate repeated transaction ratio
        pairs = node_pairs.get(node, [])
        if len(pairs) > 0:
            unique_pairs_count = len(set(pairs))
            repeated_ratio = (len(pairs) - unique_pairs_count) / len(pairs)
        else:
            repeated_ratio = 0.0
            
        metrics[node] = {
            'in_degree': in_degrees.get(node, 0),
            'out_degree': out_degrees.get(node, 0),
            'clustering_coeff': clustering.get(node, 0.0),
            'number_of_transactions': tx_count,
            'number_of_unique_partners': unique_partners_count,
            'avg_transaction_amount': sum(amounts) / len(amounts) if amounts else 0,
            'repeated_transaction_ratio': repeated_ratio
        }
        
    return metrics
