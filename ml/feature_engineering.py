import pandas as pd
from graph.graph_builder import build_nx_graph, build_dsa_graph, get_node_basic_metrics

def extract_features(df):
    """
    Extracts all graph features and returns a dataframe ready for ML.
    """
    # 1. Build graphs
    nx_g = build_nx_graph(df)
    dsa_g = build_dsa_graph(df)
    
    # 2. Get basic metrics
    basic_metrics = get_node_basic_metrics(nx_g, df)
    
    # 3. Get custom DSA metrics
    sccs = dsa_g.tarjan_scc()
    scc_size_map = {}
    for scc in sccs:
        for node in scc:
            scc_size_map[node] = len(scc)
            
    cycles = dsa_g.detect_short_cycles(max_length=3)
    cycle_count_map = {node: 0 for node in nx_g.nodes()}
    for cycle in cycles:
        for node in cycle:
            if node in cycle_count_map:
                cycle_count_map[node] += 1
                
    # 4. Combine features into DataFrame
    features_list = []
    for node in nx_g.nodes():
        node_features = basic_metrics[node].copy()
        node_features['node_id'] = node
        node_features['SCC_size'] = scc_size_map.get(node, 1)
        node_features['cycle_count'] = cycle_count_map.get(node, 0)
        features_list.append(node_features)
        
    features_df = pd.DataFrame(features_list)
    # Move node_id to front
    cols = ['node_id'] + [c for c in features_df.columns if c != 'node_id']
    features_df = features_df[cols]
    
    return features_df, nx_g
