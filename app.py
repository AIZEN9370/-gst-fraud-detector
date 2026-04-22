import streamlit as st
import pandas as pd
import pathlib
import plotly.graph_objects as go
import networkx as nx

from utils.data_generator import generate_synthetic_data
from ml.feature_engineering import extract_features
from ml.anomaly_detector import train_and_score

st.set_page_config(page_title="GST Fraud Detection Dashboard", layout="wide")

st.title("🛡️ GST Fraud Detection using Graph & ML")

# Sidebar interactions
st.sidebar.header("Data Source")

uploaded_file = st.sidebar.file_uploader("Upload Personal Data (CSV)", type=["csv"])
st.sidebar.markdown(
    """<small>Expected columns: `seller_id`, `buyer_id`, `transaction_amount`</small>""", 
    unsafe_allow_html=True
)

data_dir = pathlib.Path(__file__).parent.resolve()
data_file = data_dir / "synthetic_transactions.csv"

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.sidebar.success(f"Loaded {uploaded_file.name}!")
    except Exception as e:
        st.sidebar.error(f"Error reading file: {e}")
        st.stop()
else:
    st.sidebar.write("---")
    st.sidebar.write("**Or use synthetic data:**")
    if st.sidebar.button("Generate New Synthetic Data"):
        with st.spinner("Generating transaction network..."):
            df_new = generate_synthetic_data(num_normal=800, num_fraud_nodes=20)
            df_new.to_csv(data_file, index=False)
            st.sidebar.success("New synthetic data generated!")

    try:
        df = pd.read_csv(data_file)
    except FileNotFoundError:
        st.sidebar.warning("No data found. Please upload a CSV or generate synthetic data.")
        st.stop()

st.sidebar.write(f"**Total Transactions:** {len(df)}")
st.sidebar.write(f"**Unique Businesses:** {len(set(df['seller_id'].unique()) | set(df['buyer_id'].unique()))}")

# Main Tabs
tab_data, tab_dashboard, tab_graph = st.tabs(["Raw Data", "Fraud Dashboard", "Network Visualization"])

with tab_data:
    st.subheader("Recent Transactions")
    st.dataframe(df.head(100))

with st.spinner("Analyzing graph structure and computing ML scores..."):
    features_df, nx_g = extract_features(df)
    scored_df = train_and_score(features_df)

with tab_dashboard:
    st.subheader("Suspicious Businesses")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Flagged", int(scored_df['is_fraud_suspect'].sum()))
    col2.metric("Mean Risk Score", f"{scored_df['fraud_risk_score'].mean():.2f}")
    col3.metric("Max Cycles Detected", int(scored_df['cycle_count'].max()))
    
    st.write("### Top High-Risk Entities")
    
    # Select columns to display
    display_cols = ['node_id', 'fraud_risk_score', 'explanation', 'number_of_transactions', 
                    'avg_transaction_amount', 'cycle_count', 'SCC_size']
    
    st.dataframe(
        scored_df[display_cols].head(50).style.background_gradient(subset=['fraud_risk_score'], cmap='Reds')
    )

with tab_graph:
    st.subheader("Suspicious Subgraph Visualization")
    st.write("Showing connections for top 20 high-risk nodes (and their immediate neighbors) for readability.")
    
    top_suspects = scored_df.head(20)['node_id'].tolist()
    
    # Induce subgraph
    sub_nodes = set(top_suspects)
    # Add neighbors of top suspects to see context
    for node in top_suspects:
        sub_nodes.update(list(nx_g.successors(node)))
        sub_nodes.update(list(nx_g.predecessors(node)))
        
    H = nx_g.subgraph(sub_nodes)
    
    # Compute layout
    pos = nx.spring_layout(H, seed=42)
    
    edge_x = []
    edge_y = []
    for edge in H.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=0.5, color='#888'),
        hoverinfo='none',
        mode='lines')

    node_x = []
    node_y = []
    node_text = []
    node_color = []
    
    for node in H.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        # Color red if in top suspects, else blue
        if node in top_suspects:
            node_color.append('red')
            info = scored_df[scored_df['node_id'] == node].iloc[0]
            node_text.append(f"{node}<br>Risk: {info['fraud_risk_score']}<br>Reason: {info['explanation']}")
        else:
            node_color.append('lightblue')
            node_text.append(f"{node} (Neighbor)")

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers',
        hoverinfo='text',
        marker=dict(
            showscale=False,
            color=node_color,
            size=10,
            line_width=2))
        
    node_trace.text = node_text

    fig = go.Figure(data=[edge_trace, node_trace],
                 layout=go.Layout(
                    title=dict(text='<br>Network Connections of Suspected Fraud Rings', font=dict(size=16)),
                    showlegend=False,
                    hovermode='closest',
                    margin=dict(b=20,l=5,r=5,t=40),
                    xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                    yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                    )
                    
    st.plotly_chart(fig, use_container_width=True)
