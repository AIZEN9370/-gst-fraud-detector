# GST Fraud Detection using Graph Algorithms and Machine Learning

This repository contains a full end-to-end framework for detecting fake billing networks and circular trading patterns in business transactions. It uses custom Graph Data Structures (DFS for cycles, Tarjan's for Strongly Connected Components) combined with Scikit-learn's Isolation Forest anomaly detection.

## How to run locally
1. Install dependencies: `pip install -r requirements.txt`
2. Start the interactive dashboard: `python -m streamlit run app.py`
