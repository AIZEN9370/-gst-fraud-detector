import pandas as pd
from utils.data_generator import generate_synthetic_data
from ml.feature_engineering import extract_features
from ml.anomaly_detector import train_and_score

print("Generating data...")
df = generate_synthetic_data(100, 10)
print("Data generated. Size:", len(df))
print("Extracting features...")
features_df, _ = extract_features(df)
print("Features extracted. Shape:", features_df.shape)
print("Scoring...")
scored_df = train_and_score(features_df)
print("Scored. Shape:", scored_df.shape)
print("Top 3 suspects:")
print(scored_df.head(3)[['node_id', 'fraud_risk_score', 'explanation']])
