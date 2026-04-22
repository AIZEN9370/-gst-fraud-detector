from sklearn.ensemble import IsolationForest
import pandas as pd
import numpy as np

def train_and_score(features_df, contamination=0.1):
    """
    Trains an Isolation Forest model and assigns risk scores.
    Returns the dataframe with scores and flags.
    """
    # Exclude node_id for training
    X = features_df.drop(columns=['node_id'])
    
    # Handle any potential NaNs
    X = X.fillna(0)
    
    # Train Isolation Forest
    clf = IsolationForest(
        n_estimators=100, 
        max_samples='auto', 
        contamination=contamination, 
        random_state=42
    )
    
    clf.fit(X)
    
    # Get anomaly scores (-1 for anomalies, 1 for normal according to sklearn)
    # The decision_function gives continuous score where lower is more anomalous
    scores = clf.decision_function(X)
    
    # Convert scores to 0-100 risk score Space
    # MinMax scaling but inverted (lower decision function score = higher risk)
    min_score = scores.min()
    max_score = scores.max()
    
    risk_scores = 100 * (1 - (scores - min_score) / (max_score - min_score + 1e-10))
    
    features_df['fraud_risk_score'] = np.round(risk_scores, 2)
    features_df['is_anomaly_ml'] = clf.predict(X) == -1
    
    # Hard heuristic flags based on logic
    features_df['is_fraud_suspect'] = features_df.apply(
        lambda row: True if (row['is_anomaly_ml']) or (row['cycle_count'] > 2) or (row['SCC_size'] > 3) else False,
        axis=1
    )
    
    # Explainability: why was it flagged?
    def explain_flag(row):
        reasons = []
        if row['cycle_count'] > 0:
            reasons.append(f"In {row['cycle_count']} cycles")
        if row['SCC_size'] > 3:
            reasons.append(f"Large SCC ({row['SCC_size']} nodes)")
        if row['repeated_transaction_ratio'] > 0.5:
            reasons.append("High repeated trading")
        if row['avg_transaction_amount'] > 100000:
            reasons.append("Anomalous high value transactions")
            
        if not reasons and row['is_anomaly_ml']:
            reasons.append("Unusual multi-dimensional pattern (ML)")
        elif not reasons:
            reasons.append("Normal Behavior")
            
        return " | ".join(reasons)
        
    features_df['explanation'] = features_df.apply(explain_flag, axis=1)
    
    # Sort by risk score
    features_df = features_df.sort_values(by='fraud_risk_score', ascending=False)
    
    return features_df
