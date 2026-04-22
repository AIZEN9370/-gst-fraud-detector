import pandas as pd
import numpy as np
import random
import datetime

def generate_synthetic_data(num_normal=800, num_fraud_nodes=20):
    """
    Generates a synthetic dataset of GST transactions.
    
    Includes normal transactions (random) and fraudulent patterns:
    - Circular trading (A -> B -> C -> A)
    - Dense subgraphs / Clusters
    """
    np.random.seed(42)
    random.seed(42)
    
    # Generate business IDs
    all_businesses = [f"GSTIN_{i:04d}" for i in range(1, 401)]
    normal_businesses = all_businesses[:-num_fraud_nodes]
    fraud_businesses = all_businesses[-num_fraud_nodes:]
    
    transactions = []
    
    start_date = datetime.date(2023, 1, 1)
    
    # 1. Normal Transactions (Random pair generation)
    for _ in range(num_normal):
        seller = random.choice(all_businesses)
        buyer = random.choice(all_businesses)
        while seller == buyer:
            buyer = random.choice(all_businesses)
            
        amount = round(random.uniform(100.0, 50000.0), 2)
        days_offset = random.randint(0, 365)
        trx_date = start_date + datetime.timedelta(days=days_offset)
        
        transactions.append([seller, buyer, amount, trx_date])
        
    # 2. Fraud Pattern: Circular Trading (A -> B -> C -> A)
    # Let's create a few tight cycles among fraud businesses
    num_cycles = 5
    for _ in range(num_cycles):
        cycle_size = random.randint(3, 5)
        cycle_nodes = random.sample(fraud_businesses, cycle_size)
        base_amount = round(random.uniform(100000.0, 500000.0), 2)
        
        for i in range(cycle_size):
            seller = cycle_nodes[i]
            buyer = cycle_nodes[(i + 1) % cycle_size]
            
            # They trade similar large amounts back and forth
            amount = round(base_amount + random.uniform(-1000.0, 1000.0), 2)
            days_offset = random.randint(0, 365)
            trx_date = start_date + datetime.timedelta(days=days_offset)
            transactions.append([seller, buyer, amount, trx_date])

            # Optionally add reverse transactions for even denser loops
            if random.random() > 0.5:
                amount_rev = round(base_amount + random.uniform(-500.0, 500.0), 2)
                transactions.append([buyer, seller, amount_rev, trx_date])

    # 3. Fraud Pattern: Dense Bipartite or Clustered Trading
    # A single node trading large amounts with many specific nodes heavily
    hub = random.choice(fraud_businesses)
    spokes = random.sample(fraud_businesses, 10)
    for spoke in spokes:
        for _ in range(random.randint(5, 10)):  # repeated transactions
            amount = round(random.uniform(50000.0, 200000.0), 2)
            days_offset = random.randint(0, 365)
            trx_date = start_date + datetime.timedelta(days=days_offset)
            transactions.append([hub, spoke, amount, trx_date])
            if random.random() > 0.3:
                transactions.append([spoke, hub, amount, trx_date])

    df = pd.DataFrame(transactions, columns=['seller_id', 'buyer_id', 'transaction_amount', 'date'])
    return df

if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv("synthetic_transactions.csv", index=False)
    print(f"Generated {len(df)} transactions.")
