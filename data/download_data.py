"""
Script to download the Kaggle E-Commerce A/B testing dataset.
If downloading fails, generates a realistic synthetic dataset as fallback.
"""

import os
import pandas as pd
import numpy as np

DATA_URL = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/e-commerce_ab_test.csv"
OUTPUT_FILE = os.path.join(os.path.dirname(__file__), "ab_data.csv")

def generate_synthetic_data(num_rows=294000) -> pd.DataFrame:
    """
    Generates a realistic synthetic dataset with the same schema
    (294000 rows, ~12% base conversion rate, ~2% lift in treatment).
    """
    print("Generating synthetic data...")
    np.random.seed(42)
    
    # 50/50 split between control and treatment
    group = np.random.choice(['control', 'treatment'], size=num_rows, p=[0.5, 0.5])
    
    # Matching landing page
    landing_page = np.where(group == 'control', 'old_page', 'new_page')
    
    # Base conversion rate ~12%, treatment conversion rate ~12.24%
    p_control = 0.12
    p_treatment = 0.1224
    
    # Generate conversions
    rand_vals = np.random.rand(num_rows)
    converted = np.where(group == 'control', 
                         (rand_vals < p_control).astype(int), 
                         (rand_vals < p_treatment).astype(int))
    
    df = pd.DataFrame({
        'user_id': np.arange(100000, 100000 + num_rows),
        'timestamp': pd.date_range(start='2023-01-01', periods=num_rows, freq='min'),
        'group': group,
        'landing_page': landing_page,
        'converted': converted
    })
    
    # Add a few mismatch errors to be realistic (like original dataset)
    # e.g., control seeing new_page
    mismatch_idx = np.random.choice(num_rows, size=int(num_rows * 0.01), replace=False)
    df.loc[mismatch_idx, 'landing_page'] = np.where(df.loc[mismatch_idx, 'landing_page'] == 'old_page', 'new_page', 'old_page')
    
    return df

def download_data():
    """
    Tries to download the data via pandas from a public URL.
    Falls back to generating synthetic data on failure.
    """
    try:
        print(f"Attempting to download data from {DATA_URL}...")
        df = pd.read_csv(DATA_URL)
        print("Download successful.")
    except Exception as e:
        print(f"Failed to download data: {e}")
        print("Falling back to synthetic data generation.")
        df = generate_synthetic_data()
        
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Data saved to {OUTPUT_FILE} (Shape: {df.shape})")

if __name__ == "__main__":
    download_data()
