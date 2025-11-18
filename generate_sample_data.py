"""
Generate synthetic data for testing advanced models

This creates sample data that mimics the structure of the Kaggle competition data
when real data is not available.
"""

import pandas as pd
import numpy as np
from pathlib import Path

def generate_liquidity_shock_data(n_samples: int = 1000, n_securities: int = 3):
    """
    Generate synthetic limit order book data with liquidity shocks

    Args:
        n_samples: Number of liquidity shock events to generate
        n_securities: Number of different securities

    Returns:
        DataFrame with structure matching the Kaggle competition
    """

    np.random.seed(42)

    print(f"Generating {n_samples} synthetic liquidity shock events...")

    data = {}

    # Row IDs
    data['row_id'] = range(1, n_samples + 1)

    # Security IDs (e.g., 18, 73, 102)
    security_ids = [18, 73, 102][:n_securities]
    data['security_id'] = np.random.choice(security_ids, size=n_samples)

    # Trade statistics
    data['p_tcount'] = np.random.randint(50, 500, size=n_samples)
    data['p_value'] = np.random.uniform(1000, 10000, size=n_samples)
    data['trade_vwap'] = np.random.uniform(50, 150, size=n_samples)
    data['trade_volume'] = np.random.randint(100, 1000, size=n_samples)

    # Initiator (buyer or seller) - will be encoded to is_seller
    data['initiator'] = np.random.choice(['B', 'S'], size=n_samples)

    # Generate bid and ask prices for events 1-100
    # Simulate realistic order book dynamics
    for i in range(1, 101):
        # Base price with trend
        base_bid = data['trade_vwap'] - np.random.uniform(0.5, 2.0, size=n_samples)
        base_ask = data['trade_vwap'] + np.random.uniform(0.5, 2.0, size=n_samples)

        # Add noise and momentum
        if i > 1:
            # Prices should be correlated with previous prices
            prev_bid = data[f'bid{i-1}']
            prev_ask = data[f'ask{i-1}']

            data[f'bid{i}'] = prev_bid + np.random.normal(0, 0.1, size=n_samples)
            data[f'ask{i}'] = prev_ask + np.random.normal(0, 0.1, size=n_samples)
        else:
            data[f'bid{i}'] = base_bid
            data[f'ask{i}'] = base_ask

        # Ensure ask > bid
        spread = np.abs(data[f'ask{i}'] - data[f'bid{i}'])
        spread = np.maximum(spread, 0.1)  # Minimum spread
        data[f'ask{i}'] = data[f'bid{i}'] + spread

    # Transaction types for events 1-50 (T = Trade, Q = Quote)
    # Event 49 is always a Trade (the liquidity shock)
    for i in range(1, 51):
        if i == 49:
            data[f'transtype{i}'] = ['T'] * n_samples
        else:
            # Mix of trades and quotes
            data[f'transtype{i}'] = np.random.choice(['T', 'Q'], size=n_samples, p=[0.3, 0.7])

    # Timestamps (seconds since start)
    for i in range(1, 51):
        data[f'time{i}'] = np.random.uniform(0, 100, size=n_samples)

    df = pd.DataFrame(data)

    return df


def encode_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables

    This matches the encodeData() function from the original notebook
    """
    print("Encoding categorical variables...")

    # Encode initiator: B=0, S=1
    df.insert(df.columns.get_loc('initiator') + 1, 'is_seller', 0)
    df['is_seller'] = df['initiator'].apply(lambda x: 1 if x == 'S' else 0)
    df = df.drop('initiator', axis=1)

    # Encode transaction types: T=0, Q=1
    for i in range(1, 51):
        col_name = f'transtype{i}'
        new_col_name = f'transtype{i}_is_Q'

        idx = df.columns.get_loc(col_name)
        df.insert(idx + 1, new_col_name, 0)
        df[new_col_name] = df[col_name].apply(lambda x: 1 if x == 'Q' else 0)
        df = df.drop(col_name, axis=1)

    return df


def split_train_test(df: pd.DataFrame, test_size: float = 0.2):
    """
    Split data into train and test sets
    """
    from sklearn.model_selection import train_test_split

    print(f"Splitting data: {int((1-test_size)*100)}% train, {int(test_size*100)}% test")

    # Stratify by security_id to maintain balance
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df['security_id'],
        random_state=42
    )

    return train_df, test_df


def create_prediction_template(test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Create prediction template by zeroing out target columns (events 52-100)
    """
    pred_df = test_df.copy()

    # Zero out targets (bid52-100, ask52-100)
    for i in range(52, 101):
        for col in pred_df.columns:
            if col.endswith(str(i)) and (col.startswith('bid') or col.startswith('ask')):
                pred_df[col] = 0.0

    return pred_df


def main():
    """Generate and save synthetic data"""

    print("\n" + "="*60)
    print("GENERATING SYNTHETIC DATA FOR TESTING")
    print("="*60 + "\n")

    # Create directories if they don't exist
    data_path = Path("data")
    data_path.mkdir(exist_ok=True)

    # Generate data
    n_samples = 5000  # Smaller dataset for faster testing
    df = generate_liquidity_shock_data(n_samples=n_samples, n_securities=3)

    print(f"\n✓ Generated data shape: {df.shape}")
    print(f"  Columns: {df.shape[1]}")
    print(f"  Securities: {df['security_id'].unique()}")

    # Encode categorical variables
    df_encoded = encode_data(df)

    # Split train/test
    train_df, test_df = split_train_test(df_encoded, test_size=0.2)

    # Create prediction template
    pred_df = create_prediction_template(test_df)

    # Save files
    train_path = data_path / "encoded_train_data.csv"
    test_path = data_path / "encoded_test_data.csv"
    pred_path = data_path / "encoded_prediction_data.csv"

    print("\nSaving files...")
    train_df.to_csv(train_path, index=False)
    print(f"✓ Train data: {train_path} ({len(train_df)} rows)")

    test_df.to_csv(test_path, index=False)
    print(f"✓ Test data: {test_path} ({len(test_df)} rows)")

    pred_df.to_csv(pred_path, index=False)
    print(f"✓ Prediction template: {pred_path} ({len(pred_df)} rows)")

    print("\n" + "="*60)
    print("DATA GENERATION COMPLETE")
    print("="*60)
    print("\nYou can now run: python advanced_models.py")
    print()


if __name__ == "__main__":
    main()
