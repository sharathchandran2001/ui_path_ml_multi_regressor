# app/utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from typing import Tuple

def load_csv_from_text(csv_text: str) -> pd.DataFrame:
    from io import StringIO
    df = pd.read_csv(StringIO(csv_text))
    return df

def apply_label_encoding(df: pd.DataFrame, cols: list):
    encoders = {}
    for c in cols:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c].astype(str))
        encoders[c] = le
    return df, encoders

def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    # Add derived features used in Colab notebook
    df = df.copy()
    df['cpu_per_transaction'] = df['server_cpu_allocation'] / (df['transaction_volume'] + 1)
    df['memory_per_transaction'] = df['server_memory_allocation'] / (df['transaction_volume'] + 1)
    df['cpu_memory_ratio'] = df['server_cpu_allocation'] / (df['server_memory_allocation'] + 1)
    df['complexity_x_volume'] = df['transaction_complexity'] * df['transaction_volume']
    return df

def get_feature_columns(with_features: bool):
    base = ['uipath_agent_id', 'server_cpu_allocation', 'server_memory_allocation',
            'transaction_name', 'transaction_complexity', 'transaction_volume', 'transaction_duration']
    if with_features:
        extras = ['cpu_per_transaction', 'memory_per_transaction', 'cpu_memory_ratio', 'complexity_x_volume']
        return base + extras
    return base
