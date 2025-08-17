
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

def load_csv(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def train_val_split(X, y, test_size: float = 0.2, random_state: int = 42) -> Tuple:
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
