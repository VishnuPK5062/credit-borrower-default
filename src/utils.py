
from __future__ import annotations
from typing import Tuple, Dict
import numpy as np
import pandas as pd

RANDOM_STATE = 42

def summarize_target(y: pd.Series) -> Dict[str, float]:
    y = pd.Series(y).astype(int)
    p = y.mean()
    return {
        "n": int(y.shape[0]),
        "positives": int(y.sum()),
        "negatives": int((1 - y).sum()),
        "positive_rate": float(p),
    }

def is_categorical(s: pd.Series) -> bool:
    return s.dtype.name in ["object", "category", "string"] or s.dtype == "bool"
