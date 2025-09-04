
from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split
from .utils import RANDOM_STATE, summarize_target

def load_data(path: str, target: str):
    df = pd.read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {path}")
    y = df[target].astype(int)
    X = df.drop(columns=[target])
    return X, y

def make_splits(X, y, test_size=0.2, val_size=0.2):
    # First split off test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    # Then split train/val
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_ratio, stratify=y_train_val, random_state=RANDOM_STATE
    )
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

def describe_splits(y_train, y_val, y_test):
    return {
        "train": summarize_target(y_train),
        "val": summarize_target(y_val),
        "test": summarize_target(y_test),
    }
