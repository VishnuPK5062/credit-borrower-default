
from __future__ import annotations
from typing import List, Tuple
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from .utils import is_categorical

def split_feature_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    cat_cols, num_cols = [], []
    for c in df.columns:
        if is_categorical(df[c]):
            cat_cols.append(c)
        else:
            num_cols.append(c)
    return num_cols, cat_cols

def build_preprocessor(df: pd.DataFrame) -> ColumnTransformer:
    num_cols, cat_cols = split_feature_types(df)

    numeric_pipeline = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
    ]

    categorical_pipeline = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ]

    transformers = []
    if num_cols:
        from sklearn.pipeline import Pipeline
        transformers.append(("num", Pipeline(numeric_pipeline), num_cols))
    if cat_cols:
        from sklearn.pipeline import Pipeline
        transformers.append(("cat", Pipeline(categorical_pipeline), cat_cols))

    if not transformers:
        raise ValueError("No features detected after type split. Please check your dataset.")

    return ColumnTransformer(transformers=transformers, remainder="drop")
