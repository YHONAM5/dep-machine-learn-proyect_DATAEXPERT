"""
Entrenamiento del modelo.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from joblib import dump
from ..features.preprocess import build_preprocess_pipeline
from ..utils.io import ensure_dir, project_path
import logging

logger = logging.getLogger(__name__)

@dataclass
class TrainConfig:
    test_size: float = 0.2
    random_state: int = 42
    model_out: str = "outputs/models/logreg_breast_cancer.joblib"

def split_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y

def train_model(df: pd.DataFrame, cfg: TrainConfig = TrainConfig()) -> Pipeline:
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state, stratify=y
    )
    preprocessor, _ = build_preprocess_pipeline(df)
    clf = LogisticRegression(max_iter=200, n_jobs=1)

    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    logger.info("Entrenando modelo LogisticRegression...")
    pipe.fit(X_train, y_train)

    ensure_dir(project_path("outputs/models"))
    dump(pipe, project_path(cfg.model_out))
    logger.info("Modelo guardado en %s", cfg.model_out)
    return pipe, (X_test, y_test)
