"""
Carga y generación del dataset.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from ..utils.io import ensure_dir, project_path
import logging

logger = logging.getLogger(__name__)

@dataclass
class DataPaths:
    processed_csv: Path = project_path("data/processed/breast_cancer_enriched.csv")

def load_and_build_dataset(paths: DataPaths = DataPaths()) -> pd.DataFrame:
    """Carga dataset de sklearn, enriquece con variable categórica sintética y guarda CSV.

    Returns
    -------
    pd.DataFrame
        Dataset procesado con columna objetivo `target` y una columna categórica `segment`.
    """
    logger.info("Cargando dataset breast_cancer de scikit-learn...")
    ds = load_breast_cancer(as_frame=True)
    X, y = ds.data, ds.target
    df = X.copy()
    df["target"] = y

    # Columna categórica sintética para demostrar OneHotEncoder
    rng = np.random.default_rng(42)
    segments = np.array(["A", "B", "C"])
    df["segment"] = rng.choice(segments, size=len(df))

    # Introducimos NaNs de forma controlada para demostrar imputación
    mask = rng.random(len(df)) < 0.05  # 5% NaNs en la primera columna
    first_col = df.columns[0]
    df.loc[mask, first_col] = np.nan

    ensure_dir(paths.processed_csv.parent)
    df.to_csv(paths.processed_csv, index=False)
    logger.info("Dataset enriquecido guardado en %s", paths.processed_csv)
    return df

def load_processed_csv(paths: DataPaths = DataPaths()) -> pd.DataFrame:
    """Carga el CSV procesado si existe; en caso contrario, lo crea."""
    p = paths.processed_csv
    if not p.exists():
        return load_and_build_dataset(paths)
    return pd.read_csv(p)
