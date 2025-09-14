"""
Funciones estadísticas y detección de outliers.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Tuple

def mean_manual(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(x.sum() / x.size)

def median_manual(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = x.size
    mid = n // 2
    if n % 2 == 0:
        return float((x[mid - 1] + x[mid]) / 2)
    return float(x[mid])

def variance_manual(x: np.ndarray, ddof: int = 0) -> float:
    x = np.asarray(x, dtype=float)
    mu = mean_manual(x)
    return float(((x - mu) ** 2).sum() / (x.size - ddof))

def std_manual(x: np.ndarray, ddof: int = 0) -> float:
    return float(np.sqrt(variance_manual(x, ddof=ddof)))

def zscore_outliers(s: pd.Series, threshold: float = 3.0) -> pd.Index:
    z = (s - s.mean()) / s.std(ddof=0)
    return s.index[np.abs(z) > threshold]

def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Index:
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return s.index[(s < lower) | (s > upper)]
