"""
Gráficos de exploración.
"""
from __future__ import annotations
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ..utils.io import ensure_dir, project_path

def histogram(df: pd.DataFrame, col: str, out_path: str) -> str:
    ensure_dir(project_path("outputs/figures"))
    plt.figure()
    df[col].hist(bins=30)
    plt.title(f"Histograma de {col}")
    plt.xlabel(col); plt.ylabel("Frecuencia")
    p = project_path(out_path)
    plt.savefig(p, bbox_inches="tight")
    plt.close()
    return str(p)

def scatter(df: pd.DataFrame, x: str, y: str, out_path: str) -> str:
    ensure_dir(project_path("outputs/figures"))
    plt.figure()
    sns.scatterplot(x=df[x], y=df[y], hue=df.get("target"))
    plt.title(f"Dispersión: {x} vs {y}")
    plt.xlabel(x); plt.ylabel(y)
    p = project_path(out_path)
    plt.savefig(p, bbox_inches="tight")
    plt.close()
    return str(p)
