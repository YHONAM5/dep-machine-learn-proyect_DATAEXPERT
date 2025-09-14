"""
Punto de entrada del proyecto.
"""
from __future__ import annotations
import argparse
import logging
import numpy as np
import pandas as pd

from src.utils.io import setup_logging, project_path
from src.data.load_data import load_and_build_dataset, load_processed_csv
from src.math.linear_algebra import dot_product, vector_norm, solve_linear_system
from src.math.statistics import (
    mean_manual, median_manual, variance_manual, std_manual,
    zscore_outliers, iqr_outliers
)
from src.models.train import train_model
from src.models.evaluate import evaluate_classifier
from src.visualization.plots import histogram, scatter

def run_full() -> None:
    # Logs
    setup_logging()
    logging.info("== Flujo FULL iniciado ==")

    # 1) Carga/Construcción de dataset
    df = load_and_build_dataset()

    # 2) Exploración básica
    print("HEAD:\n", df.head().to_string())
    print("\nDESCRIBE:\n", df.describe().to_string())
    print("\nINFO:")
    print(df.info())

    # 3) Gráficos
    histogram(df, df.select_dtypes(include='number').columns[0], "outputs/figures/hist_numcol.png")
    scatter(df, df.columns[0], df.columns[1], "outputs/figures/scatter.png")

    # 4) Estadística básica
    col = df.select_dtypes(include='number').columns[0]
    data = df[col].dropna().values
    print(f"Media manual vs numpy: {mean_manual(data):.4f} vs {np.mean(data):.4f}")
    print(f"Mediana manual vs numpy: {median_manual(data):.4f} vs {np.median(data):.4f}")
    print(f"Varianza manual vs numpy: {variance_manual(data):.4f} vs {np.var(data):.4f}")
    print(f"Desv.std manual vs numpy: {std_manual(data):.4f} vs {np.std(data):.4f}")

    # 5) Outliers
    z_out = zscore_outliers(df[col].dropna())
    iqr_out = iqr_outliers(df[col].dropna())
    print(f"Outliers (Z-score): {len(z_out)} filas")
    print(f"Outliers (IQR): {len(iqr_out)} filas")

    # 6) Álgebra lineal
    a = np.array([1, 2, 3])
    b = np.array([4, 5, 6])
    print("Producto punto:", dot_product(a, b))
    print("Norma de a:", vector_norm(a))
    A = np.array([[3, 2], [1, 2]], dtype=float)
    bb = np.array([5, 5], dtype=float)
    print("Solución sistema lineal Ax=b:", solve_linear_system(A, bb))

    # 7) ML: entrenamiento y evaluación
    from src.data.load_data import DataPaths
    df = pd.read_csv(project_path("data/processed/breast_cancer_enriched.csv"))
    pipe, (X_test, y_test) = train_model(df)
    y_pred = pipe.predict(X_test)
    metrics = evaluate_classifier(y_test, y_pred)

    print("\n== Métricas de Clasificación ==")
    for k, v in metrics.items():
        if k != "confusion_matrix" and k != "classification_report":
            print(f"{k}: {v}")
    print("\nMatriz de confusión:", metrics["confusion_matrix"])
    print("\nReporte de clasificación:\n", metrics["classification_report"])

    logging.info("== Flujo FULL completado ==")

def run_build_dataset() -> None:
    setup_logging()
    load_and_build_dataset()

def main():
    parser = argparse.ArgumentParser(description="Trabajo Final – DataExpert")
    parser.add_argument("--task", type=str, default="full",
                        choices=["full", "build_dataset"],
                        help="Tarea a ejecutar")
    args = parser.parse_args()

    if args.task == "full":
        run_full()
    elif args.task == "build_dataset":
        run_build_dataset()

if __name__ == "__main__":
    main()
