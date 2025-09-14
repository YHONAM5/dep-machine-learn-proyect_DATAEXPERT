"""
Operaciones de Álgebra Lineal con NumPy.
"""
from __future__ import annotations
import numpy as np

def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError("Los vectores deben tener la misma forma para el producto punto.")
    return float(np.dot(a, b))

def vector_norm(a: np.ndarray, ord: int | float = 2) -> float:
    a = np.asarray(a, dtype=float)
    return float(np.linalg.norm(a, ord=ord))

def solve_linear_system(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if A.shape[0] != A.shape[1]:
        raise ValueError("A debe ser cuadrada.")
    if A.shape[0] != b.shape[0]:
        raise ValueError("Dimensiones incompatibles entre A y b.")
    return np.linalg.solve(A, b)
