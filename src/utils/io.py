"""
Utilidades de entrada/salida.
"""
from __future__ import annotations
from pathlib import Path
from typing import Union
import logging

PathLike = Union[str, Path]

def ensure_dir(path: PathLike) -> Path:
    """Crea el directorio si no existe.
    
    Parameters
    ----------
    path : str | Path
        Ruta de carpeta a crear/verificar.
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def project_path(*parts: str) -> Path:
    """Devuelve ruta absoluta relativa al proyecto."""
    return Path(__file__).resolve().parents[2].joinpath(*parts)

def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
