# DataExpert – Trabajo Final (Fundamentos y Algoritmia para IA)

Este proyecto (`trabajo final`) implementa una **arquitectura modular en Python** para resolver el caso práctico del trabajo final:
- Carga y exploración de datos con `pandas`.
- Preprocesamiento (valores nulos, normalización, codificación).
- Entrenamiento de un modelo de clasificación y su evaluación con `scikit-learn`.
- Fundamentos matemáticos: **álgebra lineal** (producto punto, norma, sistemas lineales).
- Estadística descriptiva (media, mediana), **varianza** y **desviación estándar** (manual y con NumPy).
- Detección de **outliers** con **Z‑score** e **IQR**.
- Gráficos: histogramas y dispersión con **Matplotlib** y **Seaborn**.
- Pruebas unitarias básicas (pytest).

> **Dataset**: Se usa el dataset público `breast_cancer` de `scikit-learn` y se enriquece con una columna categórica sintética para demostrar **OneHotEncoder**.

## Estructura

```
dataexpert_final_project/
├── data/
│   ├── processed/         # CSV con dataset enriquecido
│   └── raw/               # (opcional) datos externos/sintéticos
├── outputs/
│   ├── figures/           # PNGs de gráficos
│   └── models/            # Modelos serializados .joblib
├── src/
│   ├── data/load_data.py
│   ├── features/preprocess.py
│   ├── math/linear_algebra.py
│   ├── math/statistics.py
│   ├── models/train.py
│   ├── models/evaluate.py
│   ├── visualization/plots.py
│   └── utils/io.py
├── tests/
│   ├── test_linear_algebra.py
│   └── test_statistics.py
├── main.py
├── requirements.txt
└── pyproject.toml
```

## Cómo ejecutar

1) Crear entorno y dependencias:
```bash
    python -m venv ProFinal
```
2) Activar entorno:
> a) En linux/mac:
> ```bash 
> source ProFinal/bin/activate
> ```
> b) En Windows PowerSell:
> ```bash
> .\ProFinal\Scripts\Activate
> ```
> c) En Windows GitBash:
> ```bash
> source ProFinal/Scripts/activate
> ```
3) Instalar dependencias:
```bash
  pip install -r requirements.txt
```
4) Ejecutar el flujo completo (genera dataset procesado, gráficos, entrena y evalúa):
```bash
  python main.py --task full
```
3) Ver salidas en `outputs/figures/` y `outputs/models/`.

## Normas y buenas prácticas
- Docstrings tipo **NumPy** y anotaciones de tipos.
- Trazabilidad con logs a consola.
- **Seguridad y calidad**: manejo explícito de rutas, validación de entradas, pruebas unitarias.
