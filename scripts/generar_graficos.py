"""Genera visualizaciones a partir de las salidas de main.py para el informe.

Uso:
    python scripts/generar_graficos.py

Requiere que ya se haya ejecutado `python main.py` (o al menos las
combinaciones que se quieran graficar) y que existan los archivos en
`outputs/tables/` y `outputs/confusion_matrices/`.

Genera en `outputs/figures/`:
    - f1_macro_por_objetivo.png   (equivalente a la diapositiva 20)
    - icn_por_objetivo.png
    - grid_vs_random.png
    - matriz_confusion_<experimento>_<objetivo>_<modelo>.png  (una por cada
      matriz de confusión encontrada en outputs/confusion_matrices/)
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
TABLES_DIR = BASE_DIR / "outputs" / "tables"
CONFUSION_DIR = BASE_DIR / "outputs" / "confusion_matrices"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

MODEL_ORDER = ["Bagging", "AdaBoost", "Stacking", "Gradient Boosting"]
TARGET_ORDER = ["GDS", "GDS_R1", "GDS_R2", "GDS_R3", "GDS_R4", "GDS_R5"]


def cargar_resumen() -> pd.DataFrame:
    df = pd.read_csv(TABLES_DIR / "resumen_resultados.csv")
    df["target"] = pd.Categorical(df["target"], categories=TARGET_ORDER, ordered=True)
    df["model_name"] = pd.Categorical(df["model_name"], categories=MODEL_ORDER, ordered=True)
    return df


def graficar_f1_macro(df: pd.DataFrame) -> None:
    """Para cada modelo y objetivo, toma el mejor F1 macro entre grid y random."""
    mejor = df.loc[df.groupby(["target", "model_name"], observed=True)["f1_macro_mean"].idxmax()]
    mejor = mejor.sort_values(["target", "model_name"])

    plt.figure(figsize=(9, 5))
    sns.lineplot(
        data=mejor,
        x="target",
        y="f1_macro_mean",
        hue="model_name",
        marker="o",
        hue_order=MODEL_ORDER,
    )
    plt.title("F1 macro por objetivo (mejor entre grid_all y random_all)")
    plt.xlabel("Objetivo")
    plt.ylabel("F1 macro promedio")
    plt.legend(title="Modelo")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "f1_macro_por_objetivo.png", dpi=150)
    plt.close()


def graficar_icn(df: pd.DataFrame) -> None:
    mejor = df.loc[df.groupby(["target", "model_name"], observed=True)["icn"].idxmax()]
    mejor = mejor.sort_values(["target", "model_name"])

    plt.figure(figsize=(9, 5))
    sns.barplot(
        data=mejor,
        x="target",
        y="icn",
        hue="model_name",
        hue_order=MODEL_ORDER,
    )
    plt.title("Mejor ICN por objetivo y modelo")
    plt.xlabel("Objetivo")
    plt.ylabel("ICN")
    plt.legend(title="Modelo", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "icn_por_objetivo.png", dpi=150)
    plt.close()


def graficar_grid_vs_random(df: pd.DataFrame) -> None:
    prom = (
        df.groupby(["model_name", "search_type"], observed=True)["f1_macro_mean"]
        .mean()
        .reset_index()
    )
    plt.figure(figsize=(7, 5))
    sns.barplot(data=prom, x="model_name", y="f1_macro_mean", hue="search_type", order=MODEL_ORDER)
    plt.title("F1 macro promedio (todos los objetivos): GridSearchCV vs RandomizedSearchCV")
    plt.xlabel("Modelo")
    plt.ylabel("F1 macro promedio")
    plt.legend(title="Búsqueda")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "grid_vs_random.png", dpi=150)
    plt.close()


def graficar_matrices_confusion() -> None:
    if not CONFUSION_DIR.exists():
        return
    for csv_path in sorted(CONFUSION_DIR.glob("matriz_confusion_*.csv")):
        matriz = pd.read_csv(csv_path, index_col=0)
        nombre = csv_path.stem.replace("matriz_confusion_", "")

        plt.figure(figsize=(5, 4))
        sns.heatmap(matriz, annot=True, fmt="d", cmap="Blues", cbar=False)
        plt.title(f"Matriz de confusión\n{nombre}")
        plt.xlabel("Predicho")
        plt.ylabel("Real")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"matriz_confusion_{nombre}.png", dpi=150)
        plt.close()


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = cargar_resumen()
    graficar_f1_macro(df)
    graficar_icn(df)
    graficar_grid_vs_random(df)
    graficar_matrices_confusion()
    print(f"Gráficos guardados en: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
