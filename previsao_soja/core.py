"""Núcleo testável do sistema de previsão de produtividade da soja.

A lógica de coleta e de modelagem foi extraída do notebook para funções puras,
sem dependência do Google ADK, de modo que possam ser importadas e testadas.
"""

from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LinearRegression

FEATURES = ["chuva_media", "temp_media"]
ALVO = "produtividade_soja"


def dados_exemplo() -> pd.DataFrame:
    """Conjunto de exemplo usado no notebook."""
    return pd.DataFrame(
        {
            "municipio": ["Santarem", "Santarem", "Paragominas", "Paragominas"],
            "ano_safra": [2023, 2024, 2023, 2024],
            "chuva_media": [1500, 1400, 1600, 1700],
            "temp_media": [27, 28, 26, 27],
            "tipo_solo": ["argiloso", "argiloso", "arenoso", "arenoso"],
            "produtividade_soja": [3.2, 3.0, 2.8, 3.1],
        }
    )


def coletar(df: pd.DataFrame, municipio: str, ano_safra: int) -> pd.DataFrame:
    """Filtra o município e a safra; se a safra não existir, usa os 2 últimos
    registros daquele município."""
    subset = df[(df["municipio"] == municipio) & (df["ano_safra"] == ano_safra)]
    if subset.empty:
        subset = df[df["municipio"] == municipio].tail(2)
    return subset


def prever(df: pd.DataFrame) -> float:
    """Treina uma regressão linear (chuva + temperatura) e prevê a última linha."""
    if df.empty:
        raise ValueError("Sem dados para treinar o modelo")
    X = df[FEATURES]
    y = df[ALVO]
    modelo = LinearRegression()
    modelo.fit(X, y)
    return float(modelo.predict(X.iloc[-1:])[0])


def formatar_relatorio(municipio: str, ano_safra: int, pred: float) -> str:
    return f"Produtividade para {municipio}/{ano_safra}: {pred:.2f} sc/ha"
