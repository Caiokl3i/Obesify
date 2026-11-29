"""Limpeza linha a linha do Obesify.

Usada no treino (notebooks/02_modelo.ipynb) e pela API (Entrega 4), sempre
antes de chamar ``pipeline.predict``. Aqui só entram operações que olham uma
linha por vez; nada é aprendido dos dados. Imputação, escala e codificação
ficam dentro do Pipeline salvo em ``models/pipeline.joblib``.
"""

import numpy as np
import pandas as pd

ALVO = "NObeyesdad"

COLUNAS_NUMERICAS = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
COLUNAS_CATEGORICAS = [
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS",
]
COLUNAS_ENTRADA = COLUNAS_NUMERICAS + COLUNAS_CATEGORICAS


def _limpar_texto(valor):
    """Remove espaços nas bordas; string vazia vira ausente."""
    if isinstance(valor, str):
        valor = valor.strip()
        return valor if valor else np.nan
    return valor


def limpar(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa um DataFrame cru (uma ou várias linhas).

    - garante que todas as colunas de entrada existam (as que faltarem viram NaN,
      e o imputador do Pipeline as preenche);
    - remove espaços das colunas de texto;
    - converte as colunas numéricas (texto inválido vira NaN);
    - valores impossíveis viram NaN: idade <= 0 ou > 120, altura/peso <= 0.

    A coluna alvo, se existir, é mantida intacta.
    """
    dados = df.copy()

    for coluna in COLUNAS_ENTRADA:
        if coluna not in dados.columns:
            dados[coluna] = np.nan

    for coluna in COLUNAS_CATEGORICAS:
        dados[coluna] = dados[coluna].astype(object).map(_limpar_texto)

    for coluna in COLUNAS_NUMERICAS:
        dados[coluna] = pd.to_numeric(dados[coluna], errors="coerce").astype(float)

    dados.loc[(dados["Age"] <= 0) | (dados["Age"] > 120), "Age"] = np.nan
    for coluna in ["Height", "Weight"]:
        dados.loc[dados[coluna] <= 0, coluna] = np.nan

    return dados
