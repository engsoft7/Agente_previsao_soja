import pandas as pd
import pytest

from previsao_soja.core import (
    coletar,
    dados_exemplo,
    formatar_relatorio,
    prever,
)


def test_coletar_municipio_e_safra():
    df = dados_exemplo()
    s = coletar(df, "Santarem", 2024)
    assert len(s) == 1
    assert s.iloc[0]["ano_safra"] == 2024
    assert s.iloc[0]["municipio"] == "Santarem"


def test_coletar_fallback_ultimos_dois():
    df = dados_exemplo()
    s = coletar(df, "Paragominas", 1999)  # safra inexistente
    assert len(s) == 2
    assert set(s["municipio"]) == {"Paragominas"}


def test_coletar_municipio_inexistente_vazio():
    df = dados_exemplo()
    s = coletar(df, "Belem", 2024)
    assert s.empty


def test_prever_retorna_valor_plausivel():
    df = dados_exemplo()
    sub = coletar(df, "Santarem", 2024)
    # com uma linha só o modelo ajusta exatamente o valor observado
    pred = prever(df[df["municipio"] == "Santarem"])
    assert isinstance(pred, float)
    assert 2.0 <= pred <= 4.5


def test_prever_sem_dados_erro():
    with pytest.raises(ValueError):
        prever(pd.DataFrame(columns=["chuva_media", "temp_media", "produtividade_soja"]))


def test_formatar_relatorio():
    txt = formatar_relatorio("Santarem", 2024, 3.14159)
    assert "Santarem/2024" in txt
    assert "3.14 sc/ha" in txt
