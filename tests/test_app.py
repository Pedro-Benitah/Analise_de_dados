from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[1]
AVISO_VAZIO = "Nenhuma linha corresponde aos filtros selecionados."


@pytest.fixture(autouse=True)
def diretorio_do_projeto(monkeypatch):
    monkeypatch.chdir(RAIZ)


def executar(filtros=None):
    app = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=180)
    app.run()
    for campo in app.sidebar.multiselect:
        if filtros and campo.label in filtros:
            campo.set_value(filtros[campo.label])
    app.run()
    assert not app.exception, [e.value for e in app.exception]
    return app


def metricas(app):
    return {m.label: m.value for m in app.metric}


def legenda_amostra(app):
    return next(c.value for c in app.caption if c.value.startswith("Amostra: "))


def tabela_testes(app):
    for tabela in app.dataframe:
        valor = tabela.value
        if hasattr(valor, "data"):
            valor = valor.data
        if "decisão (α = 0,05, Holm)" in valor.columns:
            return valor
    raise AssertionError("tabela de testes ausente")


def test_painel_completo():
    app = executar()
    valores = metricas(app)
    assert valores["Usuários"] == "8.000"
    assert valores["Cancelamento"] == "25,9%"
    assert valores["Escuta média (min/dia)"] == "154,1"
    assert legenda_amostra(app) == "Amostra: completa (n = 8.000)"
    assert AVISO_VAZIO not in [w.value for w in app.warning]
    assert len(tabela_testes(app)) == 7


def test_filtro_plano_free():
    app = executar({"Plano": ["Free"]})
    valores = metricas(app)
    assert valores["Usuários"] == "2.018"
    assert valores["Cancelamento"] == "24,9%"
    assert legenda_amostra(app) == "Amostra: recorte dos filtros (n = 2.018 de 8.000)"


def test_recorte_vazio():
    app = executar(
        {
            "País": ["PK"],
            "Plano": ["Family"],
            "Dispositivo": ["Web"],
            "Gênero": ["Other"],
            "Faixa etária": ["16-24"],
            "Status": ["Cancelado"],
        }
    )
    assert legenda_amostra(app) == "Amostra: recorte dos filtros (n = 0 de 8.000)"
    assert AVISO_VAZIO in [w.value for w in app.warning]
    assert "Previsão do modelo" in metricas(app)


def test_recorte_pequeno():
    app = executar({"País": ["PK"], "Plano": ["Free"], "Dispositivo": ["Web"]})
    decisoes = tabela_testes(app)["decisão (α = 0,05, Holm)"]
    assert decisoes.str.startswith("n insuficiente").any()
    assert not (decisoes == "não rejeita H0").any()
