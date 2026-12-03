from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import analise as an

RAIZ = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def bruto():
    return an.carregar_dados(RAIZ / an.CAMINHO_DADOS)


@pytest.fixture(scope="module")
def dados(bruto):
    return an.preparar_dados(bruto)


@pytest.fixture(scope="module")
def testes(dados):
    return an.executar_testes(dados).set_index("id")


@pytest.fixture(scope="module")
def regressao(dados):
    return an.ajustar_regressao(dados)


def test_esquema_valido(bruto):
    validacao = an.validar_esquema(bruto)
    assert validacao["ok"].all(), validacao[~validacao["ok"]]
    assert bruto.shape == (8000, 12)


def test_variaveis_criadas(dados):
    assert np.allclose(dados["min_por_musica"], dados["listening_time"] / dados["songs_played_per_day"])
    assert dados["faixa_etaria"].notna().all()
    assert set(dados["faixa_etaria"].astype(str)) == set(an.ROTULOS_FAIXAS)
    assert (dados["plano_pago"] == (dados["subscription_type"] != "Free")).all()
    assert set(dados["status"]) == set(an.STATUS.values())


def test_coerencia_min_por_musica(bruto):
    tabela = an.coerencia_min_por_musica(bruto).set_index("minutos por música")
    assert tabela["usuários"].sum() == len(bruto)
    assert tabela["% dos usuários"].sum() == pytest.approx(100)
    assert tabela.loc["2 a 6 min (duração típica)", "usuários"] == 3449
    assert tabela.loc["menos de 1 min (implausível)", "usuários"] == 1118
    assert tabela.loc["mais de 10 min (implausível)", "usuários"] == 1180
    assert "min_por_musica" not in an.COLUNAS_NUMERICAS


def test_plano_determina_offline_e_anuncios(bruto):
    gratuito = bruto["subscription_type"] == "Free"
    assert (bruto.loc[gratuito, "offline_listening"] == 0).all()
    assert (bruto.loc[~gratuito, "offline_listening"] == 1).all()
    assert (bruto.loc[~gratuito, "ads_listened_per_week"] == 0).all()


def test_taxa_geral_com_ic(dados):
    taxa = an.taxa_com_ic(dados["is_churned"])
    assert taxa["eventos"] == 2071
    assert taxa["ic_inf"] < taxa["taxa"] < taxa["ic_sup"]
    assert taxa["taxa"] == pytest.approx(0.258875)


def test_welch_igual_ao_scipy(dados, testes):
    cancelados = dados.loc[dados["is_churned"] == 1, "listening_time"]
    ativos = dados.loc[dados["is_churned"] == 0, "listening_time"]
    referencia = stats.ttest_ind(cancelados, ativos, equal_var=False)
    intervalo = referencia.confidence_interval(0.95)
    h1 = testes.loc["H1"]
    assert h1["estatística"] == pytest.approx(referencia.statistic)
    assert h1["gl"] == pytest.approx(referencia.df)
    assert h1["p"] == pytest.approx(referencia.pvalue)
    assert h1["IC95 inf"] == pytest.approx(intervalo.low)
    assert h1["IC95 sup"] == pytest.approx(intervalo.high)


def test_qui_quadrado_igual_ao_scipy(dados, testes):
    tabela = pd.crosstab(dados["subscription_type"], dados["is_churned"])
    qui2, p, gl, _ = stats.chi2_contingency(tabela, correction=False)
    h3 = testes.loc["H3"]
    assert h3["estatística"] == pytest.approx(qui2)
    assert h3["gl"] == gl
    assert h3["p"] == pytest.approx(p)


def test_holm_nunca_menor_que_p(testes):
    calculados = testes[testes["situação"] == "calculado"]
    assert (calculados["p Holm"] >= calculados["p"] - 1e-12).all()
    assert (calculados["p Holm"] <= 1).all()


def test_decisoes_na_amostra_completa(testes):
    assert (testes["decisão (α = 0,05, Holm)"] == "não rejeita H0").all()


def test_recorte_vazio_nao_quebra(dados):
    resultado = an.executar_testes(dados.iloc[0:0])
    assert len(resultado) == len(an.HIPOTESES)
    assert (resultado["situação"] != "calculado").all()


def test_recorte_de_um_grupo(dados):
    resultado = an.executar_testes(dados[dados["status"] == "Cancelado"]).set_index("id")
    assert resultado.loc["H1", "situação"].startswith("n insuficiente")
    assert resultado.loc["H3", "situação"] == "menos de duas categorias no recorte"
    assert resultado.loc["H4", "situação"] == "sem variação no cancelamento"
    assert (resultado["decisão (α = 0,05, Holm)"] != "não rejeita H0").all()


def test_decisao_so_com_p_calculado(dados):
    for status in an.STATUS.values():
        resultado = an.executar_testes(dados[dados["status"] == status])
        sem_p = resultado["p"].isna()
        assert (resultado.loc[sem_p, "decisão (α = 0,05, Holm)"] == resultado.loc[sem_p, "situação"]).all()


def test_proporcoes_recorte_vazio(dados):
    assert an.proporcoes_por_grupo(dados.iloc[0:0], "subscription_type").empty


def test_regressao_reprodutivel(dados, regressao):
    repetida = an.ajustar_regressao(dados)
    pd.testing.assert_frame_equal(regressao.metricas, repetida.metricas)
    assert regressao.resumo["n treino"] == 6400
    assert regressao.resumo["n teste"] == 1600
    modelo = regressao.metricas.set_index("modelo")
    assert modelo.loc["Regressão linear (OLS)", "RMSE"] == pytest.approx(84.478157, abs=1e-4)
    assert modelo.loc["Referência: média do treino", "RMSE"] == pytest.approx(84.383793, abs=1e-4)


def test_regressao_sem_vazamento(regressao):
    termos = set(regressao.coeficientes["termo"])
    assert not {"is_churned", "offline_listening", "ads_listened_per_week", "min_por_musica"} & termos
    assert regressao.categorias["subscription_type"][0] == "Free"
    assert regressao.categorias["device_type"][0] == "Desktop"


def test_previsao_ordenada(regressao):
    previsao = an.prever(regressao, an.usuario_exemplo()).iloc[0]
    centro = previsao["previsto (min/dia)"]
    assert centro == pytest.approx(151.5579, abs=1e-3)
    assert previsao["IC95 da média inf"] < centro < previsao["IC95 da média sup"]
    assert previsao["intervalo de predição inf"] < centro < previsao["intervalo de predição sup"]
    assert previsao["intervalo empírico inf"] < centro < previsao["intervalo empírico sup"]
