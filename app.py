import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analise as an

st.set_page_config(page_title="Spotify Churn Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def obter_dados(caminho):
    bruto = an.carregar_dados(caminho)
    return bruto, an.preparar_dados(bruto)


@st.cache_resource(show_spinner=False)
def obter_regressao(caminho):
    _, dados = obter_dados(caminho)
    return an.ajustar_regressao(dados)


def formatar_p(valor):
    if pd.isna(valor):
        return "-"
    return "< 0,001" if valor < 0.001 else f"{valor:.3f}"


def selo_amostra(n_recorte, n_total):
    if n_recorte == n_total:
        st.caption(f"Amostra: completa (n = {n_total:,})".replace(",", "."))
    else:
        st.caption(f"Amostra: recorte dos filtros (n = {n_recorte:,} de {n_total:,})".replace(",", "."))


st.title("Spotify Churn Dashboard")

if not os.path.exists(an.CAMINHO_DADOS):
    st.error(f"Arquivo '{an.CAMINHO_DADOS}' não encontrado no diretório de execução.")
    st.stop()

bruto, dados = obter_dados(an.CAMINHO_DADOS)
regressao = obter_regressao(an.CAMINHO_DADOS)

st.sidebar.header("Filtros")
filtros = {
    "country": st.sidebar.multiselect("País", sorted(dados["country"].unique()), placeholder="Todas"),
    "subscription_type": st.sidebar.multiselect("Plano", sorted(dados["subscription_type"].unique()), placeholder="Todas"),
    "device_type": st.sidebar.multiselect("Dispositivo", sorted(dados["device_type"].unique()), placeholder="Todas"),
    "gender": st.sidebar.multiselect("Gênero", sorted(dados["gender"].unique()), placeholder="Todas"),
    "faixa_etaria": st.sidebar.multiselect("Faixa etária", an.ROTULOS_FAIXAS, placeholder="Todas"),
    "status": st.sidebar.multiselect("Status", list(an.STATUS.values()), placeholder="Todas"),
}
recorte = dados.copy()
for coluna, valores in filtros.items():
    if valores:
        recorte = recorte[recorte[coluna].astype(str).isin(valores)]
st.sidebar.caption("Sem seleção em um filtro = todas as categorias.")

n_total = len(dados)
n_recorte = len(recorte)

aba_geral, aba_comparacoes, aba_testes, aba_regressao, aba_dados = st.tabs(
    ["Visão geral", "Comparações", "Testes de hipótese", "Regressão e previsão", "Qualidade e fonte dos dados"]
)

with aba_geral:
    selo_amostra(n_recorte, n_total)
    if n_recorte == 0:
        st.warning("Nenhuma linha corresponde aos filtros selecionados.")
    else:
        taxa = an.taxa_com_ic(recorte["is_churned"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Usuários no recorte", f"{n_recorte:,}".replace(",", "."))
        k2.metric("Taxa de cancelamento", f"{taxa['taxa']:.1%}")
        k2.caption(f"IC95% (Wilson): {taxa['ic_inf']:.1%} a {taxa['ic_sup']:.1%}")
        k3.metric("Tempo médio de escuta", f"{recorte['listening_time'].mean():.1f} min/dia")
        k4.metric("Taxa média de pulos", f"{recorte['skip_rate'].mean():.1%}")

        variavel = st.selectbox(
            "Variável numérica",
            an.COLUNAS_NUMERICAS,
            format_func=lambda c: an.ROTULOS[c],
            key="var_hist",
        )
        figura = px.histogram(
            recorte,
            x=variavel,
            color="status",
            barmode="overlay",
            histnorm="percent",
            nbins=30,
            opacity=0.6,
            labels={variavel: an.ROTULOS[variavel], "status": "Status"},
            title=f"Distribuição de {an.ROTULOS[variavel]} por status",
        )
        figura.update_yaxes(title="% do grupo")
        st.plotly_chart(figura, width="stretch")
        st.dataframe(an.resumo_por_status(recorte, variavel), hide_index=True, width="stretch")

with aba_comparacoes:
    selo_amostra(n_recorte, n_total)
    if n_recorte == 0:
        st.warning("Nenhuma linha corresponde aos filtros selecionados.")
    else:
        agrupadores = ["subscription_type", "device_type", "country", "gender", "faixa_etaria", "offline_listening"]
        grupo = st.selectbox("Agrupar por", agrupadores, format_func=lambda c: an.ROTULOS[c])
        taxas = an.proporcoes_por_grupo(recorte, grupo)
        taxas[grupo] = taxas[grupo].astype(str)
        figura = go.Figure(
            go.Bar(
                x=taxas[grupo],
                y=taxas["taxa"],
                error_y=dict(
                    type="data",
                    symmetric=False,
                    array=taxas["ic_sup"] - taxas["taxa"],
                    arrayminus=taxas["taxa"] - taxas["ic_inf"],
                ),
                text=taxas["n"].map(lambda n: f"n = {n}"),
                textposition="inside",
            )
        )
        figura.add_hline(
            y=recorte["is_churned"].mean(),
            line_dash="dash",
            annotation_text="taxa do recorte",
            annotation_position="top left",
        )
        figura.update_layout(
            title=f"Taxa de cancelamento por {an.ROTULOS[grupo]} (barras de erro: IC95% de Wilson)",
            xaxis_title=an.ROTULOS[grupo],
            yaxis_title="Taxa de cancelamento",
            yaxis_tickformat=".0%",
        )
        st.plotly_chart(figura, width="stretch")
        pequenos = taxas[taxas["n"] < an.N_MINIMO]
        if not pequenos.empty:
            st.caption(f"Grupos com n < {an.N_MINIMO}: " + ", ".join(pequenos[grupo]))
        st.dataframe(
            taxas.rename(columns={"n": "usuários", "eventos": "cancelados", "taxa": "taxa", "ic_inf": "IC95 inf", "ic_sup": "IC95 sup"}),
            hide_index=True,
            width="stretch",
        )

        variavel_box = st.selectbox(
            "Variável numérica por status",
            an.COLUNAS_NUMERICAS,
            format_func=lambda c: an.ROTULOS[c],
            key="var_box",
        )
        figura_box = px.box(
            recorte,
            x="status",
            y=variavel_box,
            color="status",
            points="suspectedoutliers",
            labels={variavel_box: an.ROTULOS[variavel_box], "status": "Status"},
            title=f"{an.ROTULOS[variavel_box]} por status",
        )
        st.plotly_chart(figura_box, width="stretch")

with aba_testes:
    selo_amostra(n_recorte, n_total)
    st.caption(
        f"α = {an.ALFA:.2f}. Correção de Holm aplicada separadamente às famílias confirmatória (H) e exploratória (E). "
        f"Testes exigem n ≥ {an.N_MINIMO} por grupo e frequências esperadas ≥ 5."
    )
    st.dataframe(an.HIPOTESES, hide_index=True, width="stretch")
    if n_recorte == 0:
        st.warning("Nenhuma linha corresponde aos filtros selecionados.")
    else:
        testes = an.executar_testes(recorte)
        exibicao = testes[
            [
                "id",
                "teste",
                "estatística",
                "gl",
                "p",
                "p Holm",
                "efeito",
                "valor do efeito",
                "estimativa",
                "valor da estimativa",
                "IC95 inf",
                "IC95 sup",
                "n",
                "p Mann-Whitney",
                "decisão (α = 0,05, Holm)",
            ]
        ].copy()
        for coluna in ["p", "p Holm", "p Mann-Whitney"]:
            exibicao[coluna] = exibicao[coluna].map(formatar_p)
        st.dataframe(
            exibicao,
            hide_index=True,
            width="stretch",
            column_config={
                "estatística": st.column_config.NumberColumn(format="%.3f"),
                "gl": st.column_config.NumberColumn(format="%.1f"),
                "valor do efeito": st.column_config.NumberColumn(format="%.3f"),
                "valor da estimativa": st.column_config.NumberColumn(format="%.4f"),
                "IC95 inf": st.column_config.NumberColumn(format="%.4f"),
                "IC95 sup": st.column_config.NumberColumn(format="%.4f"),
            },
        )
        medias = testes[(testes["efeito"] == "g de Hedges") & (testes["situação"] == "calculado")]
        if not medias.empty:
            figura = go.Figure(
                go.Scatter(
                    x=medias["valor do efeito"],
                    y=medias["id"],
                    mode="markers",
                    marker=dict(size=10),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=medias["efeito IC sup"] - medias["valor do efeito"],
                        arrayminus=medias["valor do efeito"] - medias["efeito IC inf"],
                    ),
                )
            )
            figura.add_vline(x=0, line_dash="dash")
            for limite in (-0.2, 0.2):
                figura.add_vline(x=limite, line_dash="dot", line_color="gray")
            figura.update_layout(
                title="g de Hedges com IC95% (linhas pontilhadas: ±0,2)",
                xaxis_title="g de Hedges (cancelados - ativos)",
                yaxis_title="Teste",
                height=320,
            )
            st.plotly_chart(figura, width="stretch")

with aba_regressao:
    resumo = regressao.resumo
    st.caption(
        f"Amostra: completa, independente dos filtros. Desfecho: {an.ROTULOS[an.DESFECHO]}. "
        f"Treino {resumo['n treino']} / teste {resumo['n teste']}, semente {resumo['semente']}. "
        f"Categorias de referência: plano Free, dispositivo Desktop."
    )
    c1, c2 = st.columns([1, 1])
    c1.subheader("Desempenho no teste")
    c1.dataframe(
        regressao.metricas,
        hide_index=True,
        width="stretch",
        column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["R²", "MAE", "RMSE"]},
    )
    c2.subheader("Ajuste no treino")
    c2.dataframe(
        pd.DataFrame(
            {
                "medida": ["R²", "R² ajustado", "F", "gl (modelo, resíduo)", "p do F", "p Breusch-Pagan", "p Jarque-Bera"],
                "valor": [
                    f"{resumo['R² treino']:.4f}",
                    f"{resumo['R² ajustado treino']:.4f}",
                    f"{resumo['F']:.3f}",
                    f"{resumo['gl modelo']:.0f}, {resumo['gl resíduo']:.0f}",
                    formatar_p(resumo["p do F"]),
                    formatar_p(resumo["p Breusch-Pagan"]),
                    formatar_p(resumo["p Jarque-Bera"]),
                ],
            }
        ),
        hide_index=True,
        width="stretch",
    )

    coeficientes = regressao.coeficientes[regressao.coeficientes["termo"] != "const"]
    figura = go.Figure(
        go.Scatter(
            x=coeficientes["coeficiente"],
            y=coeficientes["termo"],
            mode="markers",
            marker=dict(size=10),
            error_x=dict(
                type="data",
                symmetric=False,
                array=coeficientes["IC95 sup"] - coeficientes["coeficiente"],
                arrayminus=coeficientes["coeficiente"] - coeficientes["IC95 inf"],
            ),
        )
    )
    figura.add_vline(x=0, line_dash="dash")
    figura.update_layout(title="Coeficientes com IC95% (min/dia por unidade do preditor)", xaxis_title="Coeficiente", height=420)
    st.plotly_chart(figura, width="stretch")
    with st.expander("Tabela de coeficientes"):
        tabela_coef = regressao.coeficientes.copy()
        tabela_coef["p"] = tabela_coef["p"].map(formatar_p)
        st.dataframe(tabela_coef, hide_index=True, width="stretch")

    r1, r2 = st.columns(2)
    figura_obs = px.scatter(
        regressao.teste,
        x="previsto",
        y="observado",
        opacity=0.4,
        title="Observado x previsto (conjunto de teste)",
        labels={"previsto": "Previsto (min/dia)", "observado": "Observado (min/dia)"},
    )
    limites = [regressao.teste["observado"].min(), regressao.teste["observado"].max()]
    figura_obs.add_trace(go.Scatter(x=limites, y=limites, mode="lines", line=dict(dash="dash"), name="y = x"))
    r1.plotly_chart(figura_obs, width="stretch")
    figura_res = px.scatter(
        regressao.teste,
        x="previsto",
        y="resíduo",
        opacity=0.4,
        title="Resíduos x previsto (conjunto de teste)",
        labels={"previsto": "Previsto (min/dia)", "resíduo": "Resíduo (min/dia)"},
    )
    figura_res.add_hline(y=0, line_dash="dash")
    r2.plotly_chart(figura_res, width="stretch")
    st.plotly_chart(
        px.histogram(
            regressao.teste,
            x="resíduo",
            nbins=40,
            title="Distribuição dos resíduos (conjunto de teste)",
            labels={"resíduo": "Resíduo (min/dia)"},
        ),
        width="stretch",
    )

    st.subheader("Previsão para um novo usuário")
    with st.form("previsao"):
        f1, f2, f3 = st.columns(3)
        musicas = f1.number_input("Músicas por dia", min_value=1, max_value=99, value=50)
        pulos = f2.slider("Taxa de pulos", min_value=0.0, max_value=0.6, value=0.3, step=0.01)
        idade = f3.number_input("Idade", min_value=16, max_value=59, value=30)
        f4, f5 = st.columns(2)
        plano = f4.selectbox("Plano", regressao.categorias["subscription_type"])
        dispositivo = f5.selectbox("Dispositivo", regressao.categorias["device_type"])
        st.form_submit_button("Calcular previsão")
    novo = pd.DataFrame(
        [
            {
                "songs_played_per_day": musicas,
                "skip_rate": pulos,
                "age": idade,
                "subscription_type": plano,
                "device_type": dispositivo,
            }
        ]
    )
    previsao = an.prever(regressao, novo).iloc[0]
    p1, p2, p3 = st.columns(3)
    p1.metric("Previsão do modelo", f"{previsao['previsto (min/dia)']:.1f} min/dia")
    p1.caption(f"IC95% da média: {previsao['IC95 da média inf']:.1f} a {previsao['IC95 da média sup']:.1f}")
    p2.metric("Referência (média do treino)", f"{resumo['média do treino']:.1f} min/dia")
    p3.metric(
        "Intervalo de predição 95% (empírico)",
        f"{max(previsao['intervalo empírico inf'], 0):.0f} a {previsao['intervalo empírico sup']:.0f}",
    )
    p3.caption(
        "Quantis 2,5% e 97,5% dos resíduos do treino somados à previsão. "
        f"Intervalo t (normalidade): {max(previsao['intervalo de predição inf'], 0):.0f} a "
        f"{previsao['intervalo de predição sup']:.0f}. Limites inferiores truncados em 0."
    )

with aba_dados:
    st.markdown(
        """
**Fonte:** [Spotify Analysis Dataset 2025](https://www.kaggle.com/datasets/nabihazahid/spotify-dataset-for-churn-analysis), Kaggle, autoria de nabiha zahid. Licença Apache 2.0.
O autor descreve o conjunto como **gerado sinteticamente**. Não são dados oficiais do Spotify.

**Unidades declaradas na fonte:** `listening_time` em minutos por dia; `songs_played_per_day` em músicas por dia;
`skip_rate` como fração de músicas puladas; `ads_listened_per_week` em anúncios por semana; `is_churned` 0 = ativo, 1 = cancelado.

**Variáveis criadas:** `min_por_musica` = tempo de escuta / músicas por dia; `faixa_etaria`; `plano_pago` (Free = 0).
"""
    )
    st.subheader("Validação do esquema")
    st.dataframe(an.validar_esquema(bruto), hide_index=True, width="stretch")
    st.subheader("Valores extremos (critério de 1,5 IQR)")
    st.dataframe(an.valores_extremos(bruto), hide_index=True, width="stretch")
    st.subheader("Consistência entre plano, escuta offline e anúncios")
    st.dataframe(an.consistencia_plano(bruto), hide_index=True, width="stretch")
    with st.expander("Amostra das linhas do recorte"):
        st.dataframe(recorte.head(50), hide_index=True, width="stretch")
