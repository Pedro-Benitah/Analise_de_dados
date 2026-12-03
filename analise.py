from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import train_test_split
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from statsmodels.stats.stattools import jarque_bera

CAMINHO_DADOS = "spotify_churn_dataset.csv"
ALFA = 0.05
SEMENTE = 42
PROPORCAO_TESTE = 0.2
N_MINIMO = 30

COLUNAS_ESPERADAS = [
    "user_id",
    "gender",
    "age",
    "country",
    "subscription_type",
    "listening_time",
    "songs_played_per_day",
    "skip_rate",
    "device_type",
    "ads_listened_per_week",
    "offline_listening",
    "is_churned",
]

COLUNAS_NUMERICAS = [
    "age",
    "listening_time",
    "songs_played_per_day",
    "skip_rate",
    "ads_listened_per_week",
]

FAIXAS_MIN_POR_MUSICA = [0, 1, 2, 6, 10, np.inf]
ROTULOS_MIN_POR_MUSICA = [
    "menos de 1 min (implausível)",
    "1 a 2 min",
    "2 a 6 min (duração típica)",
    "6 a 10 min",
    "mais de 10 min (implausível)",
]

ROTULOS = {
    "user_id": "ID do usuário",
    "gender": "Gênero",
    "age": "Idade (anos)",
    "country": "País",
    "subscription_type": "Plano",
    "listening_time": "Tempo de escuta (min/dia)",
    "songs_played_per_day": "Músicas por dia",
    "skip_rate": "Taxa de pulos (fração)",
    "device_type": "Dispositivo",
    "ads_listened_per_week": "Anúncios por semana",
    "offline_listening": "Escuta offline (0/1)",
    "is_churned": "Cancelou (0/1)",
    "status": "Status",
    "faixa_etaria": "Faixa etária",
    "plano_pago": "Plano pago (0/1)",
    "min_por_musica": "Minutos por música",
}

STATUS = {0: "Ativo", 1: "Cancelado"}
FAIXAS_IDADE = [15, 24, 34, 44, 59]
ROTULOS_FAIXAS = ["16-24", "25-34", "35-44", "45-59"]

DESFECHO = "listening_time"
PREDITORES_NUMERICOS = ["songs_played_per_day", "skip_rate", "age"]
PREDITORES_CATEGORICOS = {"subscription_type": "Free", "device_type": "Desktop"}


def carregar_dados(caminho=CAMINHO_DADOS):
    return pd.read_csv(caminho)


def validar_esquema(df):
    faltantes = sorted(set(COLUNAS_ESPERADAS) - set(df.columns))
    verificacoes = [
        ("Colunas esperadas presentes", "nenhuma faltante" if not faltantes else ", ".join(faltantes), not faltantes),
        ("Linhas", f"{len(df)}", len(df) > 0),
        ("Valores ausentes", f"{int(df.isna().sum().sum())}", df.isna().sum().sum() == 0),
        ("Linhas duplicadas", f"{int(df.duplicated().sum())}", df.duplicated().sum() == 0),
        (
            "Linhas duplicadas ignorando user_id",
            f"{int(df.drop(columns='user_id').duplicated().sum())}",
            df.drop(columns="user_id").duplicated().sum() == 0,
        ),
        ("user_id único", f"{df['user_id'].nunique()} de {len(df)}", df["user_id"].is_unique),
        ("is_churned em {0, 1}", str(sorted(df["is_churned"].unique().tolist())), set(df["is_churned"].unique()) <= {0, 1}),
        (
            "offline_listening em {0, 1}",
            str(sorted(df["offline_listening"].unique().tolist())),
            set(df["offline_listening"].unique()) <= {0, 1},
        ),
        ("age entre 13 e 100", f"{df['age'].min()} a {df['age'].max()}", df["age"].between(13, 100).all()),
        (
            "listening_time entre 0 e 1440 min",
            f"{df['listening_time'].min()} a {df['listening_time'].max()}",
            df["listening_time"].between(0, 1440).all(),
        ),
        (
            "songs_played_per_day maior que 0",
            f"{df['songs_played_per_day'].min()} a {df['songs_played_per_day'].max()}",
            (df["songs_played_per_day"] > 0).all(),
        ),
        ("skip_rate entre 0 e 1", f"{df['skip_rate'].min()} a {df['skip_rate'].max()}", df["skip_rate"].between(0, 1).all()),
        (
            "ads_listened_per_week maior ou igual a 0",
            f"{df['ads_listened_per_week'].min()} a {df['ads_listened_per_week'].max()}",
            (df["ads_listened_per_week"] >= 0).all(),
        ),
    ]
    return pd.DataFrame(verificacoes, columns=["verificação", "resultado", "ok"])


def valores_extremos(df, colunas=None):
    colunas = colunas or ["age", "listening_time", "songs_played_per_day", "skip_rate", "ads_listened_per_week"]
    linhas = []
    for coluna in colunas:
        serie = df[coluna]
        q1, q3 = serie.quantile([0.25, 0.75])
        iqr = q3 - q1
        inferior, superior = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        fora = int(((serie < inferior) | (serie > superior)).sum())
        linhas.append(
            {
                "variável": coluna,
                "mínimo": serie.min(),
                "Q1": q1,
                "mediana": serie.median(),
                "Q3": q3,
                "máximo": serie.max(),
                "limite inferior (1,5 IQR)": inferior,
                "limite superior (1,5 IQR)": superior,
                "fora dos limites": fora,
            }
        )
    return pd.DataFrame(linhas)


def consistencia_plano(df):
    return (
        df.groupby("subscription_type")
        .agg(
            usuarios=("user_id", "count"),
            offline_min=("offline_listening", "min"),
            offline_max=("offline_listening", "max"),
            anuncios_min=("ads_listened_per_week", "min"),
            anuncios_max=("ads_listened_per_week", "max"),
        )
        .reset_index()
    )


def coerencia_min_por_musica(df):
    minutos = df["listening_time"] / df["songs_played_per_day"]
    faixas = pd.cut(minutos, bins=FAIXAS_MIN_POR_MUSICA, labels=ROTULOS_MIN_POR_MUSICA, right=False)
    tabela = faixas.value_counts(sort=False).rename_axis("minutos por música").reset_index(name="usuários")
    tabela["% dos usuários"] = 100 * tabela["usuários"] / len(df)
    return tabela


def preparar_dados(df):
    dados = df.copy()
    dados["min_por_musica"] = dados["listening_time"] / dados["songs_played_per_day"]
    dados["faixa_etaria"] = pd.cut(dados["age"], bins=FAIXAS_IDADE, labels=ROTULOS_FAIXAS)
    dados["plano_pago"] = (dados["subscription_type"] != "Free").astype(int)
    dados["status"] = dados["is_churned"].map(STATUS)
    return dados


def taxa_com_ic(serie_binaria, alfa=ALFA):
    n = int(serie_binaria.count())
    if n == 0:
        return {"n": 0, "eventos": 0, "taxa": np.nan, "ic_inf": np.nan, "ic_sup": np.nan}
    eventos = int(serie_binaria.sum())
    inf, sup = proportion_confint(eventos, n, alpha=alfa, method="wilson")
    return {"n": n, "eventos": eventos, "taxa": eventos / n, "ic_inf": inf, "ic_sup": sup}


def proporcoes_por_grupo(df, coluna, alfa=ALFA):
    linhas = []
    for nivel, grupo in df.groupby(coluna, observed=True):
        resultado = taxa_com_ic(grupo["is_churned"], alfa)
        resultado[coluna] = nivel
        linhas.append(resultado)
    colunas = [coluna, "n", "eventos", "taxa", "ic_inf", "ic_sup"]
    if not linhas:
        return pd.DataFrame(columns=colunas)
    return pd.DataFrame(linhas)[colunas]


def resumo_por_status(df, coluna):
    return (
        df.groupby("status")[coluna]
        .agg(n="count", media="mean", desvio="std", mediana="median", q1=lambda s: s.quantile(0.25), q3=lambda s: s.quantile(0.75))
        .reset_index()
    )


def _resultado_vazio(identificador, tipo, pergunta, teste, n, motivo):
    return {
        "id": identificador,
        "tipo": tipo,
        "pergunta": pergunta,
        "teste": teste,
        "estatística": np.nan,
        "gl": np.nan,
        "p": np.nan,
        "efeito": "",
        "valor do efeito": np.nan,
        "efeito IC inf": np.nan,
        "efeito IC sup": np.nan,
        "estimativa": "",
        "valor da estimativa": np.nan,
        "IC95 inf": np.nan,
        "IC95 sup": np.nan,
        "n": n,
        "p Mann-Whitney": np.nan,
        "situação": motivo,
    }


def comparar_medias(df, coluna, identificador, tipo, pergunta, alfa=ALFA):
    cancelados = df.loc[df["is_churned"] == 1, coluna].dropna().to_numpy(dtype=float)
    ativos = df.loc[df["is_churned"] == 0, coluna].dropna().to_numpy(dtype=float)
    n1, n0 = len(cancelados), len(ativos)
    teste = "t de Welch (duas amostras)"
    if min(n1, n0) < N_MINIMO:
        return _resultado_vazio(identificador, tipo, pergunta, teste, n1 + n0, f"n insuficiente (mínimo {N_MINIMO} por grupo)")
    m1, m0 = cancelados.mean(), ativos.mean()
    v1, v0 = cancelados.var(ddof=1), ativos.var(ddof=1)
    erro = np.sqrt(v1 / n1 + v0 / n0)
    if erro == 0:
        return _resultado_vazio(identificador, tipo, pergunta, teste, n1 + n0, "sem variação nos grupos")
    diferenca = m1 - m0
    gl = erro**4 / ((v1 / n1) ** 2 / (n1 - 1) + (v0 / n0) ** 2 / (n0 - 1))
    t_estat = diferenca / erro
    p = 2 * stats.t.sf(abs(t_estat), gl)
    critico = stats.t.ppf(1 - alfa / 2, gl)
    desvio_combinado = np.sqrt(((n1 - 1) * v1 + (n0 - 1) * v0) / (n1 + n0 - 2))
    d = diferenca / desvio_combinado if desvio_combinado > 0 else np.nan
    correcao = 1 - 3 / (4 * (n1 + n0) - 9)
    g = d * correcao
    erro_g = np.sqrt((n1 + n0) / (n1 * n0) + g**2 / (2 * (n1 + n0)))
    z = stats.norm.ppf(1 - alfa / 2)
    p_mw = stats.mannwhitneyu(cancelados, ativos, alternative="two-sided").pvalue
    return {
        "id": identificador,
        "tipo": tipo,
        "pergunta": pergunta,
        "teste": teste,
        "estatística": t_estat,
        "gl": gl,
        "p": p,
        "efeito": "g de Hedges",
        "valor do efeito": g,
        "efeito IC inf": g - z * erro_g,
        "efeito IC sup": g + z * erro_g,
        "estimativa": "média cancelados - média ativos",
        "valor da estimativa": diferenca,
        "IC95 inf": diferenca - critico * erro,
        "IC95 sup": diferenca + critico * erro,
        "n": n1 + n0,
        "p Mann-Whitney": p_mw,
        "situação": "calculado",
    }


def comparar_categorias(df, coluna, identificador, tipo, pergunta):
    teste = "qui-quadrado de independência"
    tabela = pd.crosstab(df[coluna], df["is_churned"])
    n = int(tabela.to_numpy().sum())
    if tabela.shape[0] < 2 or tabela.shape[1] < 2:
        return _resultado_vazio(identificador, tipo, pergunta, teste, n, "menos de duas categorias no recorte")
    qui2, p, gl, esperados = stats.chi2_contingency(tabela, correction=False)
    if esperados.min() < 5:
        return _resultado_vazio(identificador, tipo, pergunta, teste, n, "frequência esperada menor que 5")
    v = np.sqrt(qui2 / (n * (min(tabela.shape) - 1)))
    return {
        "id": identificador,
        "tipo": tipo,
        "pergunta": pergunta,
        "teste": teste,
        "estatística": qui2,
        "gl": gl,
        "p": p,
        "efeito": "V de Cramér",
        "valor do efeito": v,
        "efeito IC inf": np.nan,
        "efeito IC sup": np.nan,
        "estimativa": "",
        "valor da estimativa": np.nan,
        "IC95 inf": np.nan,
        "IC95 sup": np.nan,
        "n": n,
        "p Mann-Whitney": np.nan,
        "situação": "calculado",
    }


def comparar_proporcoes(df, identificador, tipo, pergunta, alfa=ALFA):
    teste = "z para duas proporções"
    gratuito = df.loc[df["plano_pago"] == 0, "is_churned"]
    pago = df.loc[df["plano_pago"] == 1, "is_churned"]
    n1, n2 = len(gratuito), len(pago)
    if min(n1, n2) < N_MINIMO:
        return _resultado_vazio(identificador, tipo, pergunta, teste, n1 + n2, f"n insuficiente (mínimo {N_MINIMO} por grupo)")
    p1, p2 = gratuito.mean(), pago.mean()
    diferenca = p1 - p2
    p_comum = (gratuito.sum() + pago.sum()) / (n1 + n2)
    erro_h0 = np.sqrt(p_comum * (1 - p_comum) * (1 / n1 + 1 / n2))
    if erro_h0 == 0:
        return _resultado_vazio(identificador, tipo, pergunta, teste, n1 + n2, "sem variação no cancelamento")
    z_estat = diferenca / erro_h0
    p = 2 * stats.norm.sf(abs(z_estat))
    erro = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = stats.norm.ppf(1 - alfa / 2)
    h = 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))
    return {
        "id": identificador,
        "tipo": tipo,
        "pergunta": pergunta,
        "teste": teste,
        "estatística": z_estat,
        "gl": np.nan,
        "p": p,
        "efeito": "h de Cohen",
        "valor do efeito": h,
        "efeito IC inf": np.nan,
        "efeito IC sup": np.nan,
        "estimativa": "taxa Free - taxa pagos",
        "valor da estimativa": diferenca,
        "IC95 inf": diferenca - z * erro,
        "IC95 sup": diferenca + z * erro,
        "n": n1 + n2,
        "p Mann-Whitney": np.nan,
        "situação": "calculado",
    }


HIPOTESES = pd.DataFrame(
    [
        (
            "H1",
            "confirmatório",
            "Tempo de escuta difere entre cancelados e ativos?",
            "μ(cancelados) = μ(ativos)",
            "μ(cancelados) ≠ μ(ativos)",
        ),
        (
            "H2",
            "confirmatório",
            "Taxa de pulos difere entre cancelados e ativos?",
            "μ(cancelados) = μ(ativos)",
            "μ(cancelados) ≠ μ(ativos)",
        ),
        (
            "H3",
            "confirmatório",
            "Cancelamento é independente do plano?",
            "Plano e cancelamento são independentes",
            "Plano e cancelamento são associados",
        ),
        (
            "H4",
            "confirmatório",
            "Taxa de cancelamento do Free difere da dos planos pagos?",
            "p(Free) = p(pagos)",
            "p(Free) ≠ p(pagos)",
        ),
        (
            "E1",
            "exploratório",
            "No plano Free, anúncios por semana diferem entre cancelados e ativos?",
            "μ(cancelados) = μ(ativos)",
            "μ(cancelados) ≠ μ(ativos)",
        ),
        (
            "E2",
            "exploratório",
            "Cancelamento é independente do dispositivo?",
            "Dispositivo e cancelamento são independentes",
            "Dispositivo e cancelamento são associados",
        ),
        (
            "E3",
            "exploratório",
            "Músicas por dia diferem entre cancelados e ativos?",
            "μ(cancelados) = μ(ativos)",
            "μ(cancelados) ≠ μ(ativos)",
        ),
    ],
    columns=["id", "tipo", "pergunta", "H0", "H1"],
)


def executar_testes(df, alfa=ALFA):
    perguntas = HIPOTESES.set_index("id")["pergunta"]
    tipos = HIPOTESES.set_index("id")["tipo"]
    gratuito = df[df["subscription_type"] == "Free"]
    resultados = [
        comparar_medias(df, "listening_time", "H1", tipos["H1"], perguntas["H1"], alfa),
        comparar_medias(df, "skip_rate", "H2", tipos["H2"], perguntas["H2"], alfa),
        comparar_categorias(df, "subscription_type", "H3", tipos["H3"], perguntas["H3"]),
        comparar_proporcoes(df, "H4", tipos["H4"], perguntas["H4"], alfa),
        comparar_medias(gratuito, "ads_listened_per_week", "E1", tipos["E1"], perguntas["E1"], alfa),
        comparar_categorias(df, "device_type", "E2", tipos["E2"], perguntas["E2"]),
        comparar_medias(df, "songs_played_per_day", "E3", tipos["E3"], perguntas["E3"], alfa),
    ]
    tabela = pd.DataFrame(resultados)
    tabela["p Holm"] = np.nan
    for tipo in tabela["tipo"].unique():
        mascara = (tabela["tipo"] == tipo) & tabela["p"].notna()
        if mascara.any():
            tabela.loc[mascara, "p Holm"] = multipletests(tabela.loc[mascara, "p"], alpha=alfa, method="holm")[1]
    decisao = np.where(tabela["p Holm"] < alfa, "rejeita H0", "não rejeita H0")
    tabela["decisão (α = 0,05, Holm)"] = np.where(tabela["situação"] == "calculado", decisao, tabela["situação"])
    return tabela


def _matriz(df, categorias):
    matriz = df[PREDITORES_NUMERICOS].astype(float).copy()
    for coluna, niveis in categorias.items():
        for nivel in niveis[1:]:
            matriz[f"{coluna}[{nivel}]"] = (df[coluna] == nivel).astype(float)
    return sm.add_constant(matriz, has_constant="add")


def _metricas(observado, previsto):
    observado = np.asarray(observado, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    residuo = observado - previsto
    sqt = ((observado - observado.mean()) ** 2).sum()
    return {
        "R²": 1 - (residuo**2).sum() / sqt,
        "MAE": np.abs(residuo).mean(),
        "RMSE": np.sqrt((residuo**2).mean()),
    }


@dataclass
class ResultadoRegressao:
    modelo: object
    categorias: dict
    metricas: pd.DataFrame
    coeficientes: pd.DataFrame
    teste: pd.DataFrame
    resumo: dict = field(default_factory=dict)


def ajustar_regressao(df, semente=SEMENTE, proporcao_teste=PROPORCAO_TESTE):
    treino, teste = train_test_split(df, test_size=proporcao_teste, random_state=semente)
    categorias = {}
    for coluna, referencia in PREDITORES_CATEGORICOS.items():
        outros = sorted(n for n in treino[coluna].unique() if n != referencia)
        categorias[coluna] = [referencia] + outros
    x_treino = _matriz(treino, categorias)
    modelo = sm.OLS(treino[DESFECHO].astype(float), x_treino).fit()
    previsto = modelo.predict(_matriz(teste, categorias))
    referencia = np.full(len(teste), treino[DESFECHO].mean())
    metricas = pd.DataFrame(
        [
            {"modelo": "Regressão linear (OLS)", **_metricas(teste[DESFECHO], previsto)},
            {"modelo": "Referência: média do treino", **_metricas(teste[DESFECHO], referencia)},
        ]
    )
    intervalos = modelo.conf_int(alpha=ALFA)
    coeficientes = pd.DataFrame(
        {
            "termo": modelo.params.index,
            "coeficiente": modelo.params.values,
            "erro padrão": modelo.bse.values,
            "t": modelo.tvalues.values,
            "p": modelo.pvalues.values,
            "IC95 inf": intervalos[0].values,
            "IC95 sup": intervalos[1].values,
        }
    )
    tabela_teste = teste[[DESFECHO]].rename(columns={DESFECHO: "observado"}).copy()
    tabela_teste["previsto"] = np.asarray(previsto)
    tabela_teste["resíduo"] = tabela_teste["observado"] - tabela_teste["previsto"]
    lm, lm_p, _, _ = het_breuschpagan(modelo.resid, x_treino)
    jb, jb_p, _, _ = jarque_bera(modelo.resid)
    resumo = {
        "n treino": int(len(treino)),
        "n teste": int(len(teste)),
        "semente": semente,
        "R² treino": modelo.rsquared,
        "R² ajustado treino": modelo.rsquared_adj,
        "F": modelo.fvalue,
        "gl modelo": modelo.df_model,
        "gl resíduo": modelo.df_resid,
        "p do F": modelo.f_pvalue,
        "Breusch-Pagan LM": lm,
        "p Breusch-Pagan": lm_p,
        "Jarque-Bera": jb,
        "p Jarque-Bera": jb_p,
        "média do treino": float(treino[DESFECHO].mean()),
        "resíduo q2,5% treino": float(np.quantile(modelo.resid, ALFA / 2)),
        "resíduo q97,5% treino": float(np.quantile(modelo.resid, 1 - ALFA / 2)),
    }
    return ResultadoRegressao(modelo, categorias, metricas, coeficientes, tabela_teste, resumo)


def prever(resultado, novos, alfa=ALFA):
    matriz = _matriz(novos, resultado.categorias)
    quadro = resultado.modelo.get_prediction(matriz).summary_frame(alpha=alfa)
    return pd.DataFrame(
        {
            "previsto (min/dia)": quadro["mean"].to_numpy(),
            "IC95 da média inf": quadro["mean_ci_lower"].to_numpy(),
            "IC95 da média sup": quadro["mean_ci_upper"].to_numpy(),
            "intervalo de predição inf": quadro["obs_ci_lower"].to_numpy(),
            "intervalo de predição sup": quadro["obs_ci_upper"].to_numpy(),
            "intervalo empírico inf": quadro["mean"].to_numpy() + resultado.resumo["resíduo q2,5% treino"],
            "intervalo empírico sup": quadro["mean"].to_numpy() + resultado.resumo["resíduo q97,5% treino"],
        },
        index=novos.index,
    )


def usuario_exemplo():
    return pd.DataFrame(
        [
            {
                "songs_played_per_day": 50,
                "skip_rate": 0.30,
                "age": 30,
                "subscription_type": "Free",
                "device_type": "Mobile",
            }
        ]
    )
