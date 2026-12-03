# Hábitos de escuta e cancelamento em streaming

Projeto da atividade **PROJETO DASHBOARD** (Dependência Estatística e Probabilidade, CESUPA). O projeto tem um painel interativo em Streamlit e um notebook em Python com análise descritiva, testes de hipótese com intervalos de confiança e regressão linear com previsão.

**Pergunta:** os hábitos de escuta (tempo de escuta, taxa de pulos, músicas por dia) e o tipo de plano estão associados ao cancelamento? E esses hábitos preveem o tempo diário de escuta de um novo usuário melhor que uma estimativa ingênua?

**Demonstração online:** [spotify-churn-dashboard-pb.streamlit.app](https://spotify-churn-dashboard-pb.streamlit.app/), publicada a partir da branch `master` no Streamlit Community Cloud com Python 3.11. Em plano gratuito, o app hiberna depois de um período sem uso. Se aparecer a tela de hibernação, clique em "Yes, get this app back up!" e aguarde cerca de 1 minuto.

## Arquivos

| Arquivo | Finalidade |
| --- | --- |
| [`analise.py`](analise.py) | Funções compartilhadas: carga, validação, engenharia de variáveis, testes, IC, regressão e previsão |
| [`app.py`](app.py) | Painel Streamlit: filtros, visão geral, comparações com IC95%, testes de hipótese, regressão e previsão, qualidade dos dados |
| [`Norm.ipynb`](Norm.ipynb) | Notebook executado: justificativas, resultados, interpretação, recomendações e limitações |
| `spotify_churn_dataset.csv` | Dados de entrada (ver "Fonte e licença") |
| [`requirements.txt`](requirements.txt) | Dependências do painel, com as versões testadas |
| [`requirements-notebook.txt`](requirements-notebook.txt) | Dependências do painel e do Jupyter para executar o notebook |
| [`requirements-dev.txt`](requirements-dev.txt) | Dependências do notebook e do pytest, usadas na verificação |
| [`tests/`](tests) | Testes automatizados da análise (`test_analise.py`) e do painel (`test_app.py`) |
| [`scripts/verificar.py`](scripts/verificar.py) | Comando único de verificação: testes e notebook executado do zero |
| [`.github/workflows/verificacao.yml`](.github/workflows/verificacao.yml) | CI no GitHub Actions: roda a verificação a cada push e pull request no `master` |
| [`.streamlit/config.toml`](.streamlit/config.toml) | Tema do painel (claro, cor primária `#0072B2`) |

O painel e o notebook chamam as mesmas funções de `analise.py`. Assim, os números coincidem quando a amostra é a mesma.

## Como executar

Testado com **Python 3.11.9** no Windows. Na raiz do repositório:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-notebook.txt
python -m streamlit run app.py
```

No Linux/macOS, ative o ambiente com `source .venv/bin/activate`. O painel abre em `http://localhost:8501`. O CSV precisa estar no diretório de execução.

Para executar o notebook do zero, com kernel limpo:

```powershell
python -m jupyter nbconvert --to notebook --execute --inplace Norm.ipynb
```

## Verificação

Com as dependências de desenvolvimento instaladas, um único comando roda tudo:

```powershell
python -m pip install -r requirements-dev.txt
python scripts/verificar.py
```

O script roda o pytest e executa o notebook do zero em uma pasta temporária, sem alterar o `Norm.ipynb` versionado. Se alguma etapa falhar, termina com código diferente de 0. O mesmo comando roda no GitHub Actions a cada push e pull request no `master` (aba **Actions** do repositório).

Os testes cobrem:

- **Análise:**
  - validação do esquema e das variáveis criadas;
  - relação entre plano, escuta offline e anúncios;
  - t de Welch e qui-quadrado conferidos contra `scipy`;
  - correção de Holm;
  - recortes vazios ou sem variação;
  - reprodutibilidade da regressão com semente 42;
  - ausência de vazamento de variáveis;
  - ordem dos intervalos de previsão.
- **Painel (Streamlit `AppTest`):**
  - abertura sem exceções;
  - indicadores da amostra completa;
  - filtro Plano = Free;
  - recorte vazio com aviso;
  - recorte pequeno com "n insuficiente".

Ou abra-o interativamente com `python -m jupyter notebook Norm.ipynb`.

## Métodos

- **Qualidade dos dados:** esquema, tipos, ausentes, duplicatas, unicidade de `user_id`, domínios e valores extremos (1,5 × IQR). Nenhuma linha precisou ser removida ou imputada. As justificativas estão no notebook.
- **Engenharia de variáveis:** `faixa_etaria`, `plano_pago` e `status`. A variável `min_por_musica` (tempo de escuta ÷ músicas por dia) revelou que as duas colunas não são coerentes entre si: só 43% dos usuários ficam entre 2 e 6 minutos por música, e cerca de 29% têm valores implausíveis. Por isso ela é usada apenas como checagem de qualidade, e não nas análises.
- **Testes de hipótese (α = 0,05, bilaterais):**
  - t de Welch, com Mann-Whitney como checagem de robustez.
  - Qui-quadrado de independência.
  - z para duas proporções.
  - Tamanhos de efeito: g de Hedges, V de Cramér e h de Cohen.
  - IC95% das diferenças e IC de Wilson para proporções.
  - Correção de Holm separada para as famílias confirmatória (H1–H4) e exploratória (E1–E3).
- **Regressão linear (OLS):**
  - Desfecho: `listening_time` (min/dia). Preditores disponíveis no momento da previsão: músicas por dia, taxa de pulos, idade, plano e dispositivo.
  - Treino/teste 80/20 com semente 42. R², MAE e RMSE no teste comparados com a referência "média do treino".
  - Diagnóstico dos resíduos com Breusch-Pagan e Jarque-Bera.
  - Previsão para novos usuários com IC da média e intervalo de predição (paramétrico e empírico).

O painel mostra tabelas, gráficos e cálculos com rótulos neutros. A interpretação, as recomendações e as limitações ficam no notebook.

**Escolhas visuais:**
- Números em formato brasileiro (vírgula decimal).
- Cores fixas e seguras para daltonismo (paleta Okabe-Ito): Ativo em azul, Cancelado em laranja.
- O status sempre identificado também por rótulo, não só pela cor.
- Nenhum elemento decorativo: cada gráfico responde a uma comparação ou a um diagnóstico do modelo.

## Escopo dos filtros

- **Visão geral, Comparações e Testes de hipótese:** calculados sobre o recorte dos filtros. O painel informa o n da amostra usada e avisa quando o recorte está vazio ou quando um grupo tem menos de 30 observações.
- **Regressão e previsão:** usa sempre a amostra completa, para que o modelo não mude a cada filtro.

## Fonte e licença dos dados

- **Fonte:** [Spotify Analysis Dataset 2025](https://www.kaggle.com/datasets/nabihazahid/spotify-dataset-for-churn-analysis), publicado no Kaggle por nabiha zahid.
- **Licença:** Apache 2.0, conforme a página do Kaggle. O CSV é redistribuído aqui com essa atribuição.
- **Natureza:** o autor descreve o conjunto como **gerado sinteticamente**. **Não são dados oficiais do Spotify** nem de usuários reais. Os resultados valem como exercício de método, não como evidência sobre o serviço real.
- **Unidades declaradas na fonte:** `listening_time` em minutos por dia, `skip_rate` como fração de músicas puladas, `ads_listened_per_week` em anúncios por semana e `is_churned` (0 = ativo, 1 = cancelado).
- **Conferência do arquivo:** o tamanho do arquivo no Kaggle (391,59 kB) é compatível com o deste repositório, considerando quebras de linha CRLF. O hash do arquivo do Kaggle não foi comparado.

## Limitações

- Dados sintéticos: as variáveis são praticamente independentes entre si, então era esperado não encontrar associações.
- Estudo transversal e observacional: associações não indicariam causa.
- O CSV não tem datas. Por isso, a previsão é feita para **novos usuários**, e não para períodos futuros.
- `offline_listening` e `ads_listened_per_week` são determinados pelo plano e não podem ser separados dele.
- `listening_time` e `songs_played_per_day` foram geradas de forma independente e não combinam entre si para cerca de 29% dos usuários.
