import os
import re
import unicodedata
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

COLUNAS_BASE_6D = [
    'Gols_p90', 'Assistencias_p90', 'Chutes_p90',
    'Chutes_Alvo_p90', 'Desarmes_p90', 'Interceptacoes_p90'
]

COLUNAS_DERIVADAS_4D = [
    'Indice_Ofensivo', 'Indice_Antecipacao',
    'Indice_Criacao', 'Precisao_Finalizacao'
]

COLUNAS_PERFIL_10D = COLUNAS_BASE_6D + COLUNAS_DERIVADAS_4D
ALPHA_SUAVIZACAO = 0.05
K_CLUSTERS = 8
CAMINHO_TRANSFERMARKT = (
    "jogadores_5_grandes_ligas.csv"
    if os.path.exists("jogadores_5_grandes_ligas.csv")
    else "criacao_base/6.ElencosTimesJogadoresEmprestadosForam/jogadores_5_grandes_ligas.csv"
)


def normalizar_nome(texto):
    """Remove acentos, espaços extras e converte para minúsculas."""
    if pd.isna(texto):
        return ""
    texto_norm = unicodedata.normalize('NFKD', str(texto)).encode('ASCII', 'ignore').decode('utf-8')
    return re.sub(r'\s+', ' ', texto_norm).lower().strip()


def converter_valor_mercado(valor_str):
    """Converte strings do Transfermarkt ('60,00 mi. €', '300 mil €', '-') para float em milhões (€M)."""
    if pd.isna(valor_str):
        return np.nan
    s = str(valor_str).strip().lower()
    if s in ("", "-", "na", "none"):
        return np.nan

    s_limpo = s.replace("€", "").replace(",", ".").strip()
    match = re.search(r"(\d+(?:\.\d+)?)", s_limpo)
    if not match:
        return np.nan

    numero = float(match.group(1))
    if "mil" in s_limpo:
        return round(numero / 1000.0, 3)
    if "mi" in s_limpo:
        return numero
    return numero


def adicionar_indicadores_derivados(df_padrao, alpha=ALPHA_SUAVIZACAO):
    """Calcula os quatro indicadores derivados de proporção com suavização de Laplace."""
    df_padrao['Indice_Ofensivo'] = (
        df_padrao['Chutes_p90'] + df_padrao['Assistencias_p90'] + alpha
    ) / (
        df_padrao['Chutes_p90'] + df_padrao['Assistencias_p90']
        + df_padrao['Desarmes_p90'] + df_padrao['Interceptacoes_p90'] + alpha
    )

    df_padrao['Indice_Antecipacao'] = (
        df_padrao['Interceptacoes_p90'] + alpha
    ) / (
        df_padrao['Desarmes_p90'] + df_padrao['Interceptacoes_p90'] + alpha
    )

    df_padrao['Indice_Criacao'] = (
        df_padrao['Assistencias_p90'] + alpha
    ) / (
        df_padrao['Gols_p90'] + df_padrao['Assistencias_p90'] + alpha
    )

    df_padrao['Precisao_Finalizacao'] = (
        df_padrao['Chutes_Alvo_p90'] + alpha
    ) / (
        df_padrao['Chutes_p90'] + alpha
    )
    return df_padrao


def carregar_dados_reais():
    """Carrega bases de 2017-18 a 2025-26, constrói o perfil funcional 10D, acopla Transfermarkt e treina o K-Means."""
    arquivos_antigos = [
        "cleaned_2017-18.csv", "cleaned_2018-19.csv", "cleaned_2019-20.csv",
        "cleaned_2020-21.csv", "cleaned_2021-22.csv", "cleaned_2022-23.csv",
        "cleaned_2023-24.csv",
    ]
    arquivos_novos = {
        "players_data_light-2024_2025.csv": "2024-2025",
        "players_data_light-2025_2026.csv": "2025-2026",
    }

    dfs = []

    for arq in arquivos_antigos:
        if os.path.exists(arq):
            df_temp = pd.read_csv(arq).fillna(0)
            df_temp = df_temp[~df_temp['pos'].astype(str).str.contains('GK', na=False)].copy()
            df_temp['90s'] = df_temp['Avg Mins per Match'] / 90.0
            df_temp = df_temp[df_temp['90s'] >= 5.0].copy()

            df_padrao = pd.DataFrame()
            df_padrao['Player'] = df_temp['player']
            df_padrao['Squad'] = df_temp['squad']
            df_padrao['Comp'] = df_temp['comp']
            df_padrao['Age'] = df_temp['age'].astype(int)
            df_padrao['Pos'] = df_temp['pos']
            df_padrao['Season'] = df_temp['season']
            df_padrao['90s'] = df_temp['90s']

            df_padrao['Gols_p90'] = df_temp['Goals'] / df_temp['90s']
            df_padrao['Assistencias_p90'] = df_temp['Assists'] / df_temp['90s']
            df_padrao['Chutes_p90'] = df_temp['Total Shots'] / df_temp['90s']
            sot_estimado = (df_temp['Total Shots'] * (df_temp['% Shots on target'] / 100.0)).round()
            df_padrao['Chutes_Alvo_p90'] = sot_estimado / df_temp['90s']
            df_padrao['Desarmes_p90'] = df_temp['Tackles Won'] / df_temp['90s']
            df_padrao['Interceptacoes_p90'] = df_temp['Interceptions'] / df_temp['90s']

            df_padrao = adicionar_indicadores_derivados(df_padrao)
            dfs.append(df_padrao)

    for arq, temporada in arquivos_novos.items():
        if os.path.exists(arq):
            df_temp = pd.read_csv(arq).fillna(0)
            df_temp = df_temp[~df_temp['Pos'].astype(str).str.contains('GK', na=False)].copy()
            df_temp = df_temp[df_temp['90s'] >= 5.0].copy()

            df_padrao = pd.DataFrame()
            df_padrao['Player'] = df_temp['Player']
            df_padrao['Squad'] = df_temp['Squad']
            df_padrao['Comp'] = df_temp['Comp'].astype(str).str.replace(r'^[a-z]{2,3}\s+', '', regex=True)
            df_padrao['Age'] = df_temp['Age'].astype(int)
            df_padrao['Pos'] = df_temp['Pos']
            df_padrao['Season'] = temporada
            df_padrao['90s'] = df_temp['90s']

            df_padrao['Gols_p90'] = df_temp['Gls'] / df_temp['90s']
            df_padrao['Assistencias_p90'] = df_temp['Ast'] / df_temp['90s']
            df_padrao['Chutes_p90'] = df_temp['Sh'] / df_temp['90s']
            df_padrao['Chutes_Alvo_p90'] = df_temp['SoT'] / df_temp['90s']
            df_padrao['Desarmes_p90'] = df_temp['TklW'] / df_temp['90s']
            df_padrao['Interceptacoes_p90'] = df_temp['Int'] / df_temp['90s']

            df_padrao = adicionar_indicadores_derivados(df_padrao)
            dfs.append(df_padrao)

    if not dfs:
        raise FileNotFoundError("Nenhum arquivo CSV das temporadas foi encontrado no diretório.")

    df_total = pd.concat(dfs, ignore_index=True)
    df_total['Jogador_Temporada'] = (
        df_total['Player'] + " (" + df_total['Season'] + " - " + df_total['Squad'] + ")"
    )

    # Integração financeira Transfermarkt (apenas temporada 2025-2026)
    df_total['Valor_Mercado_M'] = np.nan
    if os.path.exists(CAMINHO_TRANSFERMARKT):
        df_tm = pd.read_csv(CAMINHO_TRANSFERMARKT)
        if 'temporada' in df_tm.columns:
            temps_tm = df_tm['temporada'].dropna().astype(str).str.strip()
            temp_alvo = '2025' if '2025' in temps_tm.values else temps_tm.max()
            df_tm = df_tm[temps_tm == temp_alvo]
        df_tm = df_tm[df_tm['nomeJogador'].notna() & (df_tm['nomeJogador'] != 'NA')].copy()
        df_tm['Valor_Mercado_M'] = df_tm['valorMercado'].apply(converter_valor_mercado)
        df_tm['nome_norm'] = df_tm['nomeJogador'].apply(normalizar_nome)
        df_tm = df_tm.sort_values(by='Valor_Mercado_M', ascending=False).drop_duplicates(subset=['nome_norm'])

        mapa_valores = dict(zip(df_tm['nome_norm'], df_tm['Valor_Mercado_M']))
        mask_atual = df_total['Season'] == '2025-2026'
        df_total.loc[mask_atual, 'Valor_Mercado_M'] = (
            df_total.loc[mask_atual, 'Player'].apply(normalizar_nome).map(mapa_valores)
        )

    # Escalonamento pelo desvio padrão sem centralização (preserva não negatividade)
    scaler = StandardScaler(with_mean=False)
    matriz_10d = scaler.fit_transform(df_total[COLUNAS_PERFIL_10D])
    for i, col in enumerate(COLUNAS_PERFIL_10D):
        df_total[f"{col}_scaled"] = matriz_10d[:, i]

    # Magnitude das 6 métricas base escalonadas armazenada como índice de produção (Volume)
    df_total['Indice_Producao'] = np.round(np.linalg.norm(matriz_10d[:, :6], axis=1), 2)

    # Clusterização estática no servidor sobre o espaço funcional 10D
    kmeans = KMeans(n_clusters=K_CLUSTERS, random_state=42, n_init=10)
    df_total['Cluster_KMeans'] = kmeans.fit_predict(matriz_10d)

    return df_total


def buscar_similares_hibrido(
    df,
    alvo_id,
    idade_max=45,
    posicao_filtro="Qualquer",
    orcamento_max=None,
    ocultar_mesmo_jogador=True,
    temporada_resultado="2025-2026",
    top_n=10
):
    """Isola o agrupamento do alvo, ranqueia candidatos de 2025-2026 no perfil 10D e aplica filtros."""
    if alvo_id not in df['Jogador_Temporada'].values:
        return pd.DataFrame(), COLUNAS_BASE_6D

    linha_alvo = df[df['Jogador_Temporada'] == alvo_id].iloc[0]
    cluster_do_alvo = linha_alvo['Cluster_KMeans']
    nome_puro_alvo = linha_alvo['Player']

    colunas_scaled = [f"{col}_scaled" for col in COLUNAS_PERFIL_10D]

    df_candidatos = df[
        (df['Cluster_KMeans'] == cluster_do_alvo) &
        (df['Season'] == temporada_resultado)
    ].copy()

    if df_candidatos.empty:
        return pd.DataFrame(), COLUNAS_BASE_6D

    vetor_alvo = linha_alvo[colunas_scaled].values.astype(float).reshape(1, -1)
    matriz_candidatos = df_candidatos[colunas_scaled].values.astype(float)

    similaridades = cosine_similarity(vetor_alvo, matriz_candidatos)[0]
    df_candidatos['Similaridade (%)'] = np.round(similaridades * 100, 1)

    df_resultado = df_candidatos[df_candidatos['Jogador_Temporada'] != alvo_id]

    if ocultar_mesmo_jogador:
        df_resultado = df_resultado[df_resultado['Player'] != nome_puro_alvo]

    df_resultado = df_resultado[df_resultado['Age'] <= idade_max]
    if posicao_filtro != "Qualquer":
        df_resultado = df_resultado[df_resultado['Pos'].str.contains(posicao_filtro, na=False)]

    if orcamento_max is not None:
        df_resultado = df_resultado[
            df_resultado['Valor_Mercado_M'].notna() &
            (df_resultado['Valor_Mercado_M'] <= orcamento_max)
        ]

    df_resultado = df_resultado.sort_values(by='Similaridade (%)', ascending=False)

    return df_resultado.head(top_n), COLUNAS_BASE_6D