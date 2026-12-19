import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils import carregar_dados_reais, buscar_similares_hibrido, COLUNAS_BASE_6D

st.set_page_config(page_title="Scouting Híbrido - Similaridade de Atletas", layout="wide")

MAPA_NOMES_RADAR = {
    'Gols_p90': 'Gols',
    'Assistencias_p90': 'Assists',
    'Chutes_p90': 'Chutes',
    'Chutes_Alvo_p90': 'Chutes no Alvo',
    'Desarmes_p90': 'Desarmes',
    'Interceptacoes_p90': 'Interceptações',
}

@st.cache_data
def load_data():
    return carregar_dados_reais()

df = load_data()
temporadas_disponiveis = sorted(list(df['Season'].unique()), reverse=True)

st.title("Mapeamento de Similaridade de Jogadores")
st.markdown(
    f"Alvo: **Histórico ({temporadas_disponiveis[-1]} a {temporadas_disponiveis[0]})** | "
    f"Resultados: **Temporada 2025-2026** (Mín. de 450 minutos jogados)"
)
st.markdown("---")

st.write("### 1. Escolha o Jogador Alvo")
col_alvo1, col_alvo2 = st.columns([1, 2])

with col_alvo1:
    temporada_alvo = st.selectbox(
        "Filtrar lista do alvo por temporada:",
        ["Todas"] + temporadas_disponiveis
    )

with col_alvo2:
    if temporada_alvo == "Todas":
        df_opcoes_alvo = df
    else:
        df_opcoes_alvo = df[df['Season'] == temporada_alvo]

    lista_jogadores = [""] + sorted(list(df_opcoes_alvo['Jogador_Temporada'].unique()))
    alvo_id = st.selectbox("Selecione o Jogador Alvo (Obrigatório):", lista_jogadores)

st.write("### 2. Filtros dos Jogadores Similares (Base 2025-2026)")
col1, col2, col3 = st.columns(3)

with col1:
    idade_max = st.number_input("Idade Máxima (em 2025-2026):", min_value=15, max_value=45, value=45)
with col2:
    posicao = st.selectbox("Posição principal:", ["Qualquer", "DF", "MF", "FW"])
with col3:
    usar_orcamento = st.checkbox("Limitar orçamento (Transfermarkt)", value=False)
    if usar_orcamento:
        orcamento_max = st.number_input(
            "Orçamento Máximo (€ milhões):",
            min_value=0.1,
            max_value=250.0,
            value=60.0,
            step=5.0
        )
    else:
        orcamento_max = None

ocultar_mesmo = st.checkbox(
    "Ocultar o próprio jogador alvo nos resultados de 2025-2026",
    value=True
)

st.markdown("---")

if alvo_id == "":
    st.info("Selecione um jogador alvo acima para visualizar os 10 atletas mais similares da temporada 2025-2026.")
else:
    dados_alvo = df[df['Jogador_Temporada'] == alvo_id].iloc[0]
    resultados, _ = buscar_similares_hibrido(
        df=df,
        alvo_id=alvo_id,
        idade_max=idade_max,
        posicao_filtro=posicao,
        orcamento_max=orcamento_max,
        ocultar_mesmo_jogador=ocultar_mesmo,
        temporada_resultado="2025-2026"
    )

    if resultados.empty:
        st.warning("Nenhum jogador da temporada 2025-2026 foi encontrado com essa combinação de filtros.")
    else:
        st.write(
            f"### Top 10 Jogadores Similares em 2025-2026 "
            f"(Volume de produção do alvo: {dados_alvo['Indice_Producao']:.2f})"
        )
        st.write("**Dica:** Clique em uma linha da tabela abaixo para comparar esse jogador no gráfico!")

        colunas_tabela = ['Player', 'Squad', 'Age', 'Pos', 'Indice_Producao', 'Valor_Mercado_M', 'Similaridade (%)']
        df_tabela = resultados[colunas_tabela].rename(
            columns={
                'Indice_Producao': 'Volume',
                'Valor_Mercado_M': 'Valor (€M)'
            }
        )

        evento = st.dataframe(
            df_tabela,
            on_select="rerun",
            selection_mode="single-row",
            use_container_width=True,
            height=380,
            column_config={
                "Volume": st.column_config.NumberColumn("Volume", format="%.2f"),
                "Valor (€M)": st.column_config.NumberColumn("Valor (€M)", format="%.2f")
            }
        )

        if len(evento.selection.rows) > 0:
            indice_clicado = evento.selection.rows[0]
            jogador_selecionado = resultados.iloc[indice_clicado]
        else:
            jogador_selecionado = resultados.iloc[0]

        nome_alvo_legenda = f"{dados_alvo['Player']} ({dados_alvo['Season']})"
        nome_sim_legenda = f"{jogador_selecionado['Player']} ({jogador_selecionado['Season']})"

        st.write(f"### Comparação de Perfil: {nome_alvo_legenda} vs {nome_sim_legenda}")

        nomes_radar = [MAPA_NOMES_RADAR[col] for col in COLUNAS_BASE_6D]

        fig = go.Figure()

        fig.add_trace(go.Scatterpolar(
            r=dados_alvo[COLUNAS_BASE_6D].values,
            theta=nomes_radar,
            fill='toself',
            name=nome_alvo_legenda,
            line_color='#8A2BE2',
            fillcolor='rgba(138, 43, 226, 0.2)'
        ))

        fig.add_trace(go.Scatterpolar(
            r=jogador_selecionado[COLUNAS_BASE_6D].values,
            theta=nomes_radar,
            fill='toself',
            name=nome_sim_legenda,
            line_color='#32CD32',
            fillcolor='rgba(50, 205, 50, 0.4)'
        ))

        max_val = max(dados_alvo[COLUNAS_BASE_6D].max(), jogador_selecionado[COLUNAS_BASE_6D].max())

        fig.update_layout(
            height=650,
            margin=dict(l=50, r=50, t=50, b=50),
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, max_val * 1.1],
                    dtick=0.5,
                    tickfont=dict(size=11),
                    tickformat=".1f",
                    tickangle=0
                )
            ),
            showlegend=True,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)'
        )

        st.plotly_chart(fig, use_container_width=True)