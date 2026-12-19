# TCC-Artur-Lima-Carneiro-e-Joao-Felipe-Bezerra-Nascimento
Mapeamento de Similaridade entre Atletas: Um Sistema Híbrido de Recomendação Utilizando K-Means e Similaridade de Cosseno com Dados Reais
# Mapeamento de Similaridade entre Atletas

Sistema híbrido de recomendação de jogadores de futebol baseado em dados reais de desempenho por 90 minutos ($p90$) das cinco grandes ligas europeias em nove temporadas (**2017/2018 a 2025/2026**), integrado a valores de mercado da plataforma **Transfermarkt**.

Trabalho de Conclusão de Curso (TCC 2) — Bacharelado em Ciência da Computação, **CEFET/RJ** (2026).

## Autores e Orientação

- **Autores:** Artur Lima Carneiro e João Felipe Bezerra Nascimento
- **Orientador:** Prof. Dr. Glauco Amorim
- **Banca Examinadora:** Prof. Eduardo Bezerra da Silva e Prof. Lucas Giusti Tavares

## Visão Geral da Arquitetura

O sistema separa a etapa de agrupamento da etapa de recomendação em duas fases:

1. **Macro-segmentação estática (`utils.py`):**
   - Harmoniza as seis métricas universais (`Gols_p90`, `Assistencias_p90`, `Chutes_p90`, `Chutes_Alvo_p90`, `Desarmes_p90` e `Interceptacoes_p90`) com corte mínimo de 450 minutos jogados (`90s >= 5.0`) e exclusão de goleiros.
   - Calcula quatro indicadores derivados de proporção (`Indice_Ofensivo`, `Indice_Antecipacao`, `Indice_Criacao` e `Precisao_Finalizacao`) com suavização $\alpha = 0{,}05$, formando o perfil funcional de 10 dimensões.
   - Aplica escalonamento pelo desvio padrão sem centralização (`StandardScaler(with_mean=False)`) e treina o algoritmo **K-Means++** ($k = 8$, `n_init=10`, `random_state=42`) sobre toda a base histórica (16.507 registros).
2. **Micro-ranqueamento interativo (`app.py`):**
   - Interface em **Streamlit** que permite selecionar qualquer jogador-alvo histórico (2017/2018 a 2025/2026) e ranquear candidatos da temporada **2025/2026** dentro do mesmo agrupamento via **Similaridade de Cosseno**.
   - Aplica filtros opcionais de idade máxima, posição principal, ocultação do próprio atleta e teto orçamentário do *Transfermarkt* (sem interferir na formação dos clusters).
   - Exibe o índice de produção (*Volume*), o valor de mercado e um gráfico de radar comparativo em **Plotly**.

## Estrutura do Repositório

```text
├── app.py                      # Interface interativa em Streamlit
├── utils.py                    # ETL, perfil funcional 10D, K-Means e busca híbrida
├── metricas.py                 # Implementação das métricas de proximidade
├── benchmark_experimentos.py   # Scripts de avaliação experimental do Capítulo 5
├── figuras/                    # Gráficos gerados e capturas da interface
├── TCC_Final.pdf               # Texto completo da monografia (com ficha catalográfica)
├── .gitignore
└── README.md
