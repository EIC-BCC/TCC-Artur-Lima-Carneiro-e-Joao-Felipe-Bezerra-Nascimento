import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.metrics.pairwise import cosine_similarity

from utils import (
    carregar_dados_reais,
    buscar_similares_hibrido,
    COLUNAS_BASE_6D,
    COLUNAS_PERFIL_10D,
    K_CLUSTERS,
)
from metricas import (
    calcular_cosseno,
    calcular_euclidiana,
    calcular_manhattan,
    calcular_pearson,
    calcular_gower,
)


def fmt_br(val, casas=2):
    """Formata float com vírgula decimal para padrão ABNT."""
    return f"{val:.{casas}f}".replace(".", ",")


df = carregar_dados_reais()
cols_scaled_10d = [f"{col}_scaled" for col in COLUNAS_PERFIL_10D]
cols_scaled_6d = [f"{col}_scaled" for col in COLUNAS_BASE_6D]

matriz_global_10d = df[cols_scaled_10d].values.astype(float)
amplitudes_10d = df[cols_scaled_10d].max().values - df[cols_scaled_10d].min().values
amplitudes_6d = df[cols_scaled_6d].max().values - df[cols_scaled_6d].min().values

# ==============================================================================
# 1. CONTAGENS EXATAS DA BASE E COBERTURA DO TRANSFERMARKT (Itens 19 e 23)
# ==============================================================================
total_registros = len(df)
n_temporadas = df["Season"].nunique()
media_por_temp = total_registros / n_temporadas
df_2526 = df[df["Season"] == "2025-2026"]
total_2526 = len(df_2526)
pareados_tm = int(df_2526["Valor_Mercado_M"].notna().sum())
perc_tm = pareados_tm / total_2526 * 100

print("=" * 80)
print("1. ESTATÍSTICAS DA BASE CONSOLIDADA E TRANSFERMARKT (Itens 19 e 23)")
print("=" * 80)
print(f"Total de registros válidos (2017-2026): {total_registros}")
print(f"Média aproximada por temporada: {media_por_temp:.0f}")
print(f"Atletas elegíveis em 2025/2026: {total_2526}")
print(f"Pareados com Transfermarkt em 2025/2026: {pareados_tm} de {total_2526} ({fmt_br(perc_tm, 1)}%)")

# ==============================================================================
# 2. SELEÇÃO DE K, ESTABILIDADE (ARI) E CENTROIDES (Item 23 - Seção 5.1)
# ==============================================================================
os.makedirs("figuras", exist_ok=True)
ks = list(range(3, 16))
inercias, silhuetas, dbs = [], [], []

for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(matriz_global_10d)
    inercias.append(km.inertia_)
    silhuetas.append(silhouette_score(matriz_global_10d, labels))
    dbs.append(davies_bouldin_score(matriz_global_10d, labels))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
axes[0].plot(ks, inercias, marker="o", color="#1f77b4")
axes[0].axvline(K_CLUSTERS, color="red", linestyle="--", alpha=0.7)
axes[0].set_title("Inércia (SSE)")
axes[0].set_xlabel("Número de agrupamentos (k)")
axes[0].grid(True, alpha=0.3)

axes[1].plot(ks, silhuetas, marker="s", color="#2ca02c")
axes[1].axvline(K_CLUSTERS, color="red", linestyle="--", alpha=0.7)
axes[1].set_title("Coeficiente de Silhueta")
axes[1].set_xlabel("Número de agrupamentos (k)")
axes[1].grid(True, alpha=0.3)

axes[2].plot(ks, dbs, marker="^", color="#ff7f0e")
axes[2].axvline(K_CLUSTERS, color="red", linestyle="--", alpha=0.7)
axes[2].set_title("Índice de Davies-Bouldin")
axes[2].set_xlabel("Número de agrupamentos (k)")
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("figuras/selecao_k.png", dpi=300)
plt.close()

# Estabilidade ARI entre 10 sementes
particoes = [
    KMeans(n_clusters=K_CLUSTERS, random_state=seed, n_init=10).fit_predict(matriz_global_10d)
    for seed in range(10)
]
aris = [
    adjusted_rand_score(particoes[i], particoes[j])
    for i in range(10)
    for j in range(i + 1, 10)
]
ari_medio = float(np.mean(aris))
sil_k = silhuetas[ks.index(K_CLUSTERS)]
db_k = dbs[ks.index(K_CLUSTERS)]

print("\n" + "=" * 80)
print("2. SELEÇÃO DE K, ARI E TABELA DE CENTROIDES (Item 23 - Seção 5.1)")
print("=" * 80)
print(f"Gráfico salvo em: figuras/selecao_k.png")
print(f"Para k={K_CLUSTERS}: Silhueta = {fmt_br(sil_k, 3)} | Davies-Bouldin = {fmt_br(db_k, 3)} | ARI médio = {fmt_br(ari_medio, 3)}")
print("\nMétricas por k:")
for k, inerc, sil, db in zip(ks, inercias, silhuetas, dbs):
    print(f"  k={k:2d} -> Inércia={inerc:8.1f} | Silhueta={sil:.4f} | DB={db:.4f}")

print("\n--- LaTeX: tab:centroides ---")
for c in range(K_CLUSTERS):
    sub = df[df["Cluster_KMeans"] == c]
    pos_pred = sub["Pos"].mode().iloc[0] if not sub["Pos"].empty else "-"
    vals = [fmt_br(sub[col].mean(), 2) for col in COLUNAS_BASE_6D]
    print(f"Grupo {c + 1} & {len(sub)} & " + " & ".join(vals) + f" & {pos_pred} \\\\")

# ==============================================================================
# 3. CONCORDÂNCIA ENTRE MÉTRICAS DE PROXIMIDADE (Item 25 - Seção 5.2)
# ==============================================================================
def avaliar_ancora(alvo_id, cols_sc, amps, temporada_resultado="2025-2026", top_n=10):
    linha_alvo = df[df["Jogador_Temporada"] == alvo_id].iloc[0]
    cluster_alvo = linha_alvo["Cluster_KMeans"]
    nome_puro = linha_alvo["Player"]

    candidatos = df[
        (df["Cluster_KMeans"] == cluster_alvo)
        & (df["Season"] == temporada_resultado)
        & (df["Jogador_Temporada"] != alvo_id)
        & (df["Player"] != nome_puro)
    ].copy()

    vetor_alvo = linha_alvo[cols_sc].values.astype(float).reshape(1, -1)
    matriz_cand = candidatos[cols_sc].values.astype(float)

    scores = {
        "Cosseno": calcular_cosseno(vetor_alvo, matriz_cand),
        "Pearson": calcular_pearson(vetor_alvo, matriz_cand),
        "Euclidiana ($L_2$)": calcular_euclidiana(vetor_alvo, matriz_cand),
        "Manhattan ($L_1$)": calcular_manhattan(vetor_alvo, matriz_cand),
        "Gower": calcular_gower(vetor_alvo, matriz_cand, amps),
    }

    rankings = {}
    for nome, vals in scores.items():
        candidatos[nome] = vals
        top_df = candidatos.sort_values(by=nome, ascending=False).head(top_n)
        rankings[nome] = list(top_df["Player"])

    base_top = set(rankings["Cosseno"])
    metricas_res = {}
    for nome in scores:
        comp_top = set(rankings[nome])
        overlap = len(base_top.intersection(comp_top)) / top_n * 100
        rho, _ = spearmanr(scores["Cosseno"], scores[nome])
        metricas_res[nome] = (overlap, rho, rankings[nome])
    return metricas_res


mbappe_matches = df[
    df["Player"].str.contains("Mbapp", na=False) & (df["Season"] == "2017-2018")
]["Jogador_Temporada"]
alvo_mbappe = mbappe_matches.iloc[0] if not mbappe_matches.empty else df["Jogador_Temporada"].iloc[0]
res_mbappe = avaliar_ancora(alvo_mbappe, cols_scaled_10d, amplitudes_10d)

# 30 âncoras distribuídos entre os agrupamentos (2017-2024)
rng = np.random.default_rng(42)
df_hist = df[df["Season"] != "2025-2026"]
ancoras_30 = []
for c in range(K_CLUSTERS):
    sub_c = df_hist[df_hist["Cluster_KMeans"] == c]["Jogador_Temporada"].values
    n_amostra = min(4, len(sub_c))
    ancoras_30.extend(rng.choice(sub_c, size=n_amostra, replace=False))
ancoras_30 = ancoras_30[:30]

acumulado = {
    m: {"overlap": [], "rho": []}
    for m in ["Pearson", "Euclidiana ($L_2$)", "Manhattan ($L_1$)", "Gower"]
}
for anc in ancoras_30:
    r = avaliar_ancora(anc, cols_scaled_10d, amplitudes_10d)
    for m in acumulado:
        acumulado[m]["overlap"].append(r[m][0])
        acumulado[m]["rho"].append(r[m][1])

print("\n" + "=" * 80)
print("3. CONCORDÂNCIA ENTRE MÉTRICAS (Item 25 - Seção 5.2)")
print("=" * 80)
print(f"--- LaTeX: tab:benchmark_mbappe ({alvo_mbappe}) ---")
for m, (ov, rho, top_list) in res_mbappe.items():
    top3_str = ", ".join(top_list[:3])
    print(f"{m} & {fmt_br(ov, 1)}\\% & {fmt_br(rho, 3)} & {top3_str} \\\\")

print(f"\n--- LaTeX: tab:concordancia (N = {len(ancoras_30)} âncoras) ---")
mapa_nomes_tab = {
    "Pearson": "Correlação de Pearson",
    "Euclidiana ($L_2$)": "Distância Euclidiana ($L_2$)",
    "Manhattan ($L_1$)": "Distância de Manhattan ($L_1$)",
    "Gower": "Índice de Gower",
}
for m, label_m in mapa_nomes_tab.items():
    ov_m, ov_s = np.mean(acumulado[m]["overlap"]), np.std(acumulado[m]["overlap"])
    rh_m, rh_s = np.mean(acumulado[m]["rho"]), np.std(acumulado[m]["rho"])
    print(f"{label_m} & {fmt_br(ov_m, 1)} $\\pm$ {fmt_br(ov_s, 1)} & {fmt_br(rh_m, 3)} $\\pm$ {fmt_br(rh_s, 3)} \\\\")

# ==============================================================================
# 4. AUTORRECUPERAÇÃO ENTRE TEMPORADAS CONSECUTIVAS (Item 27 - Seção 5.3)
# ==============================================================================
temporadas_ord = sorted(df["Season"].unique())
pares_consecutivos = []
for idx in range(len(temporadas_ord) - 1):
    t_atual = temporadas_ord[idx]
    t_prox = temporadas_ord[idx + 1]
    df_t = df[df["Season"] == t_atual]
    df_t1 = df[df["Season"] == t_prox]
    comuns = pd.merge(
        df_t[["Player", "Squad", "Jogador_Temporada", "Cluster_KMeans"]],
        df_t1[["Player", "Squad", "Jogador_Temporada"]],
        on=["Player", "Squad"],
        suffixes=("_t", "_t1"),
    )
    for _, row in comuns.iterrows():
        pares_consecutivos.append((t_atual, t_prox, row["Jogador_Temporada_t"], row["Jogador_Temporada_t1"]))

print("\n" + "=" * 80)
print("4. AUTORRECUPERAÇÃO ENTRE TEMPORADAS CONSECUTIVAS (Item 27 - Seção 5.3)")
print("=" * 80)
print(f"Total de pares mesmo atleta / mesmo clube em temporadas consecutivas: {len(pares_consecutivos)}")


def rodar_autorrecuperacao(cols_sc, amps, restringir_cluster=True):
    metricas_nomes = ["Cosseno", "Pearson", "Euclidiana", "Manhattan", "Gower"]
    hits10 = {m: [] for m in metricas_nomes}
    mrrs = {m: [] for m in metricas_nomes}

    por_temporada = {t: df[df["Season"] == t] for t in temporadas_ord}
    idx_alvo_map = df.set_index("Jogador_Temporada")

    for _, t_prox, id_t, id_t1 in pares_consecutivos:
        linha_t = idx_alvo_map.loc[id_t]
        cand = por_temporada[t_prox]
        if restringir_cluster:
            cand = cand[cand["Cluster_KMeans"] == linha_t["Cluster_KMeans"]]
        if cand.empty or id_t1 not in cand["Jogador_Temporada"].values:
            for m in metricas_nomes:
                hits10[m].append(0.0)
                mrrs[m].append(0.0)
            continue

        v_alvo = linha_t[cols_sc].values.astype(float).reshape(1, -1)
        m_cand = cand[cols_sc].values.astype(float)
        ids_cand = cand["Jogador_Temporada"].values

        scores = {
            "Cosseno": calcular_cosseno(v_alvo, m_cand),
            "Pearson": calcular_pearson(v_alvo, m_cand),
            "Euclidiana": calcular_euclidiana(v_alvo, m_cand),
            "Manhattan": calcular_manhattan(v_alvo, m_cand),
            "Gower": calcular_gower(v_alvo, m_cand, amps),
        }

        for m, sc in scores.items():
            ordem = np.argsort(-sc)
            ids_ordenados = ids_cand[ordem]
            pos = int(np.where(ids_ordenados == id_t1)[0][0]) + 1
            hits10[m].append(100.0 if pos <= 10 else 0.0)
            mrrs[m].append(1.0 / pos)

    return {
        m: (float(np.mean(hits10[m])), float(np.mean(mrrs[m])))
        for m in metricas_nomes
    }


res_com_cluster = rodar_autorrecuperacao(cols_scaled_10d, amplitudes_10d, restringir_cluster=True)
res_sem_cluster = rodar_autorrecuperacao(cols_scaled_10d, amplitudes_10d, restringir_cluster=False)
res_6d_com_cluster = rodar_autorrecuperacao(cols_scaled_6d, amplitudes_6d, restringir_cluster=True)
res_6d_sem_cluster = rodar_autorrecuperacao(cols_scaled_6d, amplitudes_6d, restringir_cluster=False)

print("\n--- LaTeX: tab:autorrecuperacao (Perfil 10D) ---")
nomes_aut = [
    ("Similaridade de Cosseno", "Cosseno"),
    ("Correlação de Pearson", "Pearson"),
    ("Distância Euclidiana", "Euclidiana"),
    ("Distância de Manhattan", "Manhattan"),
    ("Índice de Gower", "Gower"),
]
for label_m, chave in nomes_aut:
    r10_c, mrr_c = res_com_cluster[chave]
    r10_s, mrr_s = res_sem_cluster[chave]
    print(f"{label_m} & {fmt_br(r10_c, 1)} & {fmt_br(mrr_c, 3)} & {fmt_br(r10_s, 1)} & {fmt_br(mrr_s, 3)} \\\\")

print("\n--- Ablação Cosseno: Vetor Base 6D vs Perfil Funcional 10D ---")
print(
    f"Vetor base (6 métricas) -> Com cluster: Recall@10={fmt_br(res_6d_com_cluster['Cosseno'][0], 1)}%, "
    f"MRR={fmt_br(res_6d_com_cluster['Cosseno'][1], 3)} | "
    f"Sem cluster: Recall@10={fmt_br(res_6d_sem_cluster['Cosseno'][0], 1)}%, "
    f"MRR={fmt_br(res_6d_sem_cluster['Cosseno'][1], 3)}"
)
print(
    f"Perfil funcional (10D)  -> Com cluster: Recall@10={fmt_br(res_com_cluster['Cosseno'][0], 1)}%, "
    f"MRR={fmt_br(res_com_cluster['Cosseno'][1], 3)} | "
    f"Sem cluster: Recall@10={fmt_br(res_sem_cluster['Cosseno'][0], 1)}%, "
    f"MRR={fmt_br(res_sem_cluster['Cosseno'][1], 3)}"
)

# ==============================================================================
# 5. BUSCAS TRANS-TEMPORAIS COM JOGADORES-ÂNCORA (Item 28 - Seção 5.4)
# ==============================================================================
def escolher_ancora_pos(season_str, pos_substr, preferido=None):
    sub = df[df["Season"] == season_str]
    if preferido:
        m = sub[sub["Player"].str.contains(preferido, na=False)]
        if not m.empty:
            return m["Jogador_Temporada"].iloc[0]
    sub_pos = sub[sub["Pos"].str.contains(pos_substr, na=False)].sort_values(by="Indice_Producao", ascending=False)
    return sub_pos["Jogador_Temporada"].iloc[0]


ancoras_tt = [
    escolher_ancora_pos("2017-2018", "FW", "Mbapp"),
    escolher_ancora_pos("2019-2020", "MF", "De Bruyne"),
    escolher_ancora_pos("2021-2022", "DF", "van Dijk"),
]

print("\n" + "=" * 80)
print("5. BUSCAS TRANS-TEMPORAIS COM JOGADORES-ÂNCORA (Item 28 - Seção 5.4)")
print("=" * 80)
print("--- LaTeX: tab:transtemporal ---")
rng_base = np.random.default_rng(42)

for anc_id in ancoras_tt:
    linha_a = df[df["Jogador_Temporada"] == anc_id].iloc[0]
    top10_df, _ = buscar_similares_hibrido(df, alvo_id=anc_id, top_n=10)
    media_top10 = top10_df["Similaridade (%)"].mean()
    desvio_top10 = top10_df["Similaridade (%)"].std()

    # Linha de base: 100 sorteios de 10 candidatos aleatórios no mesmo agrupamento em 2025-2026
    cand_cluster = df[
        (df["Cluster_KMeans"] == linha_a["Cluster_KMeans"])
        & (df["Season"] == "2025-2026")
        & (df["Player"] != linha_a["Player"])
    ]
    v_a = linha_a[cols_scaled_10d].values.astype(float).reshape(1, -1)
    sims_todos = cosine_similarity(v_a, cand_cluster[cols_scaled_10d].values.astype(float))[0] * 100
    medias_rand = [
        np.mean(rng_base.choice(sims_todos, size=min(10, len(sims_todos)), replace=False))
        for _ in range(100)
    ]
    linha_base = float(np.mean(medias_rand))

    temp_fmt = linha_a["Season"].replace("-", "/")
    print(
        f"{linha_a['Player']} & {temp_fmt} & {fmt_br(media_top10, 1)} & "
        f"{fmt_br(desvio_top10, 2)} & {fmt_br(linha_base, 1)} \\\\"
    )

# ==============================================================================
# 6. RESTRIÇÕES ECONÔMICAS - TVF E IPS (Item 29 - Seção 5.5)
# ==============================================================================
print("\n" + "=" * 80)
print("6. SIMULAÇÃO DE RESTRIÇÃO ECONÔMICA - TVF E IPS (Item 29 - Seção 5.5)")
print("=" * 80)

# Seleciona até 5 jogadores-âncora de alto valor de mercado em 2025-2026 (ou âncoras históricos)
top_caros = (
    df_2526[df_2526["Valor_Mercado_M"].notna()]
    .sort_values(by="Valor_Mercado_M", ascending=False)
    .drop_duplicates(subset=["Cluster_KMeans"])
    .head(5)["Jogador_Temporada"]
    .tolist()
)
if alvo_mbappe not in top_caros:
    top_caros = [alvo_mbappe] + top_caros[:4]

tetos = [60.0, 25.0, 10.0]
ips_acumulado = {t: [] for t in tetos}
tvf_total = []

print("--- LaTeX: tab:ips ---")
for anc_id in top_caros:
    linha_a = df[df["Jogador_Temporada"] == anc_id].iloc[0]
    base_df, _ = buscar_similares_hibrido(df, alvo_id=anc_id, orcamento_max=None, top_n=10)
    m_base = base_df["Similaridade (%)"].mean()

    medias_tetos = []
    for t in tetos:
        filt_df, _ = buscar_similares_hibrido(df, alvo_id=anc_id, orcamento_max=t, top_n=10)
        if filt_df.empty:
            medias_tetos.append("-")
            continue
        viol = int((filt_df["Valor_Mercado_M"] > t).sum())
        tvf_total.append(viol / len(filt_df) * 100)
        m_t = filt_df["Similaridade (%)"].mean()
        ips_acumulado[t].append(m_base - m_t)
        medias_tetos.append(fmt_br(m_t, 1))

    nome_exib = f"{linha_a['Player']} ({linha_a['Season'].replace('-', '/')})"
    print(f"{nome_exib} & {fmt_br(m_base, 1)} & " + " & ".join(medias_tetos) + " \\\\")

ips_medios = [fmt_br(np.mean(ips_acumulado[t]), 2) if ips_acumulado[t] else "-" for t in tetos]
print("\\midrule")
print("IPS médio (p.p.) & -- & " + " & ".join(ips_medios) + " \\\\")
print(f"\nTVF máxima observada em todas as simulações: {fmt_br(max(tvf_total) if tvf_total else 0.0, 1)}%")