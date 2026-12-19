import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def calcular_cosseno(vetor_alvo, matriz_candidatos):
    """Similaridade de Cosseno (métrica principal - foco na proporção angular)."""
    sim = cosine_similarity(vetor_alvo, matriz_candidatos)[0]
    return np.round(sim * 100, 1)


def calcular_euclidiana(vetor_alvo, matriz_candidatos):
    """Distância Euclidiana (L2) convertida para escala percentual [0, 100]."""
    dist = np.linalg.norm(matriz_candidatos - vetor_alvo, axis=1)
    sim = 1.0 / (1.0 + dist)
    return np.round(sim * 100, 1)


def calcular_manhattan(vetor_alvo, matriz_candidatos):
    """Distância de Manhattan (L1) convertida para escala percentual [0, 100]."""
    dist = np.sum(np.abs(matriz_candidatos - vetor_alvo), axis=1)
    sim = 1.0 / (1.0 + dist)
    return np.round(sim * 100, 1)


def calcular_pearson(vetor_alvo, matriz_candidatos):
    """Correlação de Pearson (Cosseno centralizado pela média de cada vetor)."""
    alvo_cent = vetor_alvo - np.mean(vetor_alvo, axis=1, keepdims=True)
    cand_cent = matriz_candidatos - np.mean(matriz_candidatos, axis=1, keepdims=True)
    sim = cosine_similarity(alvo_cent, cand_cent)[0]
    return np.round(sim * 100, 1)


def calcular_gower(vetor_alvo, matriz_candidatos, amplitudes):
    """Índice de Gower para variáveis contínuas normalizadas pela amplitude (R_j)."""
    # Evita divisão por zero caso alguma coluna tenha amplitude nula
    amplitudes_seguras = np.where(amplitudes == 0, 1.0, amplitudes)
    diferencas_norm = np.abs(matriz_candidatos - vetor_alvo) / amplitudes_seguras
    sim = 1.0 - np.mean(diferencas_norm, axis=1)
    return np.round(sim * 100, 1)