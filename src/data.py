"""Leitura dos espectros. Cada linha é um espectro; cada coluna numérica é um número de onda (cm^-1)."""
import numpy as np
import pandas as pd

from src import config


def carregar_treino():
    """Devolve (X, y, ids, numeros_de_onda). X tem forma (n_amostras, n_pontos)."""
    df = pd.read_csv(config.ARQ_TREINO)
    y = df[config.COL_ALVO].to_numpy(dtype=int)
    ids = df[config.COL_ID].to_numpy()
    espectros = df.drop(columns=[config.COL_ID, config.COL_ALVO])
    return espectros.to_numpy(dtype=float), y, ids, espectros.columns.astype(float).to_numpy()


def carregar_teste():
    """Devolve (X, ids, numeros_de_onda). O teste não tem rótulo."""
    df = pd.read_csv(config.ARQ_TESTE)
    ids = df[config.COL_ID].to_numpy()
    espectros = df.drop(columns=[config.COL_ID])
    return espectros.to_numpy(dtype=float), ids, espectros.columns.astype(float).to_numpy()


def carregar_eixo():
    """Só os números de onda (lê apenas o cabeçalho do CSV de treino)."""
    return pd.read_csv(config.ARQ_TREINO, nrows=0).columns.drop([config.COL_ID, config.COL_ALVO]).astype(float).to_numpy()


def grupos(X):
    """Rótulo de grupo por espectro: correlação > config.LIMIAR_GRUPO_CV (após SNV) põe dois espectros no mesmo grupo,
    inclusive em cadeia (A~B e B~C). Não usa rótulos de classe."""
    from scipy.sparse.csgraph import connected_components
    from src.preprocessing import SNV
    Z = SNV().transform(X)
    return connected_components(Z @ Z.T / Z.shape[1] > config.LIMIAR_GRUPO_CV, directed=False)[1]


def validar(Xtr, wn_tr) -> dict:
    """Checagens de integridade do TREINO; devolve um dicionário para o relatório."""
    return {
        "treino_forma": list(Xtr.shape),
        "nulos_treino": int(np.isnan(Xtr).sum()),
        "numero_de_onda_min": float(wn_tr.min()),
        "numero_de_onda_max": float(wn_tr.max()),
        "passo_medio_cm1": float(np.diff(wn_tr).mean()),
        "colunas_constantes": int((Xtr.std(axis=0) == 0).sum()),
        "espectros_duplicados_exatos": int(pd.DataFrame(Xtr).duplicated().sum()),
    }


def checar_eixo(wn_treino, wn_novo):
    """Usada só na hora de PREVER (teste / conjunto externo): confere se as colunas são as mesmas
    do treino. É checagem estrutural; nenhuma estatística do teste é calculada."""
    if len(wn_treino) != len(wn_novo) or not np.allclose(wn_treino, wn_novo):
        raise ValueError("O eixo espectral do arquivo novo difere do usado no treino.")
