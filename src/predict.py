"""Treino final (com TODO o treino) e previsões do teste / conjunto externo.

O teste só entra aqui, para PREVER; nunca para treinar ou validar. Com vários modelos,
as probabilidades são promediadas (ensemble). Saídas em submissions/ (fora do Git).
"""
import numpy as np
import pandas as pd

from src import config
from src.data import carregar_teste, carregar_treino, checar_eixo
from src.models import fabricas


def prever(nomes, n_sementes=5, epocas=60, dispositivo="auto", tabpfn_pca=50, hp=None, sufixo=""):
    X, y, _, wn = carregar_treino()
    Xte, ids, wn_te = carregar_teste()
    checar_eixo(wn, wn_te)
    sementes = tuple([42, 101, 202, 303, 404, 505, 606, 707, 808, 909][:n_sementes])
    fab = fabricas(epocas=epocas, sementes=sementes, dispositivo=dispositivo, tabpfn_pca=tabpfn_pca, hp=hp)
    probs = {}
    for n in nomes:
        print(f"Treinando {n} com todo o treino ({len(y)} espectros)...", flush=True)
        probs[n] = fab[n]().fit(X, y).predict_proba(Xte)[:, 1]
    p = np.mean(list(probs.values()), axis=0)

    modelo = "+".join(nomes) + sufixo
    molde = pd.read_csv(config.ARQ_TEMPLATE)
    if set(molde[config.COL_ID]) != set(ids):
        raise ValueError("Os ids do template de submissão não coincidem com os do teste.")
    config.DIR_SUBMISSOES.mkdir(exist_ok=True)
    tabela = pd.DataFrame({config.COL_ID: ids, "prob_diabetes": p, config.COL_ALVO: (p > 0.5).astype(int)})
    tabela = tabela.set_index(config.COL_ID).loc[molde[config.COL_ID]].reset_index()   # ordem do template
    arq = config.DIR_SUBMISSOES / f"submission_{modelo}.csv"
    tabela[[config.COL_ID, config.COL_ALVO]].to_csv(arq, index=False)
    tabela.to_csv(config.DIR_SUBMISSOES / f"probabilidades_{modelo}.csv", index=False)
    print(f"\nSubmissão salva em {arq}")
    print(f"  linhas: {len(tabela)} | previstos diabetes: {tabela[config.COL_ALVO].mean():.1%} "
          f"(no treino: {y.mean():.1%})")
    return tabela
