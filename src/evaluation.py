"""Validação cruzada estratificada REPETIDA, igual para todos os modelos (mesmos folds).

Só o conjunto de treino é usado. Guarda as previsões fora-da-dobra (OOF) para
comparar modelos e montar o ensemble sem retreinar.
"""
import json
import time
from functools import lru_cache

import numpy as np
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

from src import config
from src.data import carregar_treino, grupos


@lru_cache(maxsize=None)
def _folds(repeticoes, semente):
    """Folds (treino, validação) de todas as repetições: os MESMOS para todos os modelos e para o ensemble.
    Com config.FOLDS_POR_GRUPO, cada grupo de espectros quase idênticos cai inteiro num fold só (StratifiedGroupKFold)."""
    X, y, _, _ = carregar_treino()
    if not config.FOLDS_POR_GRUPO:
        return list(RepeatedStratifiedKFold(n_splits=config.N_FOLDS, n_repeats=repeticoes,
                                            random_state=semente).split(X, y))
    g = grupos(X)
    folds = [f for r in range(repeticoes)
             for f in StratifiedGroupKFold(config.N_FOLDS, shuffle=True, random_state=semente + r).split(X, y, g)]
    assert all(not set(g[tr]) & set(g[va]) for tr, va in folds), "um grupo ficou no treino e na validação"
    return folds


def folds(y, repeticoes, semente=None):
    f = _folds(repeticoes, config.SEMENTE if semente is None else semente)
    assert len(y) == len(f[0][0]) + len(f[0][1]), "os folds valem só para o treino completo"
    return f


def _metricas(y, p):
    pred = (p > 0.5).astype(int)
    return {"f1_macro": f1_score(y, pred, average="macro"), "auc": roc_auc_score(y, p),
            "recall_diabetes": recall_score(y, pred, pos_label=1), "recall_controle": recall_score(y, pred, pos_label=0),
            "acuracia": float((pred == y).mean())}


def resumir(lista):
    return {k: {"media": float(np.mean([m[k] for m in lista])), "desvio": float(np.std([m[k] for m in lista]))}
            for k in lista[0]}


def validar(nome, fabrica, X, y, repeticoes=3, salvar=True, semente=None, verbose=True, relatorio=True):
    oof = np.zeros((repeticoes, len(y)))
    por_fold, t0 = [], time.time()
    for i, (tr, va) in enumerate(folds(y, repeticoes, semente)):
        modelo = fabrica().fit(X[tr], y[tr])
        oof[i // config.N_FOLDS, va] = modelo.predict_proba(X[va])[:, 1]
        por_fold.append(_metricas(y[va], oof[i // config.N_FOLDS, va]))
        if verbose:
            print(f"  [{nome}] fold {i + 1}/{repeticoes * config.N_FOLDS}  F1={por_fold[-1]['f1_macro']:.3f}  "
                  f"AUC={por_fold[-1]['auc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    res = {"modelo": nome, "repeticoes": repeticoes, "segundos": round(time.time() - t0),
           "folds": "agrupados" if config.FOLDS_POR_GRUPO else "estratificados", "validacao_cruzada": resumir(por_fold)}
    if salvar:
        config.DIR_ARTEFATOS.mkdir(parents=True, exist_ok=True); config.DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
        np.save(config.DIR_ARTEFATOS / f"oof_{nome}.npy", oof)
        if relatorio:
            (config.DIR_RELATORIOS / f"{nome}_metricas.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    return res


def avaliar_ensemble(nomes, y, semente=None):
    """Média das probabilidades OOF dos modelos (mesmos folds e repetições)."""
    oofs = np.stack([np.load(config.DIR_ARTEFATOS / f"oof_{n}.npy") for n in nomes])   # (modelos, rep, n)
    prob = oofs.mean(0)
    por_fold = [_metricas(y[va], prob[i // config.N_FOLDS, va]) for i, (_, va) in enumerate(folds(y, prob.shape[0], semente))]
    return {"modelo": "ensemble(" + "+".join(nomes) + ")", "validacao_cruzada": resumir(por_fold)}
