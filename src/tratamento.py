"""Mostra o efeito do tratamento dos espectros (etapa: `python main.py tratamento`).

Só treino. O tratamento em si é aplicado dentro do Pipeline de cada modelo
(src/models/__init__.py); aqui ele é apenas visualizado e medido.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from src import config
from src.data import carregar_treino
from src.models import FATOR_REAMOSTRAGEM
from src.preprocessing import EscalaGlobal, ExcluirFaixas, Reamostrar

COR = {0: "#2a7fb8", 1: "#d9541e"}
DIR = config.RAIZ / "reports" / "tratamento"


def executar() -> dict:
    X, y, ids, wn = carregar_treino()
    DIR.mkdir(parents=True, exist_ok=True)
    ex = ExcluirFaixas(wn, config.FAIXAS_EXCLUIDAS).fit(X)   # etapa 1 do tratamento
    X1, wn1 = ex.transform(X), ex.transform(wn[None, :])[0]
    red = Reamostrar(FATOR_REAMOSTRAGEM).fit_transform(X1)
    wn_red = Reamostrar(FATOR_REAMOSTRAGEM).fit_transform(wn1[None, :])[0]
    final = EscalaGlobal().fit(red).transform(red)

    # perda de informação da reamostragem: o quanto da variância do espectro é recuperada
    # ao repetir cada ponto médio de volta ao tamanho original
    rec = np.repeat(red, FATOR_REAMOSTRAGEM, axis=1)
    n = rec.shape[1]
    r2 = 1 - ((X1[:, :n] - rec) ** 2).sum() / ((X1[:, :n] - X1[:, :n].mean(0)) ** 2).sum()

    res = {
        "pontos_originais": int(X.shape[1]), "faixas_excluidas_cm1": config.FAIXAS_EXCLUIDAS,
        "pontos_apos_exclusao": int(X1.shape[1]), "pontos_apos_reamostragem": int(red.shape[1]),
        "passo_original_cm1": float(np.diff(wn).mean()), "passo_apos_reamostragem_cm1": float(np.diff(wn_red).mean()),
        "r2_reamostragem": float(r2),
        "auc_amplitude_global": float(roc_auc_score(y, X.std(1))),   # a amplitude sozinha separa as classes?
        "entrada_final_das_redes": {"media": float(final.mean()), "desvio": float(final.std()),
                                    "min": float(final.min()), "max": float(final.max())},
        "removido": {"amostras": 0, "colunas": 0, "motivo": "sem nulos, duplicatas exatas ou colunas constantes"},
    }

    rng = np.random.default_rng(config.SEMENTE)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], 4, replace=False) for c in (0, 1)])
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for i in idx:
        for a, d, w in ((ax[0], X[i], wn), (ax[1], final[i], wn_red)):
            a.plot(w, d, color=COR[y[i]], lw=0.6, alpha=0.8)
    for a, t in zip(ax, ("1. Bruto", f"2. Após exclusão da faixa, reamostragem (÷{FATOR_REAMOSTRAGEM}) e escala global — entrada dos modelos")):
        a.set_title(t, fontsize=10); a.invert_xaxis()
    ax[1].set_xlabel("Número de onda (cm$^{-1}$)")
    ax[0].plot([], [], color=COR[0], label="Controle"); ax[0].plot([], [], color=COR[1], label="Diabetes"); ax[0].legend()
    fig.tight_layout(); fig.savefig(DIR / "08_antes_depois.png", dpi=130); plt.close(fig)

    (DIR / "resumo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
