"""Análise exploratória dos espectros (etapa do pipeline: `python main.py eda`).

Gera, em reports/eda/: figuras (.png), resumo.json e resumo_por_amostra.csv.
Usa SOMENTE o conjunto de treino. O conjunto de teste não é lido aqui (regra do
enunciado: o teste não entra em nenhuma etapa de treino ou validação).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from src import config
from src.data import carregar_treino, validar
from src.preprocessing import SNV

COR = {0: "#2a7fb8", 1: "#d9541e"}

# Regiões do infravermelho médio citadas na literatura (referência geral, NÃO verificada nesta base)
REGIOES = [
    (1000, 1200, "C-O / carboidratos"),
    (1480, 1600, "Amida II"),
    (1600, 1700, "Amida I"),
    (2800, 3000, "C-H alifático"),
    (3200, 3500, "O-H / N-H"),
]


def _salvar(fig, nome):
    config.DIR_EDA.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.DIR_EDA / nome, dpi=130)
    plt.close(fig)


def _marcar_regioes(ax):
    for lo, hi, nome in REGIOES:
        ax.axvspan(lo, hi, color="grey", alpha=0.08)
        ax.text((lo + hi) / 2, ax.get_ylim()[1], nome, rotation=90, va="top", ha="center", fontsize=6, color="grey")


def executar() -> dict:
    Xtr, y, ids, wn = carregar_treino()
    res = {"integridade": validar(Xtr, wn)}

    # ---- 1. Classes e valores globais
    cont = pd.Series(y).value_counts().sort_index()
    res["classes"] = {config.NOMES_CLASSES[k]: int(v) for k, v in cont.items()}
    res["valores"] = {"min": float(Xtr.min()), "max": float(Xtr.max()), "media": float(Xtr.mean()),
                      "negativos_%": float((Xtr < 0).mean() * 100)}
    res["correlacao_id_classe"] = float(np.corrcoef(ids, y)[0, 1])

    fig, ax = plt.subplots(figsize=(3.6, 3))
    ax.bar([config.NOMES_CLASSES[k] for k in cont.index], cont.values, color=[COR[k] for k in cont.index])
    for i, v in enumerate(cont.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_ylabel("Espectros no treino"); ax.set_title("Balanceamento das classes")
    _salvar(fig, "01_classes.png")

    # ---- 2. Espectro médio por classe (±1 desvio) e diferença
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for c in (0, 1):
        m, s = Xtr[y == c].mean(0), Xtr[y == c].std(0)
        a1.plot(wn, m, color=COR[c], lw=1, label=config.NOMES_CLASSES[c])
        a1.fill_between(wn, m - s, m + s, color=COR[c], alpha=0.15)
    a1.set_ylabel("Intensidade"); a1.legend(); a1.set_title("Espectro médio por classe (faixa = ±1 desvio-padrão)")
    dif = Xtr[y == 1].mean(0) - Xtr[y == 0].mean(0)
    a2.plot(wn, dif, color="black", lw=1); a2.axhline(0, color="grey", lw=0.5)
    a2.set_ylabel("Diabetes − Controle"); a2.set_xlabel("Número de onda (cm$^{-1}$)")
    a2.set_title("Diferença entre os espectros médios")
    for a in (a1, a2):
        a.invert_xaxis()
    _marcar_regioes(a1)
    _salvar(fig, "02_espectro_medio_por_classe.png")

    # ---- 3. Amostras individuais (aleatórias, semente fixa)
    rng = np.random.default_rng(config.SEMENTE)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    for c, ax in zip((0, 1), axes):
        for i in rng.choice(np.where(y == c)[0], 8, replace=False):
            ax.plot(wn, Xtr[i], lw=0.6, alpha=0.8)
        ax.set_title(f"8 espectros aleatórios — {config.NOMES_CLASSES[c]}"); ax.invert_xaxis()
        ax.set_xlabel("Número de onda (cm$^{-1}$)")
    _salvar(fig, "03_amostras.png")

    # ---- 4. Intensidade global por amostra (possível confundidor)
    resumo = pd.DataFrame({"id": ids, "class": y, "media": Xtr.mean(1), "desvio": Xtr.std(1),
                           "maximo": Xtr.max(1), "area_abs": np.abs(Xtr).sum(1)})
    res["intensidade_por_classe"] = {
        config.NOMES_CLASSES[c]: {k: float(resumo.loc[resumo["class"] == c, k].mean())
                                  for k in ("desvio", "maximo", "area_abs")} for c in (0, 1)}
    res["auc_desvio_global"] = float(roc_auc_score(y, resumo["desvio"]))
    resumo.to_csv(config.DIR_EDA / "resumo_por_amostra.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.hist([resumo.loc[resumo["class"] == c, "desvio"] for c in (0, 1)], bins=30,
            color=[COR[0], COR[1]], label=[config.NOMES_CLASSES[0], config.NOMES_CLASSES[1]])
    ax.set_xlabel("Desvio-padrão do espectro (amplitude global)"); ax.legend()
    ax.set_title(f"Amplitude global por classe (AUC = {res['auc_desvio_global']:.2f})")
    _salvar(fig, "04_amplitude_global.png")

    # ---- 5. Poder discriminante por número de onda (após SNV; AUC univariada)
    Z = SNV().fit_transform(Xtr)
    auc = np.array([roc_auc_score(y, Z[:, j]) for j in range(Z.shape[1])])
    forca = np.abs(auc - 0.5) + 0.5
    top = np.argsort(forca)[::-1][:10]
    res["top_numeros_de_onda_auc_univariada"] = [{"cm-1": float(wn[j]), "auc": float(forca[j])} for j in top]
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.plot(wn, forca, color="black", lw=0.8); ax.axhline(0.5, color="grey", lw=0.5)
    ax.set_ylabel("AUC univariada (≥0.5)"); ax.set_xlabel("Número de onda (cm$^{-1}$)"); ax.invert_xaxis()
    ax.set_title("Onde o sinal separa as classes (após SNV, só treino)"); _marcar_regioes(ax)
    _salvar(fig, "05_auc_por_numero_de_onda.png")

    # ---- 6. PCA (ajustado e projetado só no treino)
    pca = PCA(n_components=10, random_state=config.SEMENTE).fit(Z)
    Ptr = pca.transform(Z)
    res["pca_variancia_explicada_10cp"] = [round(float(v), 4) for v in pca.explained_variance_ratio_]
    res["pca_acumulada_10cp"] = float(pca.explained_variance_ratio_.sum())
    res["auc_cp_vs_classe"] = {f"PC{i+1}": float(max(roc_auc_score(y, Ptr[:, i]), 1 - roc_auc_score(y, Ptr[:, i])))
                               for i in range(5)}
    fig, ax = plt.subplots(figsize=(6, 5))
    for c in (0, 1):
        ax.scatter(Ptr[y == c, 0], Ptr[y == c, 1], s=10, color=COR[c], alpha=0.6, label=config.NOMES_CLASSES[c])
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend(fontsize=8); ax.set_title("PCA dos espectros de treino (SNV)")
    _salvar(fig, "06_pca.png")

    # ---- 7. Quase-duplicatas no treino: risco de vazamento na validação cruzada
    Zn = (Z - Z.mean(1, keepdims=True)) / Z.std(1, keepdims=True)
    C = (Zn @ Zn.T) / Zn.shape[1]; np.fill_diagonal(C, -1)
    viz = C.max(1)
    lim = config.LIMIAR_QUASE_DUPLICATA
    res["vizinho_mais_proximo"] = {
        "mediana_correlacao": float(np.median(viz)),
        "pares_acima_do_limiar": int((np.triu(C > lim)).sum()),
        "frac_com_vizinho_acima_do_limiar": float((viz > lim).mean()),
        "vizinho_mais_proximo_tem_mesma_classe": float((y[C.argmax(1)] == y).mean()),
    }
    n_comp, rotulos = connected_components(C > lim, directed=False)
    tam = np.bincount(rotulos)
    res["grupos_por_similaridade"] = {"limiar": lim, "n_grupos": int(n_comp), "maior_grupo": int(tam.max()),
                                      "grupos_unitarios": int((tam == 1).sum())}
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.hist(viz, bins=40, color="#555")
    ax.axvline(lim, color="red", ls="--", lw=0.8); ax.set_xlabel("Correlação com o vizinho mais próximo (treino)")
    ax.set_title("Espectros quase idênticos?"); _salvar(fig, "07_vizinho_mais_proximo.png")

    config.DIR_EDA.mkdir(parents=True, exist_ok=True)
    (config.DIR_EDA / "resumo.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res
