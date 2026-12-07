"""Estabilidade do ranking: quanto da escolha "melhor modelo/ensemble" é sorte da partição dos folds?

A validação oficial usa UMA partição (semente 42). Com 247 combinações, a melhor delas é em parte sorte
(maldição do vencedor). Aqui cada modelo é revalidado em outras partições (sementes), com os mesmos dados de
treino, e as combinações são ranqueadas pela média entre partições. A escolha deixa de depender de uma só.
Limite: isso elimina a sorte da PARTIÇÃO, não a da AMOSTRA (os mesmos 624 pacientes/espectros).
"""
import itertools

import numpy as np
import pandas as pd

from src import config
from src.evaluation import avaliar_ensemble, validar


def executar(modelos, fab, X, y, sementes, sufixo=""):
    oficial = config.SEMENTE
    faltam = [n for n in modelos if not (config.DIR_ARTEFATOS / f"oof_{n}{sufixo}.npy").exists()]
    if faltam:
        raise SystemExit(f"Falta o resultado oficial (semente {oficial}) de: {', '.join(faltam)}. Rode antes: python main.py tudo")
    for s in sementes:                                   # 1) revalida cada modelo em novas partições (retomável)
        for n in modelos:
            if (config.DIR_ARTEFATOS / f"oof_{n}{sufixo}_s{s}.npy").exists():
                print(f"[semente {s}] {n}: já existe, pulando", flush=True)
                continue
            r = validar(f"{n}{sufixo}_s{s}", fab[n], X, y, repeticoes=3, semente=s, relatorio=False, verbose=False)
            print(f"[semente {s}] {n:<13} F1={r['validacao_cruzada']['f1_macro']['media']:.3f} ({r['segundos']}s)", flush=True)

    todas = [oficial] + list(sementes)                  # 2) todas as combinações (inclusive modelos sozinhos)
    linhas = []
    for k in range(1, len(modelos) + 1):
        for c in itertools.combinations(modelos, k):
            por = {}
            for s in todas:
                nomes = [f"{n}{sufixo}" if s == oficial else f"{n}{sufixo}_s{s}" for n in c]
                por[s] = avaliar_ensemble(nomes, y, semente=s)["validacao_cruzada"]
            f1 = np.array([por[s]["f1_macro"]["media"] for s in todas])
            linhas.append({"combinacao": "+".join(c), "n": k, "f1_oficial": f1[0], "f1_outras": f1[1:].mean(),
                           "f1_media": f1.mean(), "f1_dp_entre_particoes": f1.std(),
                           "f1_dp_folds": float(np.mean([por[s]["f1_macro"]["desvio"] for s in todas])),
                           "auc": float(np.mean([por[s]["auc"]["media"] for s in todas])),
                           "recall_diabetes": float(np.mean([por[s]["recall_diabetes"]["media"] for s in todas])),
                           "recall_controle": float(np.mean([por[s]["recall_controle"]["media"] for s in todas]))})
    df = pd.DataFrame(linhas).sort_values(["f1_media", "auc"], ascending=False)
    config.DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DIR_RELATORIOS / f"estabilidade{sufixo}.csv", index=False)
    fmt = lambda v: f"{v:.3f}"

    print(f"\n{len(df)} combinações x {len(todas)} partições (sementes {todas}). Top 10 pela MÉDIA entre partições:")
    print(df.head(10).drop(columns=["recall_diabetes"]).to_string(index=False, float_format=fmt))

    d2 = df[df.n >= 2]
    top_of = d2.sort_values("f1_oficial", ascending=False).head(10)
    print(f"\nMaldição do vencedor: as 10 melhores combinações na partição oficial valiam F1 {top_of.f1_oficial.mean():.3f} "
          f"ali e valem {top_of.f1_outras.mean():.3f} nas outras partições (queda {top_of.f1_oficial.mean() - top_of.f1_outras.mean():.3f}).")
    unico = df[df.n == 1].iloc[0]
    print(f"Melhor modelo sozinho: {unico.combinacao} (F1 médio {unico.f1_media:.3f}).")

    melhor = d2.iloc[0]
    limite = melhor.f1_media - float(d2.f1_dp_folds.median())          # critério de empate do projeto: desvio entre folds
    empatadas = d2[d2.f1_media >= limite].sort_values(["n", "f1_media"], ascending=[True, False])
    rec = empatadas.iloc[0]
    print(f"\nMelhor ensemble pela média: {melhor.combinacao} (F1 {melhor.f1_media:.3f}). "
          f"Empatadas (dentro de {d2.f1_dp_folds.median():.3f}): {len(empatadas)} combinações.")
    print(f"Recomendada (a menor das empatadas, em desempate a de maior F1): {rec.combinacao}  "
          f"F1 {rec.f1_media:.3f} | AUC {rec.auc:.3f} | recall diabetes {rec.recall_diabetes:.3f} | controle {rec.recall_controle:.3f}")
    print(f"Tabela completa: {config.DIR_RELATORIOS / f'estabilidade{sufixo}.csv'}")
