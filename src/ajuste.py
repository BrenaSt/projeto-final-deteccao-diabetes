"""Ajuste de hiperparâmetros (python main.py ajustar --modelos logistica|svm_derivada|extratrees|tabpfn|tabicl|cnn1d).

Cuidados contra "ajustar o ruído":
  * usa SEMENTE_AJUSTE (folds diferentes dos da avaliação oficial) e poucas repetições;
  * o padrão do código entra sempre como candidato de referência;
  * só o treino é usado; o teste nunca;
  * um ganho menor que o desvio-padrão entre folds (~0,02 de F1) NÃO é ganho.
Depois de escolher, a avaliação OFICIAL é refeita com `treinar` (semente 42, 3 repetições).
"""
import itertools
import time

import numpy as np
import pandas as pd

from src import config
from src.data import carregar_treino
from src.evaluation import validar
from src.models import fabricas

# Grades revistas para a validação AGRUPADA (os ajustes antigos foram feitos com folds simples, que premiavam o vazamento).
# Cada grade contém o padrão atual do código e valores dos dois lados dele. Tempo por configuração com 1 repetição (5 folds).
GRADES = {
    # Logística (padrão: C 1, SNV, fator 4, sem derivada): regularização, resolução, derivada e peso das classes.
    # O SNV fica sempre ligado (venceu nos ajustes anteriores). 60 combinações, ~1 s cada: rode todas
    "logistica": {"C": [0.1, 0.3, 1.0, 3.0, 10.0], "fator": [2, 4, 8], "derivada": [0, 1], "class_weight": [None, "balanced"]},
    # SVM em derivada (padrão: C 30, 2ª derivada, janela 15, ordem 2, fator 1): regularização, suavização e ordem da derivada.
    # 128 combinações, ~2 s cada: rode todas
    "svm_derivada": {"C": [3.0, 10.0, 30.0, 100.0], "janela": [9, 15, 25, 41], "ordem": [2, 3], "derivada": [1, 2], "fator": [1, 2]},
    # ExtraTrees (padrão: 500 árvores, sqrt, folha 1, sem SNV, fator 4). 192 combinações, ~2 s cada: sorteie 60
    "extratrees": {"n_estimators": [500, 1000], "max_features": ["sqrt", "log2", 0.05, 0.2], "min_samples_leaf": [1, 2, 4],
                   "snv": [True, False], "fator": [4, 8], "class_weight": [None, "balanced"]},
    # TabPFN (padrão: PCA 50, fator 8, 16 estimadores, temperatura 0,8, sem SNV). Pré-treinado: ajusta-se o contexto,
    # não pesos. 48 combinações, ~15 s cada na GPU: rode todas (PCA 150 não cabe na GPU de 6 GB)
    "tabpfn": {"pca": [30, 50, 100], "fator": [4, 8], "n_estimators": [16, 32], "softmax_temperature": [0.8, 1.0],
               "snv": [False, True]},
    # TabICL (padrão: 32 estimadores, PCA 50, fator 4, sem SNV). A temperatura saiu: 0,7 e 1,0 deram resultado idêntico.
    # 24 combinações, ~10 s cada: rode todas
    "tabicl": {"n_estimators": [8, 32], "pca": [30, 50, 100], "fator": [4, 8], "snv": [False, True]},
    # CNN 1D (padrão: canais (0, -1, 1, 2), fator 8, lr 0,004, dropout 0,5): canais de entrada (0 = espectro, -1 = espectro
    # com SNV, 1/2 = derivadas), resolução, taxa de aprendizado e dropout. 32 combinações, ~2–3 min cada na GPU: sorteie 12
    "cnn1d": {"canais": [(0,), (0, 1, 2), (0, -1, 1, 2), (-1, 1, 2)], "fator": [4, 8], "lr": [0.002, 0.004], "dropout": [0.3, 0.5]},
}
REFERENCIA = {nome: {} for nome in GRADES}   # {} = padrão do código, sempre avaliado primeiro


def _liberar_gpu():
    """Libera a memória da GPU. Devolve False se o CUDA ficou inutilizável (erro de memória "pegajoso": só reiniciar o terminal resolve)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    except Exception:
        return False
    return True


def _candidatos(nome, n, rng):
    grade = GRADES[nome]
    todos = [dict(zip(grade, v)) for v in itertools.product(*grade.values())]
    if n >= len(todos):
        sorteados = todos
    else:
        sorteados = [todos[i] for i in rng.choice(len(todos), n, replace=False)]
    return [REFERENCIA[nome]] + [c for c in sorteados if c != REFERENCIA[nome]]


def executar(nome, tentativas=12, repeticoes=1, epocas=60, dispositivo="auto"):
    if nome not in GRADES:
        raise SystemExit(f"Ajuste disponível só para: {', '.join(GRADES)}")
    X, y, _, _ = carregar_treino()
    rng = np.random.default_rng(config.SEMENTE_AJUSTE)
    cands = _candidatos(nome, tentativas, rng)
    # Progresso salvo a cada configuração: se cair (GPU sem memória), rode o mesmo comando de novo e ele continua de onde parou
    parcial = config.DIR_RELATORIOS / f"ajuste_{nome}_parcial.csv"
    config.DIR_RELATORIOS.mkdir(parents=True, exist_ok=True)
    linhas = pd.read_csv(parcial).to_dict("records") if parcial.exists() else []
    feitos = {l["hp"] for l in linhas}
    if feitos:
        print(f"Retomando: {len(feitos)} configurações já feitas em {parcial.name}", flush=True)
    print(f"Ajuste de {nome}: {len(cands)} configurações x {repeticoes} repetição(ões) x {config.N_FOLDS} folds "
          f"(folds com semente {config.SEMENTE_AJUSTE})", flush=True)
    for i, hp in enumerate(cands, 1):
        if repr(hp) in feitos:
            continue
        fab = fabricas(epocas=epocas, dispositivo=dispositivo, hp={nome: hp})[nome]
        t0 = time.time()
        try:
            vc = validar(nome, fab, X, y, repeticoes=repeticoes, salvar=False,
                         semente=config.SEMENTE_AJUSTE, verbose=False)["validacao_cruzada"]
        except Exception as e:   # GPU sem memória: pula a configuração e segue
            msg = str(e).lower()
            if not any(t in msg for t in ("out of memory", "alloc_failed", "cuda error")):
                raise
            print(f"  [{i}/{len(cands)}] {hp}  PULADA: GPU sem memória", flush=True)
            if not _liberar_gpu():
                print("  O CUDA ficou inutilizável depois do erro de memória: encerrando aqui, com o que já foi calculado. "
                      "Feche e reabra o terminal e rode o MESMO comando: ele retoma do ponto salvo.", flush=True)
                return None
            continue
        _liberar_gpu()
        linhas.append({**{k: hp.get(k, "padrão") for k in GRADES[nome]},
                       "f1_macro": vc["f1_macro"]["media"], "f1_desvio": vc["f1_macro"]["desvio"],
                       "auc": vc["auc"]["media"], "recall_diabetes": vc["recall_diabetes"]["media"],
                       "recall_controle": vc["recall_controle"]["media"], "segundos": round(time.time() - t0),
                       "referencia": hp == REFERENCIA[nome], "hp": repr(hp)})
        pd.DataFrame(linhas).to_csv(parcial, index=False)
        print(f"  [{i}/{len(cands)}] {hp or 'padrão'}  F1={linhas[-1]['f1_macro']:.3f}  AUC={linhas[-1]['auc']:.3f}  "
              f"({linhas[-1]['segundos']}s)", flush=True)
    if not linhas or not any(l["referencia"] for l in linhas):
        print("Ajuste incompleto (a referência não rodou). Reabra o terminal e rode o mesmo comando: ele retoma do ponto salvo.")
        return None
    df = pd.DataFrame(linhas).drop(columns="hp").sort_values(["f1_macro", "auc"], ascending=False)
    df.to_csv(config.DIR_RELATORIOS / f"ajuste_{nome}.csv", index=False)
    parcial.unlink(missing_ok=True)   # concluído: o próximo `ajustar` começa do zero
    ref = df[df["referencia"]].iloc[0]
    melhor = df.iloc[0]
    print(f"\nTop 5 (de {len(df)}):")
    print(df.head(5).drop(columns="referencia").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    ganho = melhor["f1_macro"] - ref["f1_macro"]
    print(f"\nReferência (padrão): F1={ref['f1_macro']:.3f}  |  melhor: F1={melhor['f1_macro']:.3f}  |  ganho={ganho:+.3f}  "
          f"(desvio entre folds ~ {melhor['f1_desvio']:.3f})")
    if ganho < melhor["f1_desvio"]:
        print("O ganho é MENOR que o desvio entre folds: tratar como empate, não como melhora.")
    print(f"Tabela completa: {config.DIR_RELATORIOS / f'ajuste_{nome}.csv'}. Para adotar uma configuração, cole em config.HP e rode `treinar`.")
    return df
