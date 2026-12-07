"""Fábricas dos modelos. Cada uma devolve um Pipeline NOVO (pré-processamento + modelo).

O pré-processamento (reamostragem -> escala global) fica dentro do pipeline:
nada é ajustado fora do treino de cada fold. Os hiperparâmetros podem ser trocados
por modelo via `hp` (ver config.HP e `python main.py ajustar`).
"""
from functools import lru_cache

from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src import config
from src.preprocessing import SNV, EscalaGlobal, ExcluirFaixas, MultiCanal, Reamostrar, SavitzkyGolay

FATOR_REAMOSTRAGEM = 4   # 3736 -> 934 pontos
CHAVES_PREP = ("fator", "derivada", "excluir", "snv", "escala", "janela", "ordem", "canais")   # opções de pré-processamento aceitas em hp


@lru_cache(maxsize=1)
def _eixo():
    from src.data import carregar_eixo
    return carregar_eixo()


def _pipe(modelo, pca=0, fator=FATOR_REAMOSTRAGEM, derivada=0, escala=True, excluir=None,
          snv=False, janela=15, ordem=2, canais=None):
    """Pipeline = tratamento + modelo. Tudo que aprende algo é ajustado só no treino do fold.

    derivada: 0 (nenhuma), 1 ou 2 (Savitzky-Golay; True vale 2). janela (ímpar, em pontos ANTES da reamostragem) e
    ordem (grau do polinômio, >= derivada e < janela) controlam a suavização: janela maior = mais suave, menos ruído.
    snv: normaliza cada espectro por si mesmo (tira diferenças de amplitude).
    canais: tupla de ordens de derivada empilhadas como canais, ex.: (0, 1, 2) = espectro + 1ª + 2ª derivada (MultiCanal)."""
    excluir = config.FAIXAS_EXCLUIDAS if excluir is None else excluir   # padrão do projeto (hoje nenhuma); [] desliga
    passos = []
    if excluir:     # remove faixas (padrão: config.FAIXAS_EXCLUIDAS) antes de qualquer outra etapa de sinal
        passos.append(("excluir", ExcluirFaixas(_eixo(), excluir)))
    if canais:      # espectro + derivadas como canais; substitui derivada/reamostragem/escala
        passos.append(("multicanal", MultiCanal(tuple(canais), janela, max(ordem, 3), fator)))
        if pca:
            passos.append(("pca", PCA(pca, random_state=config.SEMENTE)))
        return Pipeline(passos + [("modelo", modelo)])
    if snv:
        passos.append(("snv", SNV()))
    if derivada:
        passos.append(("derivada", SavitzkyGolay(janela, ordem, deriv=2 if derivada is True else int(derivada))))
    passos.append(("reamostrar", Reamostrar(fator)))
    if escala:
        passos.append(("escala", EscalaGlobal()))
    if pca:         # reduz a dimensão; ajustado só no treino de cada fold
        passos.append(("pca", PCA(pca, random_state=config.SEMENTE)))
    return Pipeline(passos + [("modelo", modelo)])


def fabricas(epocas=60, sementes=(42,), dispositivo="auto", tabpfn_pca=50, hp=None):
    hp = hp or {}

    def prep(nome):
        return {k: v for k, v in hp.get(nome, {}).items() if k in CHAVES_PREP}

    def rede(nome, prep_padrao=None, **padrao):   # importa o PyTorch só quando uma rede é pedida
        from src.deep import ClassificadorTorch
        h = {k: v for k, v in hp.get(nome, {}).items() if k not in CHAVES_PREP}
        args = {"epocas": epocas, "sementes": sementes, "dispositivo": dispositivo, **padrao, **h}
        chaves_arq = [k for k in ("dropout",) if k in args]
        if chaves_arq:
            args["params_arq"] = {k: args.pop(k) for k in chaves_arq}
        prep_ = {**(prep_padrao or {}), **prep(nome)}
        if prep_.get("canais"):
            args["canais"] = len(prep_["canais"])   # a rede precisa saber quantos canais a pipeline entrega
        return _pipe(ClassificadorTorch(arquitetura=nome, **args), **prep_)

    def extratrees_():   # árvores extremamente aleatórias: família diferente das redes e dos modelos lineares
        h = {k: v for k, v in hp.get("extratrees", {}).items() if k not in CHAVES_PREP}
        padrao = {"n_estimators": 500, "n_jobs": -1, "random_state": config.SEMENTE}
        return _pipe(ExtraTreesClassifier(**{**padrao, **h}), **prep("extratrees"))

    def receita(nome, modelo, **prep_padrao):
        """Modelo sklearn com tratamento padrão próprio; hp[nome] pode trocar o tratamento e os parâmetros do modelo."""
        h = hp.get(nome, {})
        prep_ = {**prep_padrao, **{k: v for k, v in h.items() if k in CHAVES_PREP}}
        params = {k: v for k, v in h.items() if k not in CHAVES_PREP and k != "pca"}
        pca = h.get("pca", 0)
        return lambda: _pipe(modelo(**params), pca=pca, **prep_)

    def tabpfn_():   # pacote opcional; hp aceita fator, pca, snv e parâmetros do TabPFN (n_estimators, ...)
        from src.models.tabpfn_model import criar
        # Parâmetros do ajuste (semente 7): PCA 50, fator 8, 16 estimadores, temperatura 0,8, probabilidades balanceadas.
        # Ganho dentro do desvio (decisão da equipe); o padrão antigo era PCA 100, fator 4 e parâmetros do pacote (F1 0,935).
        # Ajuste de canais/PCA (semente 7): PCA 30 deu 0,947 contra 0,942 (PCA 50), mas no `tudo` oficial caiu para 0,932 contra 0,936:
        # era ruído do ajuste, por isso o PCA voltou a 50. Canais com derivadas/SNV não superaram o espectro sozinho (0,932 a 0,944).
        h = {"n_estimators": 16, "softmax_temperature": 0.8, "balance_probabilities": True, **hp.get("tabpfn", {})}
        pca = h.pop("pca", tabpfn_pca)
        prep_ = {"fator": 8, **{k: h.pop(k) for k in CHAVES_PREP if k in h}}
        return _pipe(criar(dispositivo, **h), pca=pca, **prep_)

    def tabicl_():   # outro modelo de base tabular (como o TabPFN); pacote opcional
        from src.models.tabicl_model import criar as criar_tabicl
        h = {"n_estimators": 32, "softmax_temperature": 0.7, "pca": 50, **hp.get("tabicl", {})}
        pca = h.pop("pca")
        # fator 4 (ajuste agrupado, semente 7): melhor que 8 em todas as 4 variações com PCA 50 (F1 0,923 vs 0,910)
        prep_ = {"fator": 4, **{k: h.pop(k) for k in CHAVES_PREP if k in h}}
        return _pipe(criar_tabicl(dispositivo, **h), pca=pca, **prep_)

    return {
        # Parâmetros do ajuste (semente 7, 12 sorteios; ganho dentro do desvio, adotados por decisão da equipe).
        # canais (0, -1, 1, 2) = espectro, espectro com SNV, 1ª e 2ª derivada. Ajuste de canais (semente 7): F1 0,912 contra 0,909 do
        # padrão anterior e 0,906 com 1 canal (empate, desvio 0,026); AUC 0,965 e recall de controle 0,887 contra 0,860
        "cnn1d": lambda: rede("cnn1d", prep_padrao={"fator": 8, "canais": (0, -1, 1, 2)}, lr=0.004, epocas=100, weight_decay=0.001, dropout=0.5,
                              suavizacao_rotulo=0.0, ruido=0.2),
        # Receitas inspiradas na versão de uma colega (implementadas de forma própria), ver docs/PLANO_DE_MODELOS.md
        "logistica": receita("logistica", lambda **k: LogisticRegression(**{"C": 1.0, "max_iter": 3000, **k}),
                             snv=True, fator=4, escala=True),
        "svm_derivada": receita("svm_derivada", lambda **k: SVC(**{"C": 30.0, "probability": True, "random_state": config.SEMENTE, **k}),
                                derivada=2, fator=1, escala=False),   # C e derivada: ajuste (semente 7), confirmado na semente 42
        "extratrees": extratrees_,
        "tabicl": tabicl_,
        "tabpfn": tabpfn_,
    }
