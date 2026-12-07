"""Pré-processamentos de espectros como transformadores do scikit-learn.

Ficam DENTRO do pipeline salvo, como no Projeto 1: o modelo recebe o CSV bruto
(teste e conjunto externo) e aplica exatamente as mesmas etapas do treino.
"""
import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin


class SNV(BaseEstimator, TransformerMixin):
    """Standard Normal Variate: cada espectro é centrado e escalado por si mesmo.
    Remove diferenças de intensidade/espessura entre amostras (efeito multiplicativo)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-12)


class SavitzkyGolay(BaseEstimator, TransformerMixin):
    """Suavização (deriv=0) ou derivada (deriv=1/2) de Savitzky-Golay ao longo do eixo espectral.
    A derivada remove linha de base e realça picos sobrepostos."""

    def __init__(self, janela=15, ordem=3, deriv=0):
        self.janela = janela
        self.ordem = ordem
        self.deriv = deriv

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return savgol_filter(np.asarray(X, dtype=float), self.janela, self.ordem,
                             deriv=self.deriv, axis=1)


class Reamostrar(BaseEstimator, TransformerMixin):
    """Média de blocos de `fator` pontos vizinhos (reduz 3736 -> ~934 pontos com fator=4).
    Reduz custo e sobreajuste."""

    def __init__(self, fator=4):
        self.fator = fator

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        n = (X.shape[1] // self.fator) * self.fator
        return X[:, :n].reshape(X.shape[0], -1, self.fator).mean(axis=2)


class EscalaGlobal(BaseEstimator, TransformerMixin):
    """Centra cada ponto espectral pela média do TREINO e divide tudo por um único desvio global.
    Mantém o formato relativo do espectro (diferente do StandardScaler, que amplificaria
    as pontas ruidosas) e deixa a entrada das redes em escala ~1."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.media_ = X.mean(axis=0)
        self.escala_ = float((X - self.media_).std()) + 1e-12
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.media_) / self.escala_


class ExcluirFaixas(BaseEstimator, TransformerMixin):
    """Remove as colunas cujo número de onda cai em alguma das faixas (min, max). Ex.: [(1900, 2300)]."""

    def __init__(self, wn=None, faixas=()):
        self.wn = wn
        self.faixas = faixas

    def fit(self, X, y=None):
        wn = np.asarray(self.wn, dtype=float)
        fora = np.zeros(len(wn), bool)
        for a, b in self.faixas:
            fora |= (wn >= a) & (wn <= b)
        self.mascara_ = ~fora
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.mascara_]


class MultiCanal(BaseEstimator, TransformerMixin):
    """Empilha várias versões do MESMO espectro como canais (ideia do artigo do EEGTransformer: vários canais por instante).

    Para cada ordem em `derivadas` (0 = espectro, -1 = espectro com SNV, 1/2/3 = derivadas de Savitzky-Golay): deriva, reamostra (média de blocos de
    `fator` pontos) e padroniza com a média e o desvio do TREINO. Saída achatada (n, canais * pontos); as redes remontam
    (n, canais, pontos). Modelos de sklearn também aceitam essa saída direto."""

    def __init__(self, derivadas=(0, 1, 2), janela=15, ordem=3, fator=4):
        self.derivadas = derivadas
        self.janela = janela
        self.ordem = ordem
        self.fator = fator

    def _canais(self, X):
        X = np.asarray(X, dtype=float)
        saida = []
        for d in self.derivadas:
            Z = X if d == 0 else SNV().fit_transform(X) if d == -1 else savgol_filter(X, self.janela, max(self.ordem, d + 1), deriv=d, axis=1)
            saida.append(Reamostrar(self.fator).fit_transform(Z))
        return saida

    def fit(self, X, y=None):
        self.escalas_ = [EscalaGlobal().fit(c) for c in self._canais(X)]
        return self

    def transform(self, X):
        return np.concatenate([e.transform(c) for e, c in zip(self.escalas_, self._canais(X))], axis=1)
