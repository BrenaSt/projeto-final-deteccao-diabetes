"""Treino genérico das redes PyTorch, com a interface do scikit-learn (fit / predict_proba).

Receita única para as redes: AdamW + OneCycle,
label smoothing, aumento de dados espectrais, mixup opcional, SWA nas últimas
épocas e média de várias sementes. NÃO usa dados de validação para parar o
treino: o número de épocas é fixo.
"""
import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

from src.models.cnn1d_model import CONSTRUTORES as _CNN

CONSTRUTORES = dict(_CNN)


def _aumentar(x, deslocamento, ruido, escala, linha_base):
    """x: (B, C, L), já em escala ~1 (C = 1 espectro, ou mais canais). Simula variações instrumentais plausíveis.
    A linha de base só é somada ao canal 0 (o espectro); nas derivadas ela não faz sentido."""
    b, _, n = x.shape
    if deslocamento:
        s = torch.randint(-deslocamento, deslocamento + 1, (b, 1), device=x.device)
        idx = (torch.arange(n, device=x.device)[None] + s).clamp(0, n - 1)
        x = x.gather(2, idx[:, None, :].expand(-1, x.shape[1], -1))
    if escala:
        x = x * (1 + escala * (2 * torch.rand(b, 1, 1, device=x.device) - 1))
    if linha_base:
        rampa = torch.linspace(-1, 1, n, device=x.device)[None, None]
        base = linha_base * (torch.randn(b, 1, 1, device=x.device) * rampa + torch.randn(b, 1, 1, device=x.device))
        x = torch.cat([x[:, :1] + base, x[:, 1:]], dim=1)
    if ruido:
        x = x + ruido * torch.randn_like(x)
    return x


class ClassificadorTorch(ClassifierMixin, BaseEstimator):
    def __init__(self, arquitetura="cnn1d", epocas=60, lr=2e-3, weight_decay=1e-2, lote=32,
                 suavizacao_rotulo=0.1, mixup=0.0, deslocamento=4, ruido=0.1, escala=0.1, linha_base=0.1,
                 frac_swa=0.25, sementes=(42,), params_arq=None, dispositivo="auto", canais=1):
        self.arquitetura = arquitetura
        self.epocas = epocas
        self.lr = lr
        self.weight_decay = weight_decay
        self.lote = lote
        self.suavizacao_rotulo = suavizacao_rotulo
        self.mixup = mixup
        self.deslocamento = deslocamento
        self.ruido = ruido
        self.escala = escala
        self.linha_base = linha_base
        self.frac_swa = frac_swa
        self.sementes = sementes
        self.params_arq = params_arq
        self.canais = canais             # nº de canais que a pipeline entrega (1 = só o espectro)
        self.dispositivo = dispositivo   # "auto" (GPU se houver), "cpu" ou "cuda"

    def _treinar_uma(self, X, y, semente):
        torch.manual_seed(semente)
        rng = np.random.default_rng(semente)
        n = X.shape[0]
        dev = X.device
        rede = CONSTRUTORES[self.arquitetura](X.shape[2], canais=X.shape[1], **(self.params_arq or {})).to(dev)
        opt = torch.optim.AdamW(rede.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        passos = int(np.ceil(n / self.lote))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=self.epocas * passos)
        perda = nn.CrossEntropyLoss(label_smoothing=self.suavizacao_rotulo)
        inicio_swa = int(self.epocas * (1 - self.frac_swa))
        soma, k = None, 0
        for ep in range(self.epocas):
            rede.train()
            ordem = rng.permutation(n)
            for i in range(passos):
                ib = ordem[i * self.lote:(i + 1) * self.lote]
                if len(ib) < 2:
                    continue
                ib = torch.as_tensor(ib, device=dev)
                xb = _aumentar(X[ib], self.deslocamento, self.ruido, self.escala, self.linha_base)
                yb = y[ib]
                if self.mixup:
                    lam = float(rng.beta(self.mixup, self.mixup))
                    p = torch.randperm(len(ib), device=dev)
                    saida = rede(lam * xb + (1 - lam) * xb[p])
                    l = lam * perda(saida, yb) + (1 - lam) * perda(saida, yb[p])
                else:
                    l = perda(rede(xb), yb)
                opt.zero_grad(); l.backward(); opt.step(); sched.step()
            if ep >= inicio_swa:   # média dos pesos nas últimas épocas (SWA)
                est = {a: v.detach().clone().float() for a, v in rede.state_dict().items()}
                soma = est if soma is None else {a: soma[a] + est[a] for a in soma}
                k += 1
        medio = {a: (v / k).to(rede.state_dict()[a].dtype) if v.is_floating_point() else rede.state_dict()[a]
                 for a, v in soma.items()}
        rede.load_state_dict(medio)
        # estatísticas do BatchNorm precisam ser recalculadas para os pesos médios
        bns = [m for m in rede.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        if bns:
            for m in bns:
                m.reset_running_stats(); m.momentum = None
            rede.train()
            with torch.no_grad():
                for i in range(0, n, 64):
                    rede(X[i:i + 64])
        return rede.eval()

    def _tensor(self, X, dev):   # (n, canais * pontos) -> (n, canais, pontos)
        X = np.asarray(X, dtype=np.float32)
        return torch.tensor(X, device=dev).reshape(X.shape[0], self.canais, -1)

    def fit(self, X, y):
        if self.dispositivo == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("dispositivo='cuda' pedido, mas torch.cuda.is_available() é False "
                               "(instale o PyTorch com CUDA e confira o driver da NVIDIA).")
        dev = torch.device("cuda" if self.dispositivo == "cuda" or
                           (self.dispositivo == "auto" and torch.cuda.is_available()) else "cpu")
        Xt = self._tensor(X, dev)
        yt = torch.tensor(np.asarray(y, dtype=np.int64), device=dev)
        self.classes_ = np.array([0, 1])
        self.redes_ = [self._treinar_uma(Xt, yt, s) for s in self.sementes]
        return self

    def predict_proba(self, X):
        dev = next(self.redes_[0].parameters()).device
        Xt = self._tensor(X, dev)
        with torch.no_grad():
            p = np.mean([torch.softmax(r(Xt), 1).cpu().numpy() for r in self.redes_], axis=0)
        return p

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
