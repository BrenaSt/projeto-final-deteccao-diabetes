"""CNN 1D residual para espectros. Entrada: (lote, canais, comprimento). Saída: 2 logits."""
import torch
from torch import nn


class _Bloco(nn.Module):
    def __init__(self, ent, sai, passo, p):
        super().__init__()
        self.a = nn.Sequential(nn.Conv1d(ent, sai, 5, passo, 2, bias=False), nn.BatchNorm1d(sai), nn.ReLU(),
                               nn.Dropout(p), nn.Conv1d(sai, sai, 5, 1, 2, bias=False), nn.BatchNorm1d(sai))
        self.atalho = (nn.Identity() if ent == sai and passo == 1 else
                       nn.Sequential(nn.Conv1d(ent, sai, 1, passo, bias=False), nn.BatchNorm1d(sai)))

    def forward(self, x):
        return torch.relu(self.a(x) + self.atalho(x))


def _pool(h):   # (B, C, T) -> (B, 2C)
    return torch.cat([h.mean(-1), h.amax(-1)], dim=1)


class CNN1D(nn.Module):
    """ResNet 1D pequena (~60 mil parâmetros)."""
    def __init__(self, n_pontos, dropout=0.3, canais=1):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(canais, 16, 7, 2, 3, bias=False), nn.BatchNorm1d(16), nn.ReLU())
        self.blocos = nn.Sequential(_Bloco(16, 16, 1, 0.1), _Bloco(16, 32, 2, 0.1),
                                    _Bloco(32, 64, 2, 0.1), _Bloco(64, 64, 2, 0.1))
        self.cabeca = nn.Sequential(nn.Dropout(dropout), nn.Linear(128, 2))

    def forward(self, x):
        return self.cabeca(_pool(self.blocos(self.stem(x))))


CONSTRUTORES = {"cnn1d": CNN1D}
