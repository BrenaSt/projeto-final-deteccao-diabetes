"""TabICL: modelo de base tabular pré-treinado (aprendizado em contexto), alternativa ao TabPFN.
Pacote opcional (requirements-extra.txt). O checkpoint (~100 MB) é baixado sozinho no primeiro uso."""
from src import config


def criar(dispositivo="auto", **params):
    try:
        from tabicl import TabICLClassifier
    except ImportError as e:
        raise ImportError("TabICL não está instalado. Rode: pip install -r requirements-extra.txt") from e
    kw = {**params}
    if dispositivo != "auto":
        kw["device"] = dispositivo
    try:
        return TabICLClassifier(random_state=config.SEMENTE, **kw)
    except TypeError:   # versões do pacote sem o argumento random_state
        return TabICLClassifier(**kw)
