"""TabPFN: Transformer PRÉ-TREINADO para dados tabulares (aprendizado em contexto: não há
treino por gradiente; os exemplos de treino entram como contexto na hora de prever).

Configuração por variáveis de ambiente (todas opcionais):
  TABPFN_VERSAO=v2          usa os pesos do TabPFN-2 (licença Apache, sem aceite de termos);
                            sem isso, usa o modelo padrão do pacote instalado
  TABPFN_MODEL_PATH=<.ckpt> usa um arquivo de pesos já baixado (execução sem internet)
  TABPFN_TOKEN=<token>      token do Prior Labs, se o pacote pedir login (ver docs/GUIA_DE_EXECUCAO.md)
"""
import os

from src import config


def criar(dispositivo="auto", **params):
    try:
        from tabpfn import TabPFNClassifier
    except ImportError as e:
        raise ImportError("TabPFN não está instalado. Rode: pip install -r requirements-extra.txt") from e
    # params: n_estimators, softmax_temperature, balance_probabilities... (ver config.HP["tabpfn"])
    # GPU de 6 GB: processa em pedaços e não guarda cache na GPU (mesmo resultado, só um pouco mais lento)
    kw = {"random_state": config.SEMENTE, "memory_saving_mode": True, "keep_cache_on_device": False, **params}
    if dispositivo != "auto":
        kw["device"] = dispositivo
    caminho = os.environ.get("TABPFN_MODEL_PATH")
    if caminho:
        kw["model_path"] = caminho
    if os.environ.get("TABPFN_VERSAO", "").lower() == "v2":
        from tabpfn.constants import ModelVersion
        return TabPFNClassifier.create_default_for_version(ModelVersion.V2, **kw)
    return TabPFNClassifier(**kw)
