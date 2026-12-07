"""Configurações do Projeto Final: caminhos, semente e parâmetros dos espectros."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

# VALIDAÇÃO CRUZADA AGRUPADA (StratifiedGroupKFold). Espectros quase idênticos (correlação > LIMIAR_GRUPO_CV após SNV,
# inclusive em cadeia) formam um grupo, provavelmente o mesmo paciente, e o grupo inteiro cai num fold só: nunca fica
# um no treino e outro na validação. 0,995 é onde a cadeia se desfaz (53 grupos de 2 a 4 espectros; com 0,99 surge
# um grupo de 131). Ver docs/DICIONARIO_DE_DADOS.md, seção 5.
# Os resultados agrupados ficam em artifacts/grupos/ e reports/grupos/; os antigos (folds estratificados simples)
# continuam em artifacts/ e reports/. FOLDS_POR_GRUPO = False volta ao esquema antigo.
FOLDS_POR_GRUPO = True
LIMIAR_GRUPO_CV = 0.995
_PASTA_FOLDS = "grupos" if FOLDS_POR_GRUPO else ""

DIR_DADOS = RAIZ / "data"
DIR_ARTEFATOS = RAIZ / "artifacts" / _PASTA_FOLDS
DIR_RELATORIOS = RAIZ / "reports" / _PASTA_FOLDS
DIR_EDA = RAIZ / "reports" / "eda"
DIR_SUBMISSOES = RAIZ / "submissions"

ARQ_TREINO = DIR_DADOS / "kaggle-training set" / "train_spectra.csv"
ARQ_TESTE = DIR_DADOS / "kaggle-test" / "test_spectra.csv"
ARQ_TEMPLATE = DIR_DADOS / "submission_template.csv"

SEMENTE = 42
N_FOLDS = 5
COL_ID = "id"
COL_ALVO = "class"   # 0 = controle, 1 = diabetes
NOMES_CLASSES = {0: "Controle", 1: "Diabetes"}

# Limiar de correlação (Pearson, após SNV) para considerar dois espectros quase idênticos
LIMIAR_QUASE_DUPLICATA = 0.99

# Semente DIFERENTE só para o ajuste de hiperparâmetros (python main.py ajustar). Os folds do ajuste
# não coincidem com os da avaliação oficial (semente 42), o que reduz o otimismo da escolha.
# Faixas do espectro (cm-1) removidas de TODOS os modelos como etapa do tratamento. Hoje NENHUMA: a exclusão da faixa
# suspeita (1900-2300, provável artefato de medição: sozinha separa as classes) foi testada e depois desligada por decisão
# da equipe. Para voltar: `--sem-faixa` na linha de comando (ou FAIXAS_EXCLUIDAS = [FAIXA_SUSPEITA]).
FAIXA_SUSPEITA = (1900.0, 2300.0)
FAIXAS_EXCLUIDAS = []

SEMENTE_AJUSTE = 7

# Hiperparâmetros escolhidos no ajuste, por modelo. Vazio = padrão do código.
# Cole aqui a linha que `python main.py ajustar` indicar, por exemplo:
#   "logistica": {"C": 0.3, "fator": 8},
HP = {}
