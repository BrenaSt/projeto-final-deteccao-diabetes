# Detecção de Diabetes por Espectroscopia no Infravermelho

Projeto da disciplina **Mineração de Dados** do **8º período do curso de Gestão da Informação da Universidade Federal de Uberlândia (UFU)**.

**Alunas:** Brena Stephany, Jessica Lara e Ana Luiza Madeira.

Classificação de amostras em **controle (0)** ou **diabetes (1)** a partir do espectro de infravermelho de cada amostra. Este projeto continua o Projeto 1, que usava dados clínicos. Cada espectro tem 3736 valores de absorção, um para cada número de onda entre 399 e 4000 cm⁻¹. O treino tem 624 espectros (300 de controle e 324 de diabetes) e o teste tem 364.

Os modelos são avaliados por F1-macro, AUC, recall de diabetes e recall de controle. A validação cruzada é **agrupada**: espectros quase idênticos, provavelmente do mesmo paciente, ficam sempre no mesmo fold, para o modelo não ser avaliado num paciente que já viu no treino.

> **A base de dados é de uso exclusivo da disciplina e não está no repositório** (`data/` está no `.gitignore`).

## Modelos

| Modelo | Tipo | F1-macro (validação cruzada agrupada 5×3) |
|---|---|---|
| **Ensemble: logística + SVM + ExtraTrees + TabPFN + TabICL (modelo final)** | Média das probabilidades | **0,932** |
| SVM em derivada | Clássico | 0,925 |
| TabPFN | Transformer pré-treinado | 0,918 |
| TabICL | Transformer pré-treinado | 0,917 |
| ExtraTrees | Árvores | 0,906 |
| Regressão logística | Linear | 0,901 |
| CNN 1D | Deep learning | 0,897 |

Como cada modelo funciona, o tratamento de cada um e os modelos descartados: [`docs/MODELOS.md`](docs/MODELOS.md).

## Como rodar na sua máquina

Requisitos: **Python 3.10 ou mais novo**. GPU NVIDIA é opcional, mas deixa a CNN e os modelos pré-treinados bem mais rápidos.

### 1. Baixar o projeto e criar o ambiente
Abra um terminal na pasta do projeto (no VSCode: Arquivo → Abrir Pasta → `Projeto Final`, depois Ctrl+`).

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
Se o PowerShell bloquear a ativação, rode `Set-ExecutionPolicy -Scope Process Bypass` e ative de novo.

Linux / macOS:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Instalar as dependências
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-extra.txt
```
O `requirements-extra.txt` instala o TabPFN e o TabICL.

No Windows, o `pip install torch` instala a versão só para CPU, que funciona, mas é mais lenta. Para usar uma placa NVIDIA, instale o PyTorch com o comando de https://pytorch.org/get-started/locally (Pip, CUDA) **antes** do passo acima. Para conferir: `python -c "import torch; print(torch.cuda.is_available())"`.

O TabPFN pode pedir login no primeiro uso para baixar os pesos. O passo a passo está na seção 3 do [`docs/GUIA_DE_EXECUCAO.md`](docs/GUIA_DE_EXECUCAO.md).

### 3. Colocar os dados
```
data/kaggle-training set/train_spectra.csv
data/kaggle-test/test_spectra.csv
data/submission_template.csv
```

### 4. Rodar o pipeline
```bash
python main.py eda          # análise exploratória (só treino) -> reports/eda/
python main.py tratamento   # efeito do tratamento dos dados   -> reports/tratamento/
python main.py tudo         # avalia os 6 modelos e as 57 combinações de ensemble -> reports/grupos/
python main.py prever --modelos logistica svm_derivada extratrees tabpfn tabicl   # submissão final
```
- O `tudo` é a etapa demorada, principalmente a CNN e o TabPFN, e é bem mais rápido com GPU. Ao final, ele mostra a tabela dos modelos e o ranking dos ensembles.
- O `prever` treina o ensemble com todo o treino e grava a submissão em `submissions/` (colunas `id,class`, 364 linhas).

Outros comandos úteis:
```bash
python main.py treinar --modelos svm_derivada    # avalia um modelo só
python main.py comparar                          # mostra de novo a tabela final, sem treinar
python main.py ajustar --modelos logistica       # ajuste de hiperparâmetros (grades em src/ajuste.py)
python main.py --help                            # todas as opções
```

## Estrutura

```
.
├── main.py                 # ponto de entrada: eda, tratamento, treinar, ajustar, tudo, ensemble, comparar, prever
├── requirements.txt        # dependências principais (inclui PyTorch)
├── requirements-extra.txt  # modelos pré-treinados (TabPFN, TabICL)
├── data/                   # espectros (NÃO incluídos no repositório)
├── docs/                   # documentação
├── src/
│   ├── config.py           # caminhos, semente e constantes
│   ├── data.py             # leitura e checagem dos espectros, grupos para a validação
│   ├── preprocessing.py    # SNV, Savitzky-Golay, reamostragem, escala global
│   ├── eda.py              # análise exploratória
│   ├── tratamento.py       # figuras do efeito do tratamento
│   ├── evaluation.py       # validação cruzada agrupada, métricas e ensemble
│   ├── ajuste.py           # ajuste de hiperparâmetros
│   ├── deep.py             # treino das redes PyTorch
│   ├── predict.py          # treino final e submissão
│   └── models/             # um arquivo por modelo, fábricas em __init__.py
└── reports/                # métricas e figuras geradas ao rodar (fora do repositório)
```

## Documentação

| Documento | Conteúdo |
|---|---|
| [`docs/MODELOS.md`](docs/MODELOS.md) | Como cada modelo funciona, resultados e modelos descartados |
| [`docs/DICIONARIO_DE_DADOS.md`](docs/DICIONARIO_DE_DADOS.md) | Os dados e a validação cruzada agrupada |
| [`docs/TRATAMENTO_DE_DADOS.md`](docs/TRATAMENTO_DE_DADOS.md) | Tratamento dos espectros e a decisão sobre a faixa 1900–2300 cm⁻¹ |
| [`docs/GUIA_DE_EXECUCAO.md`](docs/GUIA_DE_EXECUCAO.md) | Passo a passo detalhado, TabPFN, GPU e ajuste de hiperparâmetros |
| [`docs/PLANO_DE_MODELOS.md`](docs/PLANO_DE_MODELOS.md) | Histórico dos experimentos |
