# Guia de execução e estrutura do pipeline

## 1. Passo a passo (VSCode, Windows; no Linux troque o passo 3)

1. **Abra a pasta `Projeto Final`** no VSCode (Arquivo → Abrir Pasta). Tem que ser essa pasta, e não a pai, porque o código importa `src` a partir da raiz.
2. **Terminal do VSCode** (Ctrl+`) e crie o ambiente: `python -m venv .venv`
3. **Ative:** Windows `.venv\\Scripts\\Activate.ps1` · Linux `source .venv/bin/activate`. Se o PowerShell bloquear: `Set-ExecutionPolicy -Scope Process Bypass`, e rode o comando de ativação de novo.
4. **Interpretador do VSCode:** Ctrl+Shift+P → "Python: Select Interpreter" → escolha o `.venv`.
5. **Instale:** `python -m pip install --upgrade pip` e depois `pip install -r requirements.txt`. No Windows o `pip install torch` instala a versão só-CPU, que basta (ver nota sobre GPU).
6. **Confira os dados** (nunca vão para o Git):
   - `data/kaggle-training set/train_spectra.csv`
   - `data/kaggle-test/test_spectra.csv`
   - `data/submission_template.csv`
7. **Análise exploratória (só treino):** `python main.py eda` → figuras e `resumo.json` em `reports/eda/`.
7b. **Efeito do tratamento (só treino):** `python main.py tratamento` → `reports/tratamento/`.
8. **Modelos clássicos (segundos):** `python main.py treinar --modelos logistica svm_derivada extratrees`.
9. **Teste rápido das redes (detecta bugs antes do treino longo):** `python main.py treinar --modelos cnn1d --repeticoes 1 --epocas 5`
10. **Treino completo:** `python main.py treinar --modelos cnn1d` (5 folds × 3 repetições; pode ser demorado).
11. **Ensemble:** `python main.py ensemble` (usa as previsões fora-da-dobra já salvas; exige os passos 8 e 10).
12. **Tabela final:** `python main.py comparar`

Saídas: `reports/grupos/<modelo>_metricas.json`, `reports/grupos/ensemble_<modelos>_metricas.json`, `artifacts/grupos/oof_<modelo>.npy`.

> **Validação cruzada agrupada.** Os folds são do `StratifiedGroupKFold`: espectros quase idênticos (provável mesmo paciente) ficam sempre no mesmo fold. Por isso os resultados vão para as subpastas `grupos/`. Os arquivos direto em `reports/` e `artifacts/` são da validação antiga (folds simples, com possível vazamento) e servem só de comparação. Detalhes e limites: `DICIONARIO_DE_DADOS.md`, seção 5.

**Submissões:** `python main.py prever --modelos <modelos>` treina com TODO o treino e grava `submissions/submission_<modelos>.csv` (colunas `id,class`, na ordem do template) e `submissions/probabilidades_<modelos>.csv`. Com mais de um modelo, faz a média das probabilidades (ensemble). Conjunto externo: ainda não há comando; quando o arquivo existir, será preciso apontar para ele.

**GPU:** as redes usam a GPU automaticamente se o PyTorch a enxergar (`--dispositivo auto`, o padrão). No Windows, `pip install torch` instala a versão só-CPU: para a placa NVIDIA, copie o comando de https://pytorch.org/get-started/locally (Pip, CUDA). Confira com `python -c "import torch; print(torch.cuda.is_available())"`. Para comparar a velocidade: `python main.py treinar --modelos cnn1d --repeticoes 1 --epocas 5 --dispositivo cpu` e o mesmo com `--dispositivo cuda`. Resultados na GPU não são idênticos bit a bit entre execuções.

## 2. Como o pipeline funciona

```
CSV bruto ──► src/data.py ──► X (n × 3736), y
                                  │
        ┌─────────────────────────┴───────────────────────────┐
   main.py eda                                         main.py treinar
   src/eda.py (só treino)                              src/evaluation.py::validar
                                                       para cada fold de 5×3:
                                                         fábrica() → Pipeline NOVO
                                                         ┌ Reamostrar (3736 → 934 pontos)
                                                         ├ EscalaGlobal (ajustada no treino do fold)
                                                         └ Modelo (CNN1D | logística | SVM | ExtraTrees | TabPFN | TabICL)
                                                         .fit(treino do fold) → prevê o fold de validação
                                                       guarda previsões fora-da-dobra (OOF) + métricas
                                  main.py ensemble ◄── média das OOF salvas
```

| Arquivo | Papel |
|---|---|
| `main.py` | Ponto de entrada: `eda`, `treinar`, `ensemble`, `comparar`. |
| `src/config.py` | Caminhos, semente 42, 5 folds, nomes das classes. |
| `src/data.py` | Lê os CSV (cada coluna numérica é um número de onda); checa integridade do treino; `checar_eixo` confere as colunas na hora de prever. |
| `src/preprocessing.py` | `SavitzkyGolay`, `Reamostrar`, `EscalaGlobal` (e `SNV`, usado só na EDA), como transformadores do scikit-learn. |
| `src/tratamento.py` | Mostra e mede o efeito do tratamento (antes/depois). O tratamento em si roda dentro do Pipeline. |
| `src/eda.py` | Exploração só com o treino; gera 7 figuras e `resumo.json`. |
| `src/models/tabpfn_model.py`, `tabicl_model.py` | Fábricas do TabPFN e do TabICL (modelos pré-treinados, opcionais). |
| `src/models/cnn1d_model.py` | A rede PyTorch: CNN 1D residual. |
| `src/deep.py` | Treino único para as redes (AdamW, OneCycle, aumento de dados, SWA, mixup opcional), com `fit`/`predict_proba` no estilo scikit-learn. |
| `src/models/__init__.py` | `fabricas()`: devolve um Pipeline novo por modelo, a cada fold. |
| `src/evaluation.py` | Validação cruzada repetida e **agrupada** (`StratifiedGroupKFold`, mesmos folds para todos), métricas, OOF e ensemble. |

**Por que o pré-processamento fica dentro do Pipeline.** Tudo o que aprende algo (média por ponto, escala, PCA) é ajustado só com o treino de cada fold. Assim a validação não "vê" os dados que avalia, e o teste ou conjunto externo recebe exatamente o mesmo tratamento do treino.

**O que veio do Projeto 1.** A mesma organização (config, pré-processamento dentro do pipeline, um módulo de avaliação compartilhado, um arquivo por família de modelo, semente 42, 5 folds, métricas em JSON, `.gitignore` que protege a base). Mudou: o scikit-learn deu lugar ao PyTorch para as redes, a validação passou a ser repetida e o ensemble usa previsões OOF.

**Possível vazamento na validação:** leia a seção 5 de `DICIONARIO_DE_DADOS.md` antes de interpretar os F1.

## 3. Modelo pré-treinado: TabPFN (opcional)

Transformer pré-treinado em dados tabulares sintéticos; não treina por gradiente, usa os exemplos de treino como contexto. No pipeline: reamostragem → escala global → **PCA (100 componentes, ajustado no treino do fold)** → TabPFN.

1. Instale (depois do PyTorch): `pip install -r requirements-extra.txt`
2. Rode: `python main.py treinar --modelos tabpfn`. Na primeira execução o pacote baixa os pesos da internet.
3. **Login do TabPFN.** O modelo padrão (TabPFN-3.5) exige aceitar uma licença no site do Prior Labs. O login automático pelo navegador **quebra no Windows** (erro `WinError 10038` em `select.select`), então faça manualmente:
   1. Abra https://ux.priorlabs.ai/account (crie a conta ou entre) e aceite a licença em https://ux.priorlabs.ai/account/licenses.
   2. Copie a sua API Key (ela é uma credencial: não cole em chat nem coloque em arquivo do projeto).
   3. No PowerShell, na mesma janela onde vai rodar: `$env:TABPFN_TOKEN="sua_chave"` e `$env:TABPFN_NO_BROWSER="true"`.
   4. Rode de novo: `python main.py treinar --modelos tabpfn --repeticoes 1`.
   - **Alternativa sem login:** pesos do TabPFN-2 (licença Apache): `$env:TABPFN_VERSAO="v2"` e rode de novo. Não sei se esses pesos também exigem aceite; se pedir, use o caminho acima.
4. Variações para comparar: `--tabpfn-pca 50`, `--tabpfn-pca 200` e `--tabpfn-pca 0` (sem PCA; as versões antigas têm limite de atributos e podem recusar).
5. Sem internet na hora de rodar (por exemplo, na máquina do professor): baixe o arquivo `.ckpt` dos pesos e aponte para ele com `$env:TABPFN_MODEL_PATH="C:\caminho\modelo.ckpt"` (no Linux: `export TABPFN_MODEL_PATH=/caminho/modelo.ckpt`).

**Licença:** os pesos mais novos (2.5 em diante) têm licença não comercial, descrita como permissiva para pesquisa. O trabalho da disciplina se enquadra nesse uso; o modelo e a licença são citados em `docs/MODELOS.md`.

No Linux, troque `$env:VAR="x"` por `export VAR=x`.

## 3c. Todos os modelos e a comparação final
Um comando treina os 6 modelos do projeto (`cnn1d`, `logistica`, `svm_derivada`, `extratrees`, `tabpfn`, `tabicl`) com os padrões do código (ignora o `config.HP`), avalia as 57 combinações de ensemble e mostra a tabela: `python main.py tudo`.
Modelos testados e descartados (motivos em `MODELOS.md`): PLS-DA, SVM com PCA, SVM em faixas, CatBoost, LDA, kNN, Random Forest, MiniRocket + TabPFN, Mitra, CRNN, Transformer, EEGTransformer e Mantis.
Ver de novo sem treinar: `python main.py comparar`. Um ensemble específico: `python main.py ensemble --modelos logistica svm_derivada tabpfn`. O ranking completo fica em `reports/grupos/ensembles_combinacoes.csv`.
A faixa 1900–2300 cm⁻¹ NÃO é mais removida por padrão (decisão da equipe, após o Kaggle); `--sem-faixa` a remove de todos os modelos (`config.FAIXA_SUSPEITA`).
Opções por modelo no `HP`: `snv`, `derivada` (0, 1 ou 2), `janela`, `ordem`, `fator`, `pca`, `excluir`, `canais`, além dos parâmetros do próprio modelo (`C`, `gamma`, `n_estimators`...).

## 4. Ajuste de hiperparâmetros

As grades (`GRADES` em `src/ajuste.py`) foram refeitas para a validação **agrupada**: os ajustes antigos usaram folds simples, que premiavam configurações que "reconhecem o paciente". Cada grade contém o padrão atual e valores dos dois lados dele.

| Modelo | Comando | O que varia | Tempo |
|---|---|---|---|
| Logística | `python main.py ajustar --modelos logistica --tentativas 60 --repeticoes 2` | `C`, fator, derivada, peso das classes | ~2 min |
| SVM em derivada | `python main.py ajustar --modelos svm_derivada --tentativas 128 --repeticoes 2` | `C`, janela e ordem da derivada, 1ª ou 2ª derivada, fator | ~10 min |
| ExtraTrees | `python main.py ajustar --modelos extratrees --tentativas 60 --repeticoes 2` | nº de árvores, `max_features`, folha mínima, SNV, fator, peso das classes | ~5 min |
| TabPFN | `python main.py ajustar --modelos tabpfn --tentativas 48 --repeticoes 2` | PCA, fator, `n_estimators`, temperatura, SNV | ~25 min |
| TabICL | `python main.py ajustar --modelos tabicl --tentativas 24 --repeticoes 2` | `n_estimators`, PCA, fator, SNV | ~10 min |
| CNN 1D | `python main.py ajustar --modelos cnn1d --tentativas 12` | canais de entrada, fator, `lr`, dropout | ~30 min |

1. `--repeticoes 2` deixa a comparação menos sorteada: com folds agrupados, o desvio entre folds é maior (≈ 0,02–0,04). Na CNN, uma repetição basta (é lenta).
2. Leia a mensagem final: ela compara o melhor com o padrão e avisa quando o ganho é menor que o desvio entre folds (nesse caso, é empate).
3. Se algo realmente ganhar, cole a configuração em `HP` no `src/config.py`, por exemplo `"logistica": {"C": 0.3, "fator": 8}`.
4. Reavalie oficialmente: `python main.py treinar --modelos logistica` e depois `python main.py ensemble --modelos ... --combinacoes`.
5. O `tudo` **ignora** o `HP`. Para que uma configuração entre no `tudo`, ela precisa virar o padrão do código em `src/models/__init__.py`.

O ajuste usa folds de outra semente (7) e só o treino. Mesmo assim, escolher o melhor de várias configurações infla um pouco o resultado: por isso a avaliação final é refeita com a semente oficial.

## 5. Testar um experimento sem sobrescrever o resultado oficial
O `treinar` salva em `reports/<modelo>_metricas.json` e `artifacts/oof_<modelo>.npy`. Para testar uma variação (ex.: TabPFN com outro PCA), ponha `"tabpfn": {"pca": 50}` em `HP` no `src/config.py` e rode `python main.py treinar --modelos tabpfn --sufixo _pca50`. O resultado oficial não é tocado. Depois **volte o `HP` ao que era**.

## 6. Gerar as submissões
1. Um modelo (segundos): `python main.py prever --modelos svm_derivada`
2. Redes (5 sementes cada; alguns minutos na GPU): `python main.py prever --modelos cnn1d`
3. Ensemble: `python main.py prever --modelos logistica svm_derivada tabpfn tabicl`. Use os mesmos modelos que ficaram bem no `ensemble` da validação.
4. Saída: `submissions/` (fora do Git). O programa imprime o nº de linhas (deve ser 364) e a proporção prevista de diabetes (no treino é 51,9%). Se destoar muito, desconfie.
