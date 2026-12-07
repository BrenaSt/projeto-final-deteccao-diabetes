# Dicionário de Dados — Projeto Final (detecção de diabetes por espectroscopia)

> Base de uso exclusivo da disciplina. **Não compartilhar nem publicar** (o `.gitignore` já exclui `data/`, `*.csv`, `reports/eda/resumo_por_amostra.csv`).
> Todos os números abaixo vêm de `python main.py eda` (`reports/eda/resumo.json`). Itens marcados **[Suposição]** não estão na base e precisam ser confirmados com o professor.

## 1. Arquivos

| Arquivo | Linhas | Colunas | Conteúdo |
|---|---|---|---|
| `data/kaggle-training set/train_spectra.csv` | 624 | 3738 | `id` + 3736 intensidades + `class` |
| `data/kaggle-test/test_spectra.csv` | 364 | 3737 | `id` + 3736 intensidades (**sem** `class`) |
| `data/submission_template.csv` | 364 | 2 | `id`, `class` (vazia) — mesmos `id` do teste |

Além desses, haverá um **conjunto externo** (avaliação final do professor), que não está na pasta.

**Regra do enunciado:** o conjunto de teste não entra em nenhuma etapa de treino ou validação. Por isso a análise exploratória (`python main.py eda`) usa **somente o treino**. O teste só passa pelo mesmo tratamento do treino (SNV → reamostragem → escala global, ajustada no treino) na hora de gerar previsões, com uma checagem estrutural de que as colunas são as mesmas (`src/data.py::checar_eixo`). Nenhuma estatística do teste é calculada.

## 2. Colunas

| Coluna | Tipo | Descrição |
|---|---|---|
| `id` | inteiro | Identificador do espectro. Correlação `id` × classe no treino = 0,056 (sem vazamento relevante). **Não usar como variável do modelo.** |
| `399.1927` … `4000.605` (3736 colunas) | decimal | Intensidade do espectro em cada **número de onda** (cm⁻¹); o nome da coluna é o número de onda. Passo médio 0,964 cm⁻¹, mesmo eixo esperado no teste (checado na previsão). |
| `class` | 0 / 1 | Alvo: **0 = controle**, **1 = diabetes**. Só no treino. |

## 3. Qualidade (treino)

| Checagem | Resultado |
|---|---|
| Valores ausentes | 0 |
| Espectros duplicados exatos | 0 |
| Colunas constantes | 0 |
| Balanceamento (treino) | Controle 300 (48,1%) · Diabetes 324 (51,9%) |
| Faixa dos valores | −0,0319 a 0,0366; média ≈ 8e-6; 44,3% dos valores são negativos |

## 4. Observações que mudam as decisões de modelagem

1. **Poucos exemplos, muitos atributos:** 624 espectros × 3736 pontos (p ≈ 6·n). Risco alto de sobreajuste, sobretudo em redes grandes.
2. **Os espectros parecem já pré-processados.** Média ≈ 0 e quase metade dos valores negativos não é típico de absorbância bruta. **[Suposição]** derivada ou correção de linha de base aplicada na origem. Confirmar com o professor, porque decide se vale aplicar derivada de novo.
3. **A amplitude global difere entre classes** (desvio-padrão médio: 0,00154 controle × 0,00189 diabetes; AUC só com essa medida = 0,67). Pode ser sinal real ou efeito de coleta. O SNV (normalização por espectro) remove essa informação; vale testar com e sem.
4. **Onde está o sinal:** a diferença média entre classes se concentra em ~1350–1700 cm⁻¹ (região de Amida I/II) e em ~2850–2950 cm⁻¹ (C–H). A maior AUC univariada (após SNV) é 0,80, em 3310 e 1373 cm⁻¹: nenhum ponto isolado separa bem as classes. A atribuição química dessas regiões vem da literatura geral de infravermelho, **não foi verificada nesta base**.
5. **Início do espectro (< 450 cm⁻¹) é ruidoso**, com variância alta nos controles. Candidato a corte.
6. **Risco de vazamento na validação cruzada** — ver a seção 5 abaixo.
7. **Reais × artificiais:** o enunciado diz que a base mistura os dois tipos, mas não há coluna que os distinga.

## 5. Risco de vazamento na validação cruzada (leia antes de interpretar qualquer F1)

**O que é.** Vazamento acontece quando informação do conjunto de validação influencia o treino, e a nota medida fica mais alta do que o desempenho real em dados novos.

**Por que pode acontecer aqui.** A base mistura dados reais e artificiais e **não tem coluna de paciente**. Se o mesmo paciente (ou uma amostra artificial gerada a partir de uma real) tiver mais de um espectro, o sorteio da validação cruzada pode pôr um deles no treino e o outro na validação. O modelo então acerta por "reconhecer o paciente", não por detectar diabetes.

**O que os dados mostram (só treino, `reports/eda/resumo.json`).**
- 51,6% dos espectros têm um vizinho com correlação > 0,99 (694 pares).
- O vizinho mais próximo tem a mesma classe em 88,3% dos casos.
- **Mas isso não prova repetição de paciente.** A correlação mediana com o vizinho mais próximo já é 0,990, porque todos os espectros têm a mesma forma geral. Com esse limiar, os espectros se ligam em cadeia num grupo gigante de 131; não dá para separar "pacientes".

**Com um limiar mais alto aparecem grupos pequenos e coerentes.** Com correlação > **0,995** a cadeia se desfaz: sobram **53 grupos de 2 a 4 espectros** (128 espectros; os outros 496 ficam sozinhos), e 51 dos 53 grupos têm uma classe só. Esse padrão é o esperado para medições repetidas do mesmo paciente (ou amostras artificiais geradas a partir de uma real). **[Suposição]** sem identificador de paciente, não dá para confirmar.

| Limiar | Nº de grupos | Maior grupo | Espectros em grupos |
|---|---|---|---|
| 0,990 | 379 | **131** (cadeia) | 322 |
| 0,993 | 482 | 32 | 208 |
| **0,995 (usado)** | 549 | **4** | 128 |
| 0,997 | 593 | 3 | 56 |

### Validação cruzada AGRUPADA (padrão do projeto desde 06/12/2026)

**Todos os resultados de validação são calculados com `StratifiedGroupKFold`.** Cada grupo de espectros quase idênticos (correlação > 0,995 após SNV, `config.LIMIAR_GRUPO_CV`) cai **inteiro num fold só**. Assim, um espectro nunca é avaliado enquanto o seu "gêmeo" está no treino. O código checa isso a cada execução (um `assert` em `src/evaluation.py::_folds`).

- **Onde:** `src/evaluation.py::_folds` (folds) e `src/data.py::grupos` (grupos). Os folds são os mesmos para todos os modelos, para o ensemble, para o ajuste e para a estabilidade.
- **Os grupos usam só os espectros do treino**, sem a classe. É uma medida da estrutura dos dados, não um ajuste ao alvo.
- **Os resultados ficam em pastas separadas:** os agrupados em `artifacts/grupos/` e `reports/grupos/`, e os antigos (folds estratificados simples, antes desta mudança) continuam em `artifacts/` e `reports/`, para comparação. Cada `*_metricas.json` novo registra `"folds": "agrupados"`.
- **Espere um F1 igual ou um pouco menor que o antigo.** Uma queda não é piora do modelo: é a parte da nota que vinha de "reconhecer o paciente". Uma queda grande num modelo específico (ex.: kNN) mostra que ele dependia disso.
- **Para voltar ao esquema antigo:** `FOLDS_POR_GRUPO = False` em `src/config.py`.
- **Limite:** a CV interna do PLS-DA (escolha do nº de componentes) continua não agrupada. Grupos abaixo do limiar (pacientes com espectros menos parecidos) não são detectados. O F1 ainda pode estar um pouco otimista, mas bem menos que antes.

**O que mais o projeto faz por causa do vazamento.**
1. Validação cruzada **repetida** (5 folds × 3 repetições). Reportamos média ± desvio, nunca um único split.
2. Todo pré-processamento que aprende algo (escala global, PCA, número de componentes do PLS-DA) é ajustado **só dentro do treino de cada fold**.
3. Nenhum ajuste de hiperparâmetro usa o teste.
4. Pendente: perguntar ao professor se existe identificador de paciente ou indicação de quais amostras são artificiais. Com isso, os grupos por similaridade seriam trocados pelos grupos reais.

## 6. Figuras geradas (`reports/eda/`)

`01_classes` · `02_espectro_medio_por_classe` · `03_amostras` · `04_amplitude_global` · `05_auc_por_numero_de_onda` · `06_pca` · `07_vizinho_mais_proximo`
