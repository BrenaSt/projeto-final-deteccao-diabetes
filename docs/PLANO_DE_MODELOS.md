# Histórico dos experimentos

> Registro das decisões tomadas ao longo do projeto, em ordem. Várias delas foram revistas depois (por exemplo, o SVM e o SNV voltaram, e a validação passou a ser agrupada). **Os modelos finais e seus resultados estão em [`MODELOS.md`](MODELOS.md).**

## Decisões
- **SVM descartado** (não é deep learning). **PLS-DA é o baseline.**
- **CRNN removido** (F1 0,896; AUC 0,945), sem ganho sobre a CNN 1D. O código foi apagado; as métricas ficam em `reports/crnn_metricas.json`.
- **Transformer 1D treinado do zero: removido** (F1 0,884, abaixo do TabPFN com 0,930). O código foi apagado; o resultado abaixo fica só como registro.
- **Pré-treinado:** TabPFN primeiro (melhor evidência em espectros de infravermelho próximo, https://arxiv.org/html/2605.21544). Mantis (embeddings congelados + regressão logística) foi testado e **descartado**: F1 0,888 ± 0,024, abaixo do PLS-DA (0,905), sem pré-treino em espectroscopia. Foi retirado do pipeline.
- **Ajuste de hiperparâmetros:** PLS-DA e CNN 1D (`python main.py ajustar`).

## Validação (igual para todos)
Validação cruzada estratificada 5-fold repetida 3 vezes (`RepeatedStratifiedKFold`, semente 42), só com o treino. As previsões fora-da-dobra são salvas para montar o ensemble sem retreinar. O teste não é usado. **Leia a seção 5 de [`DICIONARIO_DE_DADOS.md`](DICIONARIO_DE_DADOS.md): o F1 absoluto pode estar otimista por possível vazamento entre espectros do mesmo paciente.**

## Pré-processamento (dentro do pipeline de cada modelo)
Média de 4 pontos vizinhos (3736 → 934) → centralização por ponto + desvio global (ajustados no treino do fold). Detalhes em [`TRATAMENTO_DE_DADOS.md`](TRATAMENTO_DE_DADOS.md).

## Receita das redes (única, para comparação justa)
AdamW + OneCycle, label smoothing 0,1, aumento de dados (deslocamento, escala, linha de base, ruído), SWA nas últimas 25% das épocas, 60 épocas fixas (sem parada por validação). GPU automática se disponível.

## Resultados (validação cruzada 5×3, semente 42, execução na máquina do aluno)
| Modelo | F1-macro | AUC | Recall diabetes | Recall controle |
|---|---|---|---|---|
| PLS-DA (baseline) | 0,904 ± 0,026 | 0,968 ± 0,019 | 0,961 ± 0,017 | 0,844 ± 0,052 |
| CNN 1D | 0,901 ± 0,021 | 0,952 ± 0,016 | 0,958 ± 0,022 | 0,841 ± 0,040 |
| CRNN (descartado) | 0,896 ± 0,024 | 0,945 ± 0,018 | 0,948 ± 0,026 | 0,841 ± 0,038 |
| Transformer 1D (do zero; removido) | 0,884 ± 0,024 | 0,935 ± 0,021 | 0,949 ± 0,031 | 0,818 ± 0,039 |
| Ensemble (PLS-DA + CNN + CRNN + Transformer) | 0,903 ± 0,023 | 0,972 ± 0,013 | 0,971 ± 0,020 | 0,832 ± 0,038 |
| TabPFN (pré-treinado) | _pendente_ | | | |

**Leitura:** todos ficam em F1 ≈ 0,90 e as diferenças (≤ 0,02) estão dentro do desvio entre folds (≈ 0,02), então não há vencedor claro. Todos acertam mais diabetes (recall ≈ 0,95) do que controle (≈ 0,84): o padrão é igual em famílias de modelos diferentes, o que sugere uma propriedade dos dados e não do modelo. **[Suposição]** parte dos controles é indistinguível de diabéticos; no Projeto 1, o teto de ~0,90 também vinha de pacientes na "zona cinzenta".

## Ajuste de hiperparâmetros
`python main.py ajustar --modelos plsda` (ou `cnn1d`). Usa folds de **outra semente** (7), 1 repetição, e inclui o padrão como referência. Só vale como melhora um ganho **maior que o desvio entre folds (~0,02)**; abaixo disso é empate. A configuração escolhida vai para `config.HP` e é reavaliada com `treinar` (semente 42, 3 repetições).

**PLS-DA (executado, 16 configurações):** melhor F1 0,901 contra 0,894 do padrão (ganho +0,007, dentro do ruído). Derivada e corte de borda não ajudam de forma consistente. **Conclusão: manter o PLS-DA como está.** Tabela em `reports/ajuste_plsda.csv`.

**CNN 1D:** pendente (precisa de GPU/PyTorch; ~2–3 min por configuração).

## Teste com e sem SNV (PLS-DA, 5x3, semente 42)
| | F1-macro | AUC | Recall diabetes | Recall controle |
|---|---|---|---|---|
| Com SNV (padrão) | 0,904 ± 0,026 | 0,968 ± 0,019 | 0,961 | 0,844 |
| Sem SNV | 0,905 ± 0,027 | 0,972 ± 0,016 | 0,956 | 0,851 |

Sem diferença (≤ 0,004, contra desvio de ~0,02). **[Provável]** a amplitude global (AUC 0,669 sozinha) não é o que sustenta o desempenho do PLS-DA. **Decisão:** o SNV foi removido do pipeline. O teste só cobriu o PLS-DA; CNN e TabPFN não foram comparados com e sem SNV. Os resultados de TabPFN/CNN/Transformer obtidos antes da remoção (com SNV) devem ser refeitos.

## Modelos e tratamentos inspirados na versão de uma colega
Ideias de outra versão do projeto (modelos e tratamentos) foram **reimplementadas por nós** neste código; não foram usados o código, os pesos nem as previsões dela. A origem dessas ideias é citada aqui por transparência.

| Modelo (`--modelos`) | Tratamento | Parâmetros |
|---|---|---|
| `logistica` | SNV → reamostragem ÷4 → escala global (sem PCA) | C = 1 |
| `svm_faixas` | atributos por faixa (96 faixas: média, energia do sinal e das derivadas 1 e 2, após SNV) | SVM rbf, C = 60 |
| `svm_derivada` | 2ª derivada de Savitzky-Golay (janela 15), sem reamostrar | SVM rbf, C = 30 (ajustado) |
| `extratrees` | reamostragem ÷4 → escala global | 500 árvores |

Resultados oficiais (semente 42, 5×3, padrões do código, `--sem-hp`):

| Modelo | F1-macro | AUC | Recall diabetes | Recall controle |
|---|---|---|---|---|
| Logística + SNV | 0,931 ± 0,019 | 0,975 | 0,944 | 0,918 |
| SVM em faixas | 0,925 ± 0,015 | 0,975 | 0,932 | 0,917 |
| SVM em derivada (C=30) | 0,930 ± 0,021 | 0,980 | 0,939 | 0,920 |
| ExtraTrees | 0,916 ± 0,025 | 0,978 | 0,947 | 0,883 |
| Ensemble dos 4 | 0,940 ± 0,016 | 0,986 | 0,960 | 0,920 |

Achados:
- **PCA prejudica modelos lineares e SVM:** regressão logística sem PCA 0,923 contra 0,865 com PCA de 50 componentes. Os modelos clássicos novos não usam PCA.
- **SNV:** na logística, 0,931 com e 0,923 sem (empate). Não ajuda o PLS-DA nem o ExtraTrees. Fica como opção por modelo (`snv` no HP).
- **Ajuste (semente 7, 12–15 configurações cada):** logística, SVM em faixas e ExtraTrees: o padrão já era o melhor (empate). SVM em derivada: C maior e 2ª derivada subiram de 0,905 para 0,941 (ganho +0,036, no limite do desvio); confirmado com a semente oficial (0,902 → 0,930), então virou padrão.
- **Representação por faixas com amplitude** (log do desvio do espectro bruto): sem efeito mensurável (0,934 com × 0,929 sem). Fica desligada por segurança, pois a amplitude pode ser artefato de medição.
- **Não implementado:** CNN com atenção. A própria versão de referência a relata com F1 ≈ 0,90, igual à nossa CNN 1D (0,903), e o PyTorch não roda no ambiente onde o código foi escrito.

## Faixa 1900–2300 cm⁻¹: com e sem (padrão atual: MANTIDA)
Decisão e argumentos: `docs/TRATAMENTO_DE_DADOS.md`, seção "Decisão: MANTER a faixa".
Resultados da validação ANTIGA (folds estratificados simples, semente 42, 5×3, padrões do código), com e sem a faixa:

| Modelo | Com faixa (padrão atual) | Sem faixa |
|---|---|---|
| TabPFN | 0,935 ± 0,022 | 0,935 ± 0,017 |
| Logística + SNV | 0,931 ± 0,019 | 0,925 ± 0,022 |
| SVM em derivada | 0,930 ± 0,021 | 0,927 ± 0,019 |
| SVM em faixas | 0,925 ± 0,015 | 0,923 ± 0,020 |
| ExtraTrees | 0,916 ± 0,025 | 0,917 ± 0,025 |
| PLS-DA | 0,905 ± 0,027 | 0,897 ± 0,022 |
| CNN 1D | 0,894 ± 0,022 | 0,896 ± 0,023 |

Todas as diferenças estão dentro do desvio entre folds (≈ 0,02). **Decisão atual:** a faixa NÃO é excluída por padrão (a equipe desligou a exclusão depois que o ensemble sem a faixa marcou 0,929 no Kaggle contra 0,937 do TabPFN enviado com a faixa; diferença de 0,008, abaixo do erro padrão do teste, ≈0,013, e com modelo e parâmetros diferentes). Risco assumido: se a faixa for artefato de medição, o conjunto externo pode não repetir. Para excluir de novo: `--sem-faixa`. Melhores ensembles (120 combinações avaliadas, melhor inflado pela escolha): F1 ≈ 0,948 sem faixa; as dez melhores ficam entre 0,942 e 0,948.
