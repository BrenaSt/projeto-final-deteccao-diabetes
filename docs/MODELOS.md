# Modelos do projeto

Cada espectro é uma lista de 3736 números: a absorção de luz infravermelha da amostra em cada número de onda, de 399 a 4000 cm⁻¹. Os modelos recebem essa lista e dizem se a amostra é de **controle (0)** ou **diabetes (1)**. Os dados não têm dimensão de tempo: cada linha é uma única medição.

Todo tratamento fica **dentro do pipeline de cada modelo**. Assim, o que aprende algo com os dados (médias, escalas, PCA) é ajustado só com o treino de cada fold, e o teste recebe exatamente as mesmas etapas.

## Como os modelos foram avaliados

- **Validação cruzada agrupada, 5 folds × 3 repetições**, só com o treino.
- Espectros quase idênticos (correlação > 0,995, provavelmente do mesmo paciente) ficam sempre no mesmo fold (`StratifiedGroupKFold`). Assim o modelo não é avaliado num paciente que já viu no treino. Detalhes na seção 5 do [`DICIONARIO_DE_DADOS.md`](DICIONARIO_DE_DADOS.md).
- **Métrica principal: F1-macro**, que pesa igualmente as duas classes. Também medimos AUC, recall de diabetes e recall de controle.
- Diferenças menores que o desvio entre folds (cerca de 0,02 a 0,03) são tratadas como empate.

## Resultados

| Modelo | F1-macro | AUC | Recall diabetes | Recall controle |
|---|---|---|---|---|
| **Ensemble (logística + SVM + ExtraTrees + TabPFN + TabICL): modelo final** | **0,932 ± 0,022** | **0,974** | **0,977** | **0,884** |
| SVM em derivada | 0,925 ± 0,019 | 0,974 | 0,951 | 0,898 |
| TabPFN | 0,918 ± 0,021 | 0,964 | 0,964 | 0,869 |
| TabICL | 0,917 ± 0,020 | 0,968 | 0,964 | 0,868 |
| ExtraTrees | 0,906 ± 0,025 | 0,955 | 0,950 | 0,861 |
| Regressão logística | 0,901 ± 0,032 | 0,962 | 0,946 | 0,853 |
| CNN 1D | 0,897 ± 0,028 | 0,945 | 0,938 | 0,853 |

Todos os modelos acertam mais diabetes do que controle. Como o padrão se repete em famílias de modelos muito diferentes, ele parece vir dos dados, e não de um modelo específico.

## Os tratamentos usados

| Tratamento | O que faz |
|---|---|
| **Reamostragem** | Tira a média de 4 ou 8 pontos vizinhos (3736 → 934 ou 467 pontos). Reduz ruído e tamanho. |
| **Escala global** | Subtrai o espectro médio do treino e divide por um único desvio. Mantém o formato do espectro. |
| **SNV** | Centra e escala cada espectro por ele mesmo. Remove diferenças de intensidade entre amostras. |
| **Derivada (Savitzky-Golay)** | Mede a inclinação do espectro. Remove a linha de base e realça picos sobrepostos. |
| **PCA** | Resume o espectro em 50 componentes principais. Os modelos pré-treinados funcionam melhor com poucas colunas. |

## Cada modelo

### SVM em derivada (melhor modelo individual)
- **Ideia:** o SVM procura a fronteira que separa as duas classes com a maior margem possível. O kernel RBF permite que essa fronteira seja curva.
- **Entrada:** 2ª derivada do espectro (janela 15, ordem 2), sem reamostrar. A derivada destaca o formato dos picos e ignora a linha de base.
- **Parâmetros:** `C = 30` (quanto o modelo pode se ajustar aos dados de treino).
- **Por que ficou:** melhor F1 individual e menor desvio entre os modelos.

### Regressão logística
- **Ideia:** dá um peso a cada ponto do espectro e soma tudo. O resultado vira uma probabilidade de diabetes. É o modelo mais simples e mais fácil de interpretar do projeto.
- **Entrada:** SNV → reamostragem ÷4 → escala global.
- **Parâmetros:** `C = 1` (regularização, que segura os pesos para evitar sobreajuste).
- **Por que ficou:** é simples e rápido, e erra em amostras diferentes das que os outros erram, o que ajuda o ensemble.

### ExtraTrees
- **Ideia:** 500 árvores de decisão, cada uma treinada com escolhas aleatórias de colunas e de pontos de corte. A resposta final é a votação das árvores.
- **Entrada:** reamostragem ÷4 → escala global.
- **Por que ficou:** é a única família baseada em regras ("se a absorção em X passa de Y..."), o que dá diversidade ao ensemble.

### TabPFN (pré-treinado)
- **Ideia:** um Transformer pré-treinado em milhões de tabelas sintéticas. Ele não é treinado nos nossos dados: recebe os exemplos de treino como contexto e prevê o teste diretamente ("aprendizado em contexto"), como quem resolve um problema novo olhando exemplos já resolvidos.
- **Entrada:** reamostragem ÷8 → escala global → PCA com 50 componentes.
- **Parâmetros:** 16 estimadores (variações do contexto, com a média das respostas), temperatura 0,8, probabilidades balanceadas entre as classes.
- **Por que ficou:** 2º melhor modelo individual, sem precisar de treino.

### TabICL (pré-treinado)
- **Ideia:** a mesma proposta do TabPFN (Transformer pré-treinado com aprendizado em contexto), mas com outra arquitetura e outro pré-treino.
- **Entrada:** reamostragem ÷4 → escala global → PCA com 50 componentes.
- **Parâmetros:** 32 estimadores, temperatura 0,7.
- **Por que ficou:** resultado parecido com o TabPFN, mas com erros diferentes.

### CNN 1D (deep learning)
- **Ideia:** rede convolucional que desliza filtros ao longo do espectro e aprende sozinha quais formatos de pico importam. É uma ResNet 1D pequena (cerca de 60 mil parâmetros), com blocos residuais.
- **Entrada:** 4 canais do mesmo espectro: o espectro, o espectro com SNV, a 1ª e a 2ª derivadas. Todos com reamostragem ÷8 e escala.
- **Treino:** AdamW com taxa de aprendizado OneCycle, 100 épocas, dropout 0,5, aumento de dados (pequenos deslocamentos, escala, linha de base e ruído) e média dos pesos nas últimas épocas (SWA).
- **Resultado:** ficou abaixo dos outros modelos e fora do ensemble final. Com só 624 espectros de treino, a rede não tem dados suficientes para superar modelos mais simples.

## Ensemble (modelo final)

- **Como funciona:** cada modelo dá uma probabilidade de diabetes, o ensemble tira a média e classifica como diabetes quando a média passa de 0,5.
- **Como foi escolhido:** testamos todas as 57 combinações possíveis dos 6 modelos.
- **Por que essa combinação:** as melhores combinações empatam dentro do desvio. Escolhemos a de 5 modelos porque:
  - tem o maior F1 (0,932);
  - tem o menor desvio entre os folds (0,022);
  - tem o maior recall de diabetes (0,977);
  - junta famílias diferentes de modelos (linear, SVM, árvores e Transformers pré-treinados), e os erros de um são compensados pelos outros.
- **Cuidado:** escolher a melhor entre 57 combinações infla um pouco o resultado. O F1 esperado em dados novos tende a ser um pouco menor.

## Ajuste de hiperparâmetros

Cada modelo teve uma grade de hiperparâmetros testada com folds de outra semente (`src/ajuste.py`).
- Só o TabICL mudou: reamostragem ÷4 no lugar de ÷8, que ganhou em todas as variações testadas.
- Nos demais, o melhor resultado da grade ficou dentro do desvio do padrão, então o padrão foi mantido.

## Modelos testados e descartados

| Modelo | Motivo |
|---|---|
| PLS-DA, LDA | Abaixo da regressão logística, que faz o mesmo papel de modelo linear |
| kNN | F1 ≈ 0,79: os controles têm muito ruído e confundem a busca por vizinhos |
| Random Forest | Empatou com o ExtraTrees, que já representa as árvores |
| CRNN (CNN + rede recorrente) | F1 0,896, sem ganho sobre a CNN 1D. A parte recorrente serve para sequências no tempo, e o espectro não tem tempo |
| Transformer 1D treinado do zero | F1 0,884: poucos dados para treinar um Transformer |
| Mantis, MiniRocket + TabPFN, Mitra, EEGTransformer | Abaixo do TabPFN e do TabICL, e mais lentos |

Os resultados dos descartados vêm de rodadas anteriores. Alguns usaram a validação antiga, sem agrupar por paciente, e não são diretamente comparáveis com a tabela acima.
