# Tratamento dos dados

O tratamento é aplicado **dentro do Pipeline de cada modelo** (`src/models/__init__.py`), nunca num arquivo intermediário: o que aprende algo é ajustado só com o treino de cada fold, e o teste ou conjunto externo recebe exatamente as mesmas etapas. Para ver o efeito: `python main.py tratamento` (só treino; saídas em `reports/tratamento/`).

As etapas abaixo são a base comum. Cada modelo final acrescenta o seu tratamento (SNV, derivada, PCA, reamostragem ÷4 ou ÷8), descrito em [`MODELOS.md`](MODELOS.md).

## Etapas (nesta ordem)

| # | Etapa | Onde | O que faz | Por quê |
|---|---|---|---|---|
| 1 | **Exclusão da faixa 1900–2300 cm⁻¹ (DESLIGADA por padrão; ligar com `--sem-faixa`)** | `preprocessing.ExcluirFaixas`, `config.FAIXAS_EXCLUIDAS` | Removeria 415 dos 3736 pontos | Região sem sinal químico esperado em que, sozinha, o PLS-DA separa as classes (AUC 0,895): provável artefato de medição. **Mantida por decisão da equipe** (ver "Decisão: MANTER a faixa", abaixo). Custo medido de removê-la: nenhum modelo piorou além do ruído (TabPFN 0,936 → 0,935; logística 0,931 → 0,925; SVM em derivada 0,930 → 0,927; PLS-DA 0,905 → 0,897; CNN 0,894 → 0,896) |
| 2 | **Reamostragem ÷4** | `preprocessing.Reamostrar` | Média de 4 pontos vizinhos: 3736 → 934 pontos (passo de 0,96 para 3,86 cm⁻¹) | Reduz custo e sobreajuste |
| 3 | **Escala global** | `preprocessing.EscalaGlobal` | Subtrai a média de cada ponto (calculada no treino do fold) e divide tudo por um único desvio | Entrada das redes em escala ~1, sem amplificar as pontas ruidosas como um padronizador por coluna faria |

## Decisão: MANTER a faixa 1900–2300 cm⁻¹

**O que é um artefato de medição.** É um sinal que vem do equipamento ou do jeito de medir, e não da amostra. A faixa 1900–2300 cm⁻¹ quase não tem sinal químico de fluidos biológicos. **[Suposição]** É onde absorve o cristal de diamante dos aparelhos de ATR (muito comuns) e fica perto do CO₂ do ar (~2350 cm⁻¹). Não sabemos qual aparelho foi usado.

**Por que ela chamou atenção.**
- Sozinha, ela separa as classes: PLS-DA só com essa faixa tem AUC 0,895.
- Os controles têm muito mais oscilação nela do que os diabéticos (figura 08). Isso sugere que as classes foram medidas em condições diferentes.

**O dilema.**

| Tirar a faixa | Manter a faixa (decisão da equipe) |
|---|---|
| O modelo não aprende "como a amostra foi medida" no lugar de "se tem diabetes". | O teste pode ter o mesmo ruído: ele faz parte dos dados reais que o modelo vai encontrar. |
| Se o conjunto externo for medido em outras condições, o modelo não depende de um sinal que pode sumir. | Treinar só com dados "limpos demais" pode deixar o modelo frágil quando o dado real vier com ruído. |
| Custo baixo: nenhum modelo piorou além do ruído na validação. | Tirar tudo que parece ruído também pode tirar informação que ainda não entendemos. |

**O que os números dizem.**
- **Validação cruzada:** com e sem a faixa, as diferenças ficam dentro do desvio entre folds (≈ 0,02). Ver a tabela em `docs/PLANO_DE_MODELOS.md`.
- **Kaggle:** com a faixa, 0,937 (TabPFN); sem a faixa, 0,929 (ensemble). A diferença é menor que o erro padrão do teste (≈ 0,013), e os modelos eram diferentes. Ou seja, empate.
- Nenhuma das duas escolhas é claramente melhor nos dados que temos. A decisão é sobre **qual risco assumir**.

**Detalhe que importa: nem todo ruído é igual.**
- Um ruído **igual nas duas classes** (variação normal do aparelho) não engana o modelo. Mantê-lo até ajuda, porque o modelo aprende a ignorá-lo, como no aumento de dados.
- O risco está no ruído **diferente entre as classes**, como parece ser o caso aqui. O modelo pode usá-lo como atalho. Se o conjunto externo repetir as mesmas condições de medição, o atalho funciona; se não repetir, a nota cai.

**Decisão e risco assumido.** A faixa é **mantida** (`config.FAIXAS_EXCLUIDAS = []`). Assumimos o risco de o conjunto externo do professor não repetir esse padrão de medição. Para medir a dependência dos modelos em relação à faixa, a comparação fica sempre disponível: `python main.py tudo --sem-faixa --sufixo _sf`.

**Pendente.**
1. Refazer a comparação com e sem a faixa com a validação cruzada agrupada (os números acima são da validação antiga).
2. Perguntar ao professor se o conjunto externo foi medido no mesmo aparelho e nas mesmas condições do treino.

> **Resumo:** "A faixa 1900–2300 cm⁻¹ provavelmente é um artefato de medição e, sozinha, separa as classes. Removê-la não muda o desempenho além do ruído. Mantivemos a faixa porque o teste pode ter o mesmo padrão, e tirar todo o ruído do treino pode deixar o modelo frágil. Risco assumido: se o conjunto externo for medido de outro jeito, o desempenho pode cair."

## O que NÃO foi feito, e por quê
- **SNV só onde ajudou:** ele é usado na regressão logística e como canal da CNN, mas não é aplicado a todos os modelos: no PLS-DA não mostrou ganho (F1 0,904 com × 0,905 sem), e no ajuste do TabPFN e do TabICL também não. **Consequência:** nos modelos sem SNV, a amplitude global de cada espectro (AUC 0,669 sozinha) continua disponível e pode ser um efeito de coleta, não de doença.
- **Nenhuma amostra ou coluna removida:** não há nulos, duplicatas exatas nem colunas constantes.
- **Sem balanceamento:** as classes já são quase iguais (300 × 324).
- **Derivada só onde ajudou:** a 2ª derivada de Savitzky-Golay (que também corrige a linha de base) é usada no SVM e como canal da CNN. Os valores brutos parecem já pré-processados (média ≈ 0).
- **Sem corte de bordas nem remoção de outliers:** ver as observações abaixo; é uma decisão em aberto.

## Pontos de atenção (medidos em `reports/tratamento/resumo.json` e na figura 08)
1. **A reamostragem tem custo:** repetir os pontos médios de volta ao tamanho original recupera **91%** da variância do espectro bruto (era 81% medido sobre o espectro com SNV). Parte disso deve ser ruído, mas picos estreitos também podem ser atenuados. Não testamos fator menor (÷2) nem sem reamostrar.
2. **O ruído parece diferir entre as classes.** Nas figuras, os controles têm muito mais oscilação em ~1900–2300 cm⁻¹ e abaixo de ~500 cm⁻¹, regiões sem sinal químico claro. **[Provável]** isso é efeito de medição e não de doença. Um modelo pode aprender "nível de ruído = classe" e não generalizar para o conjunto externo. **[Suposição]** pode estar ligado à mistura de amostras reais e artificiais. Vale perguntar ao professor.
3. **Valores extremos na entrada das redes:** depois da escala global os valores chegam a cerca de ±23 desvios (eram ±48 com SNV), concentrados nas pontas do espectro. Não foram cortados. Se o treino ficar instável, a primeira correção a testar é cortar as bordas (< ~450 cm⁻¹).
4. **Na figura 08 (painel 2) os espectros parecem diferentes do painel 1** porque a escala global retira o espectro médio. Isso é intencional: a rede vê o desvio em relação à média do treino.
