# Transfer learning para detecção de estresse em textos

Código e resultados do Trabalho de Conclusão de Curso da pós-graduação em Data Science (Unicamp), de Viviane de Cassia Parra Lipp.

O trabalho compara, no dataset [Dreaddit](https://aclanthology.org/D19-6213/) (3.553 trechos de posts do Reddit), quanto o transfer learning reduz a necessidade de dados rotulados na detecção de estresse e se a vantagem se mantém em domínios ausentes do treino.

| Tipo | Modelo |
|---|---|
| Clássico | TF-IDF + regressão logística, SVM e Naive Bayes |
| Do zero | BiLSTM com embeddings aleatórios |
| Transfer learning genérico | BERT-base (`bert-base-uncased`) |
| Transfer learning de domínio | MentalBERT (`mental/mental-bert-base-uncased`) |
| LLM em few-shot | Qwen2.5-7B-Instruct, quantizado em 4 bits |

## Experimentos

- **Eficiência de dados:** frações aninhadas de 10%, 25%, 50% e 100% do treino, com 10 sementes.
- **Transferência entre domínios:** treino em quatro domínios e teste no quinto, com uma referência "no domínio" de mesmo tamanho (5 sementes).
- **LLM em few-shot:** 8 exemplos no prompt, sorteados dentro da fração de 10% (5 sementes). O limiar de decisão foi ajustado uma única vez, com os exemplos da semente 13, em 213 textos da validação; cada execução depende, portanto, de 221 rótulos.
- **Congelar × ajustar** (secundária, 5 sementes).
- **Estatística:** bootstrap pareado com 10.000 reamostragens e correção de Holm.
- **Análises complementares** (definidas depois de conhecidos os resultados no teste): bootstrap que reamostra também as sementes e limiar do LLM ajustado por semente. Não treinam nenhum modelo de novo.

## Conteúdo

```
TCC_Estresse_Transfer_Learning.ipynb   notebook principal (Google Colab, GPU T4)
TCC_analises_complementares.ipynb      bootstrap com sementes e limiar do LLM por semente
resultados/resultados.csv              uma linha por execução (485): configuração, semente e métricas
resultados/tabelas/                    tabelas geradas pelos dois notebooks
figuras/                               figuras geradas pelo notebook principal
```

As tabelas e figuras do artigo são geradas por código a partir de `resultados.csv` e das previsões salvas em cada execução, sem digitação manual de valores.

Tabelas das análises complementares:

| Artigo | Arquivo em `resultados/tabelas/` | Conteúdo |
|---|---|---|
| Tabela X (Apêndice B) | `bootstrap_com_sementes.csv` | as 14 comparações confirmatórias, com os dois tipos de intervalo |
| Tabela XI (Apêndice C) | `llm_limiar_por_semente.csv` | LLM com limiar único e com limiar por semente |
| Texto do Apêndice C | `llm_limiar_por_semente_vs_mentalbert.csv` | LLM × MentalBERT com cada tipo de limiar (exploratória) |

Figuras do artigo:

| Artigo | Arquivo | Conteúdo |
|---|---|---|
| Fig. 1 | `figuras/eda.png` | tamanho dos textos e proporção de estresse por domínio |
| Fig. 2 | `figuras/curva_eficiencia_artigo.png` | F1 (%) por fração do treino |
| Fig. 3 | `figuras/transferencia_dominios.png` | queda de F1 fora do domínio |

As demais figuras de `figuras/` são complementares e não aparecem no artigo.

## Ambiente

Google Colab com GPU NVIDIA T4. Versões conferidas no ambiente do Colab em dezembro de 2026:

| Biblioteca | Versão |
|---|---|
| Python | 3.13.18 |
| CUDA | 13.0 |
| PyTorch | 2.14.1 |
| Transformers | 5.24.1 |
| Datasets | 5.0.1 |
| scikit-learn | 1.6.1 |
| Accelerate | 1.16.0 |
| bitsandbytes | 0.51.0 |
| LIME | 0.2.0.1 |
| statsmodels | 0.15.0 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |

## Como reproduzir

1. Abra o notebook principal no Google Colab e escolha **GPU T4** em *Ambiente de execução*.
2. O MentalBERT tem acesso restrito no Hugging Face: peça acesso na página do modelo e faça login com o seu token quando o notebook pedir.
3. Rode primeiro com `MODO_RAPIDO = True` (piloto, avalia só na validação e define o limiar do LLM) e depois com `MODO_RAPIDO = False`.
4. Para as análises complementares, rode depois o `TCC_analises_complementares.ipynb`, na mesma conta do Google Drive. Ele usa as previsões que o notebook principal salva em `tcc_estresse_v2/final/preds`, que não estão neste repositório.

Os notebooks baixam o Dreaddit do site dos autores. Se o download falhar, envie os arquivos que eles pedirem (`dreaddit-train.csv` e, no principal, também `dreaddit-test.csv`).

## Dados e ética

Os textos do Dreaddit **não** estão neste repositório e não devem ser redistribuídos; use a fonte original. Este repositório também não inclui as explicações LIME nem a planilha de análise de erros, porque elas contêm trechos dos posts. Os modelos indicam sinais linguísticos de estresse e não fazem diagnóstico.

## Referência do dataset

E. Turcan e K. McKeown, "Dreaddit: A Reddit dataset for stress analysis in social media," em *Proc. 10th Int. Workshop Health Text Mining Inf. Anal. (LOUHI)*, Hong Kong, 2019, pp. 97–107.
