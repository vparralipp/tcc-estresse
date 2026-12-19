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
- **LLM em few-shot:** 8 exemplos no prompt, sorteados dentro da fração de 10% (5 sementes).
- **Congelar × ajustar** (secundária, 5 sementes).
- **Estatística:** bootstrap pareado com 10.000 reamostragens e correção de Holm.

## Conteúdo

```
TCC_Estresse_Transfer_Learning.ipynb   notebook completo (Google Colab, GPU T4)
resultados/resultados.csv              uma linha por execução (485): configuração, semente e métricas
resultados/tabelas/                    tabelas geradas pelo notebook a partir de resultados.csv
figuras/                               figuras geradas pelo notebook
```

As tabelas e figuras do artigo são geradas por código a partir de `resultados.csv`, sem digitação manual de valores.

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

1. Abra o notebook no Google Colab e escolha **GPU T4** em *Ambiente de execução*.
2. O MentalBERT tem acesso restrito no Hugging Face: peça acesso na página do modelo e faça login com o seu token quando o notebook pedir.
3. Rode primeiro com `MODO_RAPIDO = True` (piloto, avalia só na validação e define o limiar do LLM) e depois com `MODO_RAPIDO = False`.

O notebook baixa o Dreaddit do site dos autores. Se o download falhar, envie `dreaddit-train.csv` e `dreaddit-test.csv` quando ele pedir.

## Dados e ética

Os textos do Dreaddit **não** estão neste repositório e não devem ser redistribuídos; use a fonte original. Este repositório também não inclui as explicações LIME nem a planilha de análise de erros, porque elas contêm trechos dos posts. Os modelos indicam sinais linguísticos de estresse e não fazem diagnóstico.

## Referência do dataset

E. Turcan e K. McKeown, "Dreaddit: A Reddit dataset for stress analysis in social media," em *Proc. 10th Int. Workshop Health Text Mining Inf. Anal. (LOUHI)*, Hong Kong, 2019, pp. 97–107.
