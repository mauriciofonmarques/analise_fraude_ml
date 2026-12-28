# Detecção de Fraude em Cartões de Crédito (LightGBM + Pipeline + SHAP)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/Model-LightGBM-brightgreen)
![Scikit-Learn](https://img.shields.io/badge/Pipeline-Scikit--Learn-orange?logo=scikit-learn&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

Projeto ponta a ponta de Machine Learning para detecção de transações fraudulentas em cartões de crédito com extremo desbalanceamento de classes (**8,74%** de fraudes em **1.000.000** de registros), utilizando `Pipeline` e `ColumnTransformer` do Scikit-learn, `LGBMClassifier` com ponderação por dobra (`scale_pos_weight` calculado estritamente sobre `y_train`), validação cruzada estratificada (`StratifiedKFold`), comparação com baselines, explicabilidade via `SHAP TreeExplainer` e serialização com `joblib`.

- **Infográfico interativo (ao vivo):** [mauriciofonmarques.github.io/analise_fraude_ml](https://mauriciofonmarques.github.io/analise_fraude_ml/)
- **Notebook principal:** [`classificador_transacoes.ipynb`](classificador_transacoes.ipynb)
- **Módulo de pipeline e inferência:** [`src/fraud_pipeline.py`](src/fraud_pipeline.py) e [`src/predict.py`](src/predict.py)
- **Código do resumo visual:** [`docs/index.html`](docs/index.html) e [`Resumo.html`](Resumo.html)

---

## 1. Natureza do Dataset & Política de Referência (Kaggle)

O projeto utiliza o dataset público **sintético/simulado** [**Credit Card Fraud**](https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud) (autor: Dhanush Narayanan), composto por **1.000.000** de transações simuladas (**912.597** normais / **87.403** fraudes) e 7 *features* interpretáveis de negócio:

| Coluna | Tipo | Descrição |
| :--- | :--- | :--- |
| `distance_from_home` | Contínua | Distância entre o endereço residencial e o local da transação |
| `distance_from_last_transaction` | Contínua | Distância em relação à transação anterior |
| `ratio_to_median_purchase_price` | Contínua | Razão entre o valor da compra e a mediana do cliente |
| `repeat_retailer` | Binária | Se a compra ocorreu no mesmo varejista (`0`/`1`) |
| `used_chip` | Binária | Se houve uso de cartão com chip (`0`/`1`) |
| `used_pin_number` | Binária | Se houve validação por senha/PIN (`0`/`1`) |
| `online_order` | Binária | Se a transação foi um pedido online (`0`/`1`) |
| `fraud` | Alvo | Rótulo da transação (`0`: Normal, `1`: Fraude) |

> **Política de Versionamento:** Por respeito à licença/origem de terceiros, o arquivo bruto `card_transdata.csv` (e qualquer `*.csv`) permanece no `.gitignore` e **não é versionado no repositório**.

### Como baixar o dataset localmente
1. Acesse a página oficial no Kaggle: <https://www.kaggle.com/datasets/dhanushnarayananr/credit-card-fraud>
2. Faça o download de `card_transdata.csv` e salve na raiz do repositório (`analise_fraude_ml/card_transdata.csv`), ou informe o caminho via variável de ambiente `FRAUD_DATA_PATH`.

---

## 2. Resultados Históricos Verificados (Execução no Kaggle — 1M linhas)

Os números abaixo correspondem exclusivamente à execução original verificada sobre os 1.000.000 de registros do dataset (registrados em [`reports/metrics_summary.json`](reports/metrics_summary.json)):

### Métricas Médias — Validação Cruzada Estratificada (5 Dobras)

| Métrica | Média (5 dobras) | Desvio Padrão | Significado de Negócio |
| :--- | :---: | :---: | :--- |
| **Recall (Revocação)** | **0.9994** | ± 0.0004 | Captura 99,94% das fraudes reais, minimizando perdas financeiras |
| **Precisão** | **0.9789** | ± 0.0033 | 97,89% dos alertas emitidos são fraudes reais, reduzindo bloqueios indevidos |
| **ROC-AUC** | **1.0000** | ± 0.0000 | Separação quase perfeita entre transações normais e fraudulentas |

### Matriz de Confusão — Dobra 5 (200.000 transações)

| | Previsto: Normal | Previsto: Fraude | Total Real |
| :--- | :---: | :---: | :---: |
| **Real: Normal** | **182.125** (`TN`) | **394** (`FP`) | 182.519 |
| **Real: Fraude** | **10** (`FN`) | **17.471** (`TP`) | 17.481 |

---

## 3. Saídas Geradas Automaticamente na Execução Local (`card_transdata.csv`)

Quando você colocar `card_transdata.csv` localmente e executar `python -m src.fraud_pipeline` (ou o notebook `classificador_transacoes.ipynb`), o pipeline completo (P0–P3) atualizará automaticamente `reports/metrics_summary.json`, `reports/figures/` e `artifacts/`:

- **EDA ampliada:** inspeção de nulos, duplicatas, `describe()`, distribuições por classe em escala `log1p` e taxa de fraude por variável binária (`reports/figures/class_distribution.png`, `continuous_distributions.png`, `binary_fraud_rates.png`).
- **Baselines comparativos:** `DummyClassifier(strategy='most_frequent')` e `LogisticRegression(class_weight='balanced')` nas mesmas 5 dobras do `StratifiedKFold`.
- **Métricas completas & matriz OOF:** **PR-AUC** (`average_precision_score`), **F1-Score**, `classification_report` e matriz de confusão agregada **Out-Of-Fold** (1.000.000 de transações) em `reports/figures/confusion_matrix_oof.png` e `confusion_matrix_fold5.png`.
- **Curvas ROC/PR e Sensibilidade de Threshold:** curvas OOF (`reports/figures/roc_pr_curves.png`) e trade-off Recall/Precision/F1 para thresholds `[0.1, 0.3, 0.5, 0.7, 0.9]` (`reports/figures/threshold_sensitivity.png`).
- **Importância Real das Features:** médias de **Gain** e **Split** nas 5 dobras (`reports/figures/feature_importance.png`) — alimentando também dinamicamente o gráfico em `Resumo.html` e `docs/index.html` ao atualizar `metrics_summary.json`.
- **Explicabilidade SHAP (P3):** `shap.TreeExplainer` gerando gráfico *beeswarm* (`reports/figures/shap_summary.png`) e decomposição individual para casos Verdadeiro Positivo (TP), Falso Positivo (FP) e Falso Negativo (FN).
- **Exportação e Inferência (P3):** serialização do `Pipeline` completo em `artifacts/fraud_pipeline.joblib` e inferência via `src/predict.py`.

---

## 4. Como Reproduzir Localmente

```bash
# 1. Criar ambiente virtual isolado e instalar dependências
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. (Opcional) Executar testes unitários e de invariantes (não requer o CSV)
.venv/bin/pytest -v

# 3. Após baixar card_transdata.csv do Kaggle na raiz do projeto:
.venv/bin/python -m src.fraud_pipeline

# 4. Exemplo de inferência com o modelo treinado:
.venv/bin/python -m src.predict --input-json '[{"distance_from_home": 120.5, "distance_from_last_transaction": 18.2, "ratio_to_median_purchase_price": 5.4, "repeat_retailer": 1, "used_chip": 0, "used_pin_number": 0, "online_order": 1}]'
```

---

## 5. Limitações e Próximos Passos

### Limitações
- **Dataset sintético:** métricas próximas de 1,00 refletem separabilidade estrutural do gerador sintético; em dados bancários reais há deriva temporal (*concept drift*), ruído de rótulo e custo assimétrico por valor financeiro.
- **Ausência de dimensão temporal:** o conjunto não possui *timestamp* ou ID de cartão/cliente, impedindo validação *out-of-time* ou agregações de velocidade por janela móvel.

### Próximos Passos
1. Avaliar calibração de probabilidades (*Platt scaling* / *isotonic regression*) e otimização de threshold orientada a custo financeiro esperado.
2. Monitorar estabilidade de *features* e distribuições de score em produção (PSI / KS).
3. Integrar o pipeline de inferência em uma API FastAPI com validação Pydantic.

---

## Licença

Distribuído sob a licença **MIT**. Consulte [`LICENSE`](LICENSE) para mais detalhes.
