# Machine Learning Experiments

A collection of machine learning and deep learning experiments I did focused on answering practical questions through controlled experiments.

Each experiment contains the problem/question, experimental setup, methodology, results, analysis, and conclusions.

---

## Experiments

### 1. Imputing Missing Values with a Neural Network
**Question:** Can a small feedforward network fill in missing values more accurately than standard imputation?

Uses the UCI Red Wine Quality dataset. 10 random `residual sugar` values are hidden and then predicted from the other 11 features (10 chemical measurements plus quality). Three models are compared: a mean-imputation baseline, linear regression, and an 11 → 8 → 1 ReLU network trained on log-transformed sugar. The comparison is repeated over 50 random draws (500 imputed values in total).

**Folder:** [`missing_value_imputation`](./experiments/missing_value_imputation/)

[→ View Experiment](./experiments/missing_value_imputation/wine_sugar_imputation_report.md)

### 2. Arithmetic with Tokens
**Question:** Does GPT-2's embedding space encode arithmetic relationships?

To investigate whether arithmetic structure is directly reflected in the geometry of GPT-2's learned token embedding space.

**Folder:** [`arithmetic_with_tokens`](./experiments/arithmetic_with_tokens/)

[→ View Experiment](./experiments/arithmetic_with_tokens/arithmetic_with_tokens_report.md)

### 3. External Data Enrichment for ML
**Question:** Does enriching seed/customer data with external data improve model performance?

Investigates whether adding external information such as **weather, holidays, and road-network data** provides meaningful improvement over the original dataset and standard feature engineering.

**Folder:** [`dataset_enrichment`](./experiments/dataset_enrichment/)

[→ View Experiment](./experiments/dataset_enrichment/experiment_01/delivery_enrichment_v0_poc.md)

---



## Repository Structure

```text
ML Experiments/
│
├── experiments/
│   ├── external-data-enrichment/
│   │
│   └── ...
│
└── README.md
