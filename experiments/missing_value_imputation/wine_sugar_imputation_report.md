# Imputing Missing Values with a Neural Network

**Question:** Can a small feedforward network fill in missing values more accurately than standard imputation?

---

## 1. Problem

Real datasets have gaps, and the default fix is to fill each gap with the column mean (`fillna(mean)`). That ignores everything else known about the row. This experiment asks whether a model that uses the row's other features can recover a missing value more accurately, and by how much.

The task is set up as a controlled experiment. Values are hidden on purpose, so the true answer is known and every imputation can be scored.

---

## 2. Dataset

**UCI Wine Quality, red wine** (`winequality-red.csv`)

- 1,599 wines, 12 columns: 11 physicochemical measurements and a quality score (0–10)
- No missing values in the original data
- **240 duplicate rows**, which were removed, leaving **1,359 wines**

**Target column:** `residual sugar` (g/L)

**Input features (11):** fixed acidity, volatile acidity, citric acid, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol, quality

### Exploration findings that shaped the design

| Finding | Consequence |
|---|---|
| 240 duplicate rows | A hidden row could have an identical copy in training, which would make the score look better than it is. Duplicates were removed before any splitting. |
| `residual sugar` is strongly right-skewed (median ~2.2 g/L, max 15.5 g/L) | Under MSE, a handful of tail wines dominate both training and evaluation. The model is trained on log(sugar). |
| The strongest correlation with sugar is density, at only ~0.36 | The features carry weak signal, so only modest gains are realistic. A naive baseline is essential for judging the result. |
| Quality is nearly uncorrelated with sugar | It is kept as a feature, since it's available for the rows being imputed, but it contributes little. |

---

## 3. Experimental Setup

### Task definition (one draw)

1. Pick 10 random rows and set their `residual sugar` to NaN. The true values are stored separately, for scoring only.
2. **Test set** = the 10 rows with missing sugar.
3. **Known set** = the remaining 1,349 rows, split 80/20 into **train (~1,079)** and **validation (~270)**. Validation is used only for early stopping.

### Repetition

A single set of 10 values is too noisy to judge a model by. The full procedure (hide, split, preprocess, train, impute) was repeated over **50 random draws**, giving **500 imputed values** in total. Each draw uses its own seed for row selection, the train/val split, weight initialization and batch shuffling.

### Preprocessing (fit on training rows only)

- **Inputs:** standardized with a `StandardScaler` fit on train, then applied unchanged to validation and test.
- **Target:** `log(residual sugar)`, then standardized using the training mean and std.
- **Predictions:** converted back to g/L with `exp(z · std + mean)` before scoring.
- **Outliers were not removed.** A real imputation task has to fill in unusual rows too, and the sugar value of the rows being imputed is unknown, so they can't be screened for sugar outliers. The log transform handles the tail instead.

### Models

| Model | Description |
|---|---|
| **Mean baseline** | Predicts the training-set mean sugar for every missing value (equivalent to `fillna(mean)`) |
| **Linear regression** | 11 → 1, fitted to the standardized log target with scikit-learn's exact least-squares solver |
| **Neural network** | 11 → 8 (ReLU) → 1 (linear output) |

### Neural network training

| Setting | Value |
|---|---|
| Loss | MSE on standardized log sugar |
| Optimizer | Adam, learning rate 1e-3 |
| Batch size | 32 (shuffled each epoch) |
| Max epochs | 500 |
| Early stopping | On validation loss, patience 30, best weights restored |

### Metrics (in g/L)

- **RMSE** and **MAE** per draw, reported as mean ± std over the 50 draws
- **R² vs mean baseline** = 1 − MSE_model / MSE_baseline, pooled over all 500 imputed values. 0 means no better than mean imputation; 1 means perfect.
- **Paired comparison** of neural network vs linear regression, draw by draw

---

## 4. Results

### Overall performance (50 draws × 10 missing values)

| Model | RMSE (g/L) | MAE (g/L) | R² vs mean baseline |
|---|---|---|---|
| Mean baseline (`fillna(mean)`) | 1.005 ± 0.503 | 0.709 ± 0.235 | 0.000 |
| Linear regression | 0.794 ± 0.392 | 0.507 ± 0.179 | 0.379 |
| Neural network | **0.727 ± 0.354** | **0.470 ± 0.150** | **0.482** |

### Paired comparison: neural network vs linear regression

| Statistic | Value |
|---|---|
| Draws won by the network | **34 / 50** (68%) |
| Mean RMSE difference (net − linear) | **−0.067 ± 0.146 g/L** |
| Standard error of the mean difference | 0.021 |
| Difference in standard errors | **≈ 3.2** |

The unpaired ± values (~0.35–0.39) are larger than the 0.067 gap, so the two models look indistinguishable when compared that way. Most of that spread reflects how hard each draw was, though: a draw that includes a high-sugar wine is hard for every model. Comparing models on the same draws removes that shared variation. The improvement is then about 3.2 standard errors from zero, so it isn't explained by chance.

### Training dynamics and predictions (draw 0)

<!-- Save the Cell 9 figure to this path, or update the link -->
<img width="1609" height="547" alt="image" src="https://github.com/user-attachments/assets/20bb67ab-2512-416b-99e9-d8612c526b66" />


- **Validation loss plateaus at ~0.49 from about epoch 50.** The target was standardized to variance 1, so the network explains roughly **51% of the variance in log sugar** on unseen wines.
- **Training loss keeps falling to ~0.40** while validation stays flat. That's mild overfitting. Early stopping kept the weights from epoch 124, but nothing after about epoch 60 meaningfully improved validation loss.
- **Predictions are compressed toward the mean.** True values in this draw span 1.4–4.0 g/L, but most predictions fall between 1.7 and 2.8 g/L.
- **High-sugar wines are badly underpredicted.** Both 4.0 g/L wines were predicted at ~2.3–2.5 g/L by every model, close to the mean baseline.

---

## 5. Analysis

### Why the models beat the baseline

The other features do carry information about sugar. Density matters most: dissolved sugar raises a wine's density and alcohol lowers it. Linear regression captures about 38% of the baseline's error, and the network about 48%.

### Why the network beat linear regression

- **Enough data.** About 1,079 training rows is enough to fit the network's ~105 parameters without mostly fitting noise.
- **Continuous, physically related features.** Sugar, alcohol and density are linked by physics, so working back from density and alcohol to sugar need not be a straight line, even in log space. The hidden layer can model that curvature.

This contrasts with an earlier heart-disease experiment, where logistic regression beat every deeper network. There the data was small (~180 training rows) and mostly categorical, and one-hot encoding already gave the linear model the flexibility it needed. **Whether depth helps depends on how much data there is and how the features relate to the target.**

### Why predictions shrink toward the mean

When features only partly explain the target, MSE training pushes the model to hedge toward the average for any row it can't confidently tell apart from typical rows. Unusual wines are exactly those rows, so they get pulled inward. On top of this, `exp(predicted log)` estimates the *median* rather than the mean, and for a right-skewed variable the median is lower, so high values are slightly underestimated as well.

This is also why **RMSE is ~1.4× MAE for every model**: a few large misses on tail wines inflate the squared-error metric.

---

## 6. Conclusions

1. **A neural network imputes residual sugar meaningfully better than mean imputation**: RMSE falls from 1.005 to 0.727 g/L, and R² against the baseline is 0.48.
2. **It also beats linear regression**, by a small margin (0.067 g/L RMSE) that holds up in a paired test (34/50 draws, ~3.2 standard errors).
3. **There's a ceiling set by the features.** About half the variance in log sugar is explained, and high-sugar wines stay hard to identify. A different architecture won't recover information the inputs don't contain.

---

## 7. Key Learnings

- **Imputation is supervised regression.** Train on the rows where the value is known, then predict the rows where it's missing.
- **All preprocessing is fit on training rows only.** For imputation this is forced: the missing values can't contribute to scaling statistics. The same fitted transform is then applied to the test rows, never refit on them.
- **A right-skewed target is better modelled in log space.** Errors become relative, the tail stops dominating MSE, and predictions stay positive. Results are converted back to g/L for reporting.
- **Outliers were kept, not removed.** A real imputation task must handle unusual rows too.
- **Duplicates were removed before splitting**, so that a test row can't have an identical copy in training.
- **Always measure against the naive baseline.** R² against mean imputation shows how much the model actually adds.
- **Use repeated draws and paired comparisons.** A single set of 10 test values is too noisy to trust. Pairing models on the same draws separates real differences from variation in draw difficulty.
- **Early stopping should monitor validation loss.** The gap between training and validation loss shows when the model starts fitting noise.
- **Weak features produce predictions shrunk toward the mean.** High-sugar wines are consistently underpredicted, because the inputs carry little information about them.

---

## 8. Limitations and Future Work

- **Only one column is imputed, and values are missing completely at random.** Real missingness is often systematic, e.g. tests not run on certain wines, which would bias any imputation model.
- **Skewed inputs were left untransformed.** Log-transforming chlorides, sulphates and the sulfur dioxide columns may help both models.
- **Hyperparameters were not tuned.** Hidden width, depth, weight decay and learning rate were fixed at reasonable defaults.
- **Only point estimates are produced.** Predicting an uncertainty range would flag the wines (especially high-sugar ones) where the imputation shouldn't be trusted.
- **White wine** (`winequality-white.csv`) has a much wider sugar range and would be a stronger test of tail behaviour.

---

## 9. Reproducibility

| Item | Setting |
|---|---|
| Framework | PyTorch, scikit-learn, pandas |
| Draws | 50 (seeds 0–49) |
| Missing values per draw | 10 |
| Validation fraction | 0.2 of known rows |
| Seed controls | row selection, train/val split, weight initialization, batch shuffling |
