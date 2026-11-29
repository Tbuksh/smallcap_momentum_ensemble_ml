# Blending Ensemble Learning for Short-Term Momentum Prediction in a Small-Cap Equity

**Quantitative Equity Research | Machine Learning | Systematic Trading**

Author: Tahir Imran Abdul Aziz · CQF, January 2026 cohort · Original research: August 2026

## 1. Executive Summary

This research investigates whether a heterogeneous blending ensemble can predict five-trading-day equity momentum and translate its predictions into economically meaningful trading signals. Mueller Water Products, Inc. (NYSE: MWA) provides the single-equity empirical setting, using approximately ten years of daily market data (2016–2026).

Random Forest, Support Vector Machine (SVM), and K-Nearest Neighbors (KNN) are combined through a logistic regression meta-learner trained on a separate chronological holdout sample.

**Key finding:** the blending ensemble did not outperform the strongest individual classifier. Random Forest achieved the highest test balanced accuracy (56.79%) and ROC-AUC (0.5626), and generated a historical net cumulative return of 32.17% versus 16.17% for both blending and buy-and-hold, under a 10-basis-point transaction-cost assumption.

These results illustrate why complementary predictive information, rather than model diversity alone, matters in ensemble construction, and why statistical performance must be assessed alongside economic value.

## 2. Research Question and Hypothesis

**Research question:** Can a heterogeneous blending ensemble use information available at the prediction date to forecast positive five-day momentum in MWA and produce an economically meaningful trading signal?

**Hypothesis:** Combining classifiers with different inductive biases may improve predictive performance relative to individual base learners if their predictions contain complementary information.

The hypothesis is evaluated empirically rather than assuming ensemble superiority.

## 3. Data and Research Methodology

| Component | Specification |
|---|---|
| Asset | Mueller Water Products (MWA) |
| Data | Daily OHLCV and adjusted closing prices |
| Research period | 2016–2026 |
| Clean modeling period | February 23, 2016 – August 7, 2026 |
| Forecast horizon | Five trading days |
| Target | Binary directional classification with ±0.25% neutral band |
| Feature funnel | 39 → 25 → 15 predictors |
| Base learners | Random Forest, SVM, KNN |
| Meta-learner | Logistic regression |
| Trading rule | Long or cash |
| Backtest | 80 non-overlapping five-day periods |
| Primary transaction cost | 10 bps per position change |
| Cost sensitivity | 0, 5, 10, 20, 50 bps |
| Benchmark | Buy-and-hold MWA |

### 3.1 Target construction

The five-day forward return is:

$$r_{t,t+5}=\frac{P_{t+5}^{adj}}{P_t^{adj}}-1$$

| Forward return | Classification |
|---|---|
| Greater than +0.25% | 1 (positive momentum) |
| Below −0.25% | 0 (negative momentum) |
| Within the neutral band | Excluded from classification sample |

Forward returns are used only to construct labels and evaluate trading outcomes, not as predictors. Neutral observations are excluded from classification, but the implementable trading dataset is not restricted to observations with known non-neutral future returns.


![Target distribution after applying the ±0.25% near-zero return rule.](figures/report/01_target_distribution.png)

*Target distribution after applying the ±0.25% near-zero return rule. Source: original CQF report, p. 9.*

### 3.2 Chronological research design

| Dataset | Observations | Period | Purpose |
|---|---:|---|---|
| Training | 1,735 | 2016-02-23 to 2023-05-31 | Base model development |
| Validation / blending | 368 | 2023-06-09 to 2024-12-24 | Development and meta-model fitting |
| Final test | 374 | 2025-01-03 to 2026-08-07 | Final classification evaluation |

Five observations were purged at each development boundary to reduce overlap between forward-return windows. The final test was reserved for evaluation rather than model tuning or meta-learner fitting, as described in the original report.

## 4. Feature Engineering and Selection

### 4.1 Candidate feature universe

| Feature family | Examples |
|---|---|
| Price levels | Adjusted close, OHLC |
| Historical returns | RET_1D, RET_5D, RET_10D, RET_20D |
| Daily price structure | OPEN_CLOSE, HIGH_LOW, GAP |
| Moving averages and relative trends | SMA_5, PRICE_SMA_10, SMA_5_20 |
| Momentum | RSI_14, MACD, MACD_DIFF |
| Volatility | VOL_5D, VOL_10D, VOL_20D |
| Volume and liquidity | VOLUME_MA_5, VOLUME_MA_20, REL_VOLUME_20 |
| Bollinger Bands | BB_WIDTH, BB_POSITION |

The initial dataset contained 2,666 observations and 39 candidate predictors. After target filtering, 2,517 observations remained (53.60% positive). Removing 30 rolling-window warm-up observations left 2,487 complete observations. No synthetic oversampling or imputation was applied.


![Correlation matrix of the engineered MWA feature universe.](figures/report/02_feature_correlation.png)

*Correlation matrix of the engineered MWA feature universe. Source: original CQF report, p. 11.*

### 4.2 Feature reduction

Fourteen redundant predictors were removed following correlation analysis. The remaining 25 were ranked using point-biserial correlation, mutual information and Random Forest importance. The three ranks were averaged.

| Candidate set | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| All 25 | 0.4810 | 0.4906 | 0.5123 |
| Top 15 | 0.5245 | **0.5388** | 0.5234 |
| Top 10 | 0.5082 | 0.5193 | **0.5303** |

The top 15 were selected because balanced accuracy was prioritized over ROC-AUC in this development comparison.

Final features, in rank order: `Adj Close`, `RSI_14`, `VOL_10D`, `VOL_5D`, `VOL_20D`, `BB_WIDTH`, `RET_10D`, `PRICE_SMA_20`, `SMA_5_20`, `MACD_DIFF`, `MACD`, `PRICE_SMA_10`, `VOLUME_MA_5`, `VOLUME_MA_20`, `RET_5D`.

Random Forest uses unscaled features. SVM and KNN use standardized features; the report describes fitting StandardScaler on training data and applying it to validation and test data.

## 5. Model Architecture and Optimization

```mermaid
flowchart TD
    A[Historical OHLCV] --> B[Feature engineering and selection]
    B --> C[Chronological training data]
    C --> RF[Random Forest]
    C --> SVM[Support Vector Machine]
    C --> KNN[K-Nearest Neighbors]
    RF --> P[Blending holdout probabilities]
    SVM --> P
    KNN --> P
    P --> M[Logistic regression meta-learner]
    M --> T[Final test predictions]
    T --> E[Classification and economic evaluation]
```


![Blending model architecture.](figures/report/03_blending_architecture.png)

*Blending model architecture. Source: original CQF report, p. 18.*

Blending differs from cross-validated stacking: the meta-learner is fitted on predictions from a separate chronological holdout rather than out-of-fold training predictions.

| Model | Selected hyperparameters | Best CV balanced accuracy (approx.) |
|---|---|---:|
| Random Forest | 200 trees, max depth 5, sqrt features, min leaf 10, min split 2 | 0.55 |
| SVM | C=1, linear kernel, gamma=scale | 0.55 |
| KNN | 50 neighbors, Euclidean distance, distance weights | 0.54 |

The majority-class benchmark achieved 55.43% validation accuracy but only 50% balanced accuracy.

### 5.1 Model diversity and blending weights

Validation probability correlations were 0.504 (RF–SVM), 0.515 (RF–KNN), and 0.410 (SVM–KNN). Despite this diversity, the fitted meta-learner concentrated positive weight on KNN.

| Meta-model term | Coefficient |
|---|---:|
| KNN probability | +1.1495 |
| SVM probability | −0.0902 |
| RF probability | −0.0132 |
| Intercept | −0.3069 |

## 6. Out-of-Sample Classification Results

| Model | Accuracy | Balanced accuracy | ROC-AUC | Precision (Up) | Recall (Up) | F1 (Up) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | **0.5775** | **0.5679** | **0.5626** | 0.5907 | 0.6965 | 0.6393 |
| KNN | 0.5455 | 0.5513 | 0.5589 | 0.5975 | 0.4726 | 0.5278 |
| Blending | 0.5374 | 0.5004 | 0.5552 | 0.5376 | 0.9950 | 0.6981 |
| SVM | 0.4626 | 0.5000 | 0.5404 | 0.0000 | 0.0000 | 0.0000 |

Random Forest correctly classified 76 Down and 140 Up observations. SVM predicted Down for every test observation, while blending predicted Up for 372 of 374 observations. The ensemble's high positive-class recall and F1 therefore conceal its weak two-class discrimination. All ROC-AUC values indicate modest ranking ability.


![Final out-of-sample confusion matrices.](figures/report/04_confusion_matrices.png)

*Final out-of-sample confusion matrices. Source: original CQF report, p. 22.*

![Out-of-sample ROC curve comparison.](figures/report/05_roc_curves.png)

*Out-of-sample ROC curve comparison. Source: original CQF report, p. 23.*

## 7. Trading Strategy and Backtesting

A positive prediction produces a long MWA position for five trading days; a negative prediction produces a cash position. The implementable test dataset contains 396 eligible days, including neutral outcomes. Every fifth eligible observation is selected to form 80 non-overlapping holding periods, as reported in the original research.

Before sampling, RF generated 249 long and 147 cash signals; blending generated 394 long and two cash signals.

### 7.1 Gross performance

| Strategy | Cumulative return | Annualized return | Annualized volatility | Sharpe | Max drawdown | Exposure |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 35.64% | 21.17% | 23.24% | 0.939 | −13.34% | 65% |
| Blending | 16.29% | 9.97% | 28.07% | 0.475 | −17.80% | 100% |
| Buy-and-hold | 16.29% | 9.97% | 28.07% | 0.475 | −17.80% | 100% |

### 7.2 Net performance (10 bps)

| Strategy | Net cumulative return | Net annualized return | Net volatility | Net Sharpe | Max drawdown | Exposure | Position changes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | **32.17%** | **19.21%** | **23.23%** | **0.868** | **−13.68%** | 65% | 26 |
| Blending | 16.17% | 9.90% | 28.07% | 0.473 | −17.80% | 100% | 1 |
| Buy-and-hold | 16.17% | 9.90% | 28.07% | 0.473 | −17.80% | 100% | 1 |

Random Forest outperformed the benchmark in this historical sample while maintaining lower market exposure and drawdown. Blending and buy-and-hold produced identical sampled strategy results because the ensemble remained invested throughout the sampled periods.


![Out-of-sample net cumulative wealth after transaction costs.](figures/report/06_net_cumulative_wealth.png)

*Out-of-sample net cumulative wealth after transaction costs. Source: original CQF report, p. 25.*

![Out-of-sample strategy drawdowns.](figures/report/07_strategy_drawdowns.png)

*Out-of-sample strategy drawdowns. Source: original CQF report, p. 25.*

### 7.3 Transaction-cost sensitivity

| Cost (bps) | RF ending wealth | RF Sharpe | Blend / buy-and-hold wealth | Blend / buy-and-hold Sharpe |
|---:|---:|---:|---:|---:|
| 0 | 1.3564 | 0.9386 | 1.1629 | 0.4750 |
| 5 | 1.3389 | 0.9034 | 1.1623 | 0.4738 |
| 10 | 1.3217 | 0.8682 | 1.1617 | 0.4727 |
| 20 | 1.2878 | 0.7977 | 1.1606 | 0.4704 |
| 50 | 1.1912 | 0.5853 | 1.1570 | 0.4635 |

RF retained its historical advantage at all tested cost levels, although its higher turnover reduced that advantage as costs increased.

## 8. Research Findings and Limitations

The original hypothesis was not supported in this experiment. Model diversity did not provide sufficient complementary predictive information for blending to improve upon Random Forest. Positive-class F1 alone would have led to a misleading assessment of the ensemble's value.

The results are historical, hypothetical and specific to one equity. They do not establish persistent alpha or future profitability. The final test contains only 80 sampled holding periods, predictors are primarily market-derived, and the long-or-cash backtest does not capture every execution cost.

Before treating the notebook conversion as independently reproduced research, verify the reported metrics, the timing of signal availability and execution, the chronological scope of redundancy analysis, and whether scaling and feature selection are fitted within each tuning fold. The original report describes redundancy removal before the chronological split; this is a potential source of information leakage to assess, not a claim that the issue has been corrected.

## 9. Repository Structure and Reproducibility

The notebook workflow is organized into the following research stages:

| Notebook | Purpose |
|---|---|
| [01 – Data download](notebooks/01_data_download.ipynb) | Acquire historical market data |
| [02 – Feature engineering](notebooks/02_feature_engineering.ipynb) | Construct predictors and target |
| [03 – EDA](notebooks/03_eda.ipynb) | Explore distributions and correlations |
| [04 – Preprocessing](notebooks/04_preprocessing.ipynb) | Clean, split, purge and scale |
| [05 – Feature selection](notebooks/05_feature_selection.ipynb) | Rank and select predictors |
| [06 – Model building](notebooks/06_model_building.ipynb) | Tune base models and fit blending |
| [07 – Model evaluation](notebooks/07_model_evaluation.ipynb) | Evaluate final classification performance |
| [08 – Backtest](notebooks/08_backtest.ipynb) | Evaluate trading and cost sensitivity |
| [09 – Experiment tracking](notebooks/09_experiment_tracking.ipynb) | Record experiments and artifacts |

Original report visuals are stored in `figures/report/`, separately from notebook-generated figures.

Supporting directories: `src/` (original scripts), `data/`, `models/`, `results/`, `figures/`, and `reports/`.

### Running the project

```bash
conda create -n p2_ensemble_ml python=3.11 -y
conda activate p2_ensemble_ml
python -m pip install -r requirements.txt
python -m ipykernel install --user --name p2_ensemble_ml --display-name "Python (P2 Ensemble ML)"
python -m jupyter lab
```

Execute notebooks 01–08 in order using the project kernel. Review W&B configuration and execution flags before running notebook 09, which may upload experiment artifacts. The original research used W&B to record model results, backtest results, transaction-cost sensitivity and final artifacts.


![Example W&B workspace showing recorded experiments and output panels.](figures/report/a1_wandb_workspace.png)

*Example W&B workspace showing recorded experiments and output panels. Source: original CQF report, p. 33.*

**Reproduction status:** the numerical results above are transcribed from the August 2026 CQF report. Independent end-to-end execution of the converted notebooks has not yet been verified. Confirm notebook paths and dependencies against the final repository before publication.

## 10. Future Research

- Extend the study across a broader universe of small-cap equities and forecast horizons.
- Investigate boosting methods, probability calibration and alternative meta-learners.
- Evaluate regime-dependent models and richer point-in-time fundamental, news and sentiment features.
- Preserve chronological validation and genuine out-of-sample evaluation in every extension.

## 11. Research Reference

Tahir Imran Abdul Aziz (2026). *Blending Ensemble Learning for Short-Term Momentum Prediction in a Small-Cap Equity*. CQF final project, January 2026 cohort, August 18, 2026.


### Appendix — Detailed blending architecture

![Detailed blending model architecture (Appendix D).](figures/report/d_blending_architecture.png)

*Detailed blending model architecture (Appendix D). Source: original CQF report, p. 34.*

This repository is for research and educational purposes, not investment advice.
