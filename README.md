# Graph Representation Learning for Portfolio Optimization

<p align="center">
  <strong>Learning Asset Representations from Financial Relationships for Mean-Variance Portfolio Optimization</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/PyTorch%20Geometric-GNN-orange" alt="PyTorch Geometric"/>
  <img src="https://img.shields.io/badge/Domain-Quantitative%20Finance-green" alt="Quantitative Finance"/>
  <img src="https://img.shields.io/badge/Status-Research%20Project-yellow" alt="Status"/>
</p>

---

## Overview

This project investigates the use of **Graph Neural Networks (GNNs) and Graph Representation Learning** to improve portfolio optimization.

Traditional portfolio optimization methods, particularly the Markowitz Mean-Variance framework, rely heavily on statistical estimates of asset returns and their covariance structure.

However, financial assets are not independent entities. Their returns exhibit complex relationships that may be difficult to capture using conventional pairwise statistical measures alone.

This research explores whether learning asset representations from financial relationship graphs can provide more informative representations of cross-asset dependencies and improve downstream portfolio optimization.

The proposed framework models financial assets as nodes in a graph, constructs relationships between them using multiple statistical and similarity measures, and applies graph-based representation learning to extract asset embeddings.

These learned representations are then investigated as inputs to a portfolio optimization framework.

The primary research objective is:

> Can graph-based representation learning capture useful information about relationships between financial assets and improve the performance of traditional portfolio optimization methods?

---

## Research Objectives

The project focuses on the following research questions:

1. Can financial relationships between assets be represented effectively through graph structures?
2. Can Graph Neural Networks learn meaningful asset representations from historical return information?
3. Do learned representations provide useful information beyond conventional statistical estimates?
4. Can graph-based representations improve the performance of Mean-Variance portfolio optimization?
5. How do different graph construction methods affect the quality of learned representations?
6. How robust are the resulting portfolios under different investment horizons and market conditions?

---

## Methodology

The proposed framework consists of four main stages:

1. Financial data preparation.
2. Financial graph construction.
3. Graph representation learning.
4. Portfolio optimization and out-of-sample evaluation.

```mermaid
flowchart TD
    A["Historical Financial Data"] --> B["Rolling Time Windows"]
    B --> C["Asset Feature Construction"]
    C --> D["Financial Relationship Graphs"]
    D --> E["Graph Neural Network Encoder"]
    E --> F["Learned Asset Embeddings"]
    F --> G["Representation-Based Portfolio Model"]
    G --> H["Portfolio Weights"]
    H --> I["Out-of-Sample Evaluation"]

    D --> J["Statistical Relationship Measures"]
    J --> D
```

### 1. Financial Data

The primary dataset consists of historical daily returns of the 30 Dow Jones Industrial Average (DJIA) constituent stocks.

The dataset covers:

- 30 individual assets.
- 3,115 daily observations.
- Date range: January 3, 2014 – May 22, 2026.
- Daily simple returns.

Let the daily return matrix be:

\[
R \in \mathbb{R}^{T \times N}
\]

where:

- \(T\) denotes the number of observations.
- \(N\) denotes the number of assets.

For the current dataset:

\[
T=3115,\qquad N=30
\]

The S&P 500 is considered an external benchmark for performance evaluation rather than an additional training dataset.

The analysis focuses on the DJIA universe.

### 2. Rolling Window Construction

The framework uses a rolling-window approach to construct time-dependent asset representations.

For each asset \(i\), a historical return window is represented as:

\[
X_t^{(i)} =
[r_{t-W+1}^{(i)},\ldots,r_t^{(i)}]
\]

where:

- \(W\) is the rolling-window length.
- \(i\) identifies the asset.
- \(t\) represents the current observation.

The resulting feature matrix is:

\[
X_t \in \mathbb{R}^{N \times W}
\]

The current implementation uses:

\[
W=20
\]

Each node therefore represents one financial asset using its recent return history.

---

## Financial Graph Construction

The financial universe is modeled as a graph:

\[
G_t=(V,E_t)
\]

where:

- \(V\) represents the set of financial assets.
- \(E_t\) represents relationships between assets.

Each asset corresponds to one node.

The graph is constructed using multiple financial relationship measures.

### Edge Features

The current graph construction framework considers five relationship measures:

| Relationship | Description |
|---|---|
| Pearson Correlation | Measures linear dependence between asset returns. |
| Spearman Correlation | Measures rank-based monotonic dependence. |
| Normalized Covariance | Captures scaled covariance relationships. |
| Kendall Correlation | Measures rank-based concordance. |
| Cosine Similarity | Measures similarity between asset return vectors. |

The edge feature vector between assets \(i\) and \(j\) is:

\[
e_{ij} =
[
\rho_{ij}^{P},
\rho_{ij}^{S},
c_{ij},
\tau_{ij},
s_{ij}
]
\]

where each component corresponds to one of the relationship measures.

### Graph Structure

The current implementation uses a complete directed graph, including self-connections.

For \(N=30\) assets, the graph contains:

\[
|E|=N^2=900
\]

directed edges.

This allows the graph attention mechanism to learn from the full set of pairwise financial relationships rather than relying on a predefined sparse network.

---

## Graph Representation Learning

### Graph Neural Network Encoder

The graph encoder is based on **TransformerConv**, implemented using PyTorch Geometric.

The architecture uses three graph convolution layers.

| Component | Configuration |
|---|---|
| Graph convolution | TransformerConv |
| Number of layers | 3 |
| Hidden dimension | 64 |
| Attention heads | 4 in the first two layers |
| Final embedding dimension | 32 |
| Edge feature dimension | 5 |
| Dropout | 0.1 |
| Normalization | LayerNorm |
| Activation | GELU |
| Residual connections | Yes |

The first two layers use multi-head graph attention, while the final layer generates a compact 32-dimensional representation for each asset.

The encoder can be expressed as:

\[
Z_t=f_{\theta}(X_t,E_t)
\]

where:

\[
Z_t\in\mathbb{R}^{N\times32}
\]

Each row of \(Z_t\) represents the learned embedding of one financial asset.

### Projection Head

A projection network is used to transform the encoder outputs into a representation suitable for contrastive learning.

The projection architecture is:

\[
32\rightarrow64\rightarrow32
\]

The projection head uses GELU activation.

### Contrastive Learning

The framework incorporates a contrastive learning objective based on NT-Xent.

The objective encourages representations from related views to remain close in the embedding space while distinguishing unrelated representations.

The temperature parameter is:

\[
\tau=0.2
\]

The optimization process uses:

- Adam optimizer.
- Learning rate: \(10^{-3}\).
- Weight decay: \(10^{-5}\).
- Dropout: 0.1.
- Ten training epochs per outer training iteration.

The contrastive objective is intended to improve the quality of learned representations.

---

## Representation-Based Portfolio Optimization

The learned asset embeddings are investigated as an alternative representation for downstream portfolio optimization.

The central idea is to use graph-derived information to construct portfolio inputs rather than relying exclusively on raw return observations.

The portfolio construction stage is based on the Markowitz Mean-Variance framework.

A general mean-variance optimization problem is:

\[
\min_{\mathbf{w}}
\quad
\mathbf{w}^{\top}\Sigma\mathbf{w}
\]

subject to:

\[
\mathbf{w}^{\top}\boldsymbol{\mu}
\geq \mu_{\min}
\]

\[
\mathbf{w}^{\top}\mathbf{1}=1
\]

where:

- \(\mathbf{w}\) is the portfolio weight vector.
- \(\Sigma\) is the covariance matrix.
- \(\boldsymbol{\mu}\) is the expected return vector.
- \(\mu_{\min}\) is the required minimum return.

The research investigates how graph-derived asset representations can be incorporated into this optimization process.

### Predictive Representation Extension

A further model extension investigates decoding learned representations into return-related outputs.

The proposed return decoder has the architecture:

\[
32\rightarrow64\rightarrow1
\]

with a GELU activation in the hidden layer.

This extension introduces a predictive component alongside representation learning.

A joint objective can be expressed conceptually as:

\[
\mathcal{L}
=
\mathcal{L}_{\text{prediction}}
+
\lambda\mathcal{L}_{\text{contrastive}}
\]

where:

- \(\mathcal{L}_{\text{prediction}}\) is a return prediction loss.
- \(\mathcal{L}_{\text{contrastive}}\) is the representation learning objective.
- \(\lambda\) controls the contribution of the contrastive objective.

The predictive extension is evaluated separately from the original representation-learning framework.

---

## Experimental Setup

### Dataset

| Property | Value |
|---|---|
| Primary universe | Dow Jones Industrial Average |
| Number of assets | 30 |
| Number of observations | 3,115 |
| Data frequency | Daily |
| Start date | 2014-01-03 |
| End date | 2026-05-22 |
| Return type | Simple returns |
| Risk-free rate | 0 |

The S&P 500 is used as an external benchmark for performance evaluation.

### Investment Horizons

The framework considers multiple historical estimation horizons:

\[
R\in\{21,63,126,252\}
\]

These correspond approximately to:

- 21 trading days.
- 63 trading days.
- 126 trading days.
- 252 trading days.

The different horizons allow the evaluation of model performance under varying estimation periods.

### Baseline Models

The research compares graph-based portfolio representations with conventional portfolio construction approaches.

The main comparison includes:

| Model | Description |
|---|---|
| Equal Weight (EW) | Allocates equal capital to each asset. |
| Markowitz (MK) | Traditional Mean-Variance portfolio optimization. |
| Markowitz with Embeddings | Graph-representation-based extension of the Markowitz framework. |

Additional benchmark comparisons may be included as the experimental framework develops.

---

## Evaluation Metrics

Portfolio performance is evaluated using multiple return, risk, and risk-adjusted performance measures.

### Risk Metrics

| Metric | Description |
|---|---|
| Volatility | Standard deviation of portfolio returns. |
| Maximum Drawdown (MDD) | Largest observed peak-to-trough portfolio decline. |
| Value at Risk (VaR) | Estimated loss threshold at a specified confidence level. |
| Conditional VaR (CVaR) | Expected loss beyond the VaR threshold. |

### Performance Metrics

| Metric | Description |
|---|---|
| Mean Return | Average portfolio return. |
| Alpha | Portfolio return relative to benchmark-adjusted expected performance. |
| Beta | Sensitivity to benchmark movements. |
| Sharpe Ratio | Excess return per unit of total volatility. |
| Sortino Ratio | Excess return relative to downside deviation. |
| Omega Ratio | Ratio of gains above a threshold to losses below it. |

The evaluation aims to assess both absolute portfolio performance and risk-adjusted performance.

---

## Preliminary Results

The following values are preliminary results from the current experimental implementation.

For the DJIA universe, the reported comparison includes:

| Model | Volatility | Maximum Drawdown |
|---|---:|---:|
| Markowitz | 0.032909 | -0.663632 |
| Markowitz with Embeddings | 0.018166 | -0.486970 |

These results indicate lower reported volatility and a less severe maximum drawdown for the embedding-based model in this particular experiment.

However, these observations should not be interpreted as definitive evidence of general superiority.

A complete assessment requires:

- Consistent out-of-sample evaluation.
- Comparison against equal-weight portfolios.
- Transaction-cost analysis.
- Robustness checks across estimation horizons.
- Sensitivity analysis.
- Validation of the return and covariance estimation procedures.

Results are preliminary and subject to further validation.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| NumPy | Numerical computation |
| Pandas | Financial data processing |
| PyTorch | Deep learning framework |
| PyTorch Geometric | Graph Neural Network implementation |
| SciPy | Scientific computing and optimization |
| Scikit-learn | Statistical and machine learning utilities |
| Matplotlib | Visualization |

The exact dependency versions will be documented alongside the reproducible experimental environment.

---

## Project Structure

The following structure is a proposed organization for the research codebase:

```text
Graph-Portfolio-Optimization/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── README.md
│
├── notebooks/
│   ├── data_preparation.ipynb
│   ├── graph_construction.ipynb
│   ├── representation_learning.ipynb
│   └── portfolio_evaluation.ipynb
│
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   └── preprocessing.py
│   │
│   ├── graph/
│   │   ├── construction.py
│   │   └── edge_features.py
│   │
│   ├── models/
│   │   ├── encoder.py
│   │   ├── projection.py
│   │   └── decoder.py
│   │
│   ├── training/
│   │   ├── contrastive.py
│   │   └── trainer.py
│   │
│   ├── portfolio/
│   │   ├── markowitz.py
│   │   └── optimization.py
│   │
│   └── evaluation/
│       ├── metrics.py
│       └── backtesting.py
│
├── results/
│   ├── figures/
│   └── tables/
│
├── configs/
│
├── tests/
│
├── requirements.txt
├── .gitignore
└── README.md
```

This is a suggested organization. The actual repository structure may differ depending on the current implementation.

---

## Reproducibility and Research Considerations

Financial machine learning requires particular attention to data leakage, temporal validation, and estimation stability.

The following considerations are important for future experimental validation:

### Temporal Data Splitting

Training, validation, and testing should respect chronological order.

Future observations must not be used to construct historical representations or portfolio inputs.

### Rolling Estimation

Graph construction, feature extraction, and model inference should use only information available at the corresponding portfolio formation date.

### Transaction Costs

Portfolio turnover and transaction costs should be considered when evaluating practical investment performance.

### Benchmark Consistency

The embedding-based strategy should be compared with traditional portfolio methods and relevant benchmark portfolios over identical evaluation periods.

### Risk Estimation

Risk metrics should be calculated consistently across all strategies, with explicit definitions of return frequency, confidence level, and estimation window.

### Model Stability

The effects of random initialization, hyperparameters, graph construction choices, and market regimes should be investigated.

---

## Research Roadmap

### Phase 1 — Data and Graph Construction

- [x] DJIA historical return dataset.
- [x] Rolling-window feature construction.
- [x] Multiple statistical edge features.
- [x] Complete directed graph construction.

### Phase 2 — Graph Representation Learning

- [x] TransformerConv-based graph encoder.
- [x] Multi-head attention.
- [x] Edge-feature integration.
- [x] Projection head.
- [x] Contrastive learning framework.

### Phase 3 — Portfolio Optimization

- [x] Traditional Markowitz baseline.
- [x] Embedding-based portfolio experiment.
- [ ] Further validation of representation-based portfolio inputs.
- [ ] Robust comparison with equal-weight portfolios.
- [ ] Transaction-cost-aware evaluation.

### Phase 4 — Predictive Extensions

- [x] Initial return decoder architecture.
- [ ] Joint predictive and contrastive training validation.
- [ ] Alternative representation learning objectives.
- [ ] Sensitivity analysis.

### Phase 5 — Robustness and Extensions

- [ ] Additional financial universes.
- [ ] Alternative graph construction strategies.
- [ ] Sparse and dynamic graph structures.
- [ ] Factor-based comparisons.
- [ ] Extended out-of-sample backtesting.
- [ ] Computational efficiency analysis.

---

## Limitations

This is an experimental quantitative finance research project.

Several limitations should be considered:

- The primary empirical universe is limited to 30 DJIA stocks.
- Financial relationships may change across market regimes.
- Graph construction choices can influence the learned representations.
- Historical correlations do not necessarily imply stable future relationships.
- Portfolio optimization results depend on estimation quality and optimization constraints.
- Preliminary performance improvements require further validation.
- Transaction costs, liquidity, and market impact must be incorporated before practical deployment.

---

## Citation

If you use this project in academic research, please cite the repository or the associated research paper when available.

A formal BibTeX citation will be provided when the research manuscript is finalized.

---

## License

The license has not yet been finalized.

---

<p align="center">
  <strong>Exploring the intersection of Graph Representation Learning, Financial Networks, and Quantitative Portfolio Optimization.</strong>
</p>
