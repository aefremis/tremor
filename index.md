# tremor

**`tremor`** is a fast, model-agnostic R package for **post-hoc local
robustness testing** of trained machine learning models. With zero ML
framework lock-in (`Imports`: `Rcpp`, `data.table`, `stats`;
`LinkingTo`: `Rcpp`, `RcppArmadillo`), it answers a critical
pre-deployment question:

> *If incoming feature values shift slightly in realistic ways, does my
> model respond smoothly—or does it fall off a hidden decision cliff?*

------------------------------------------------------------------------

## Why `tremor`?

Standard ad-hoc robustness checks add independent Gaussian noise to each
column and compute raw class flip rates. That approach fails in three
concrete ways:

| Flaw in Naive Jittering | What Goes Wrong | How `tremor` Fixes It |
|:---|:---|:---|
| **1. Independent marginal noise** | Perturbing correlated features independently generates impossible off-manifold observations where tree models behave erratically. | **Pillar 1:** Correlated perturbations via shrinkage Cholesky ($`\hat{\Sigma}_\lambda = L L^\top`$) with exact Mahalanobis step sizes. |
| **2. Raw flip rate only** | Treats a harmless borderline flip ($`p = 0.51 \to 0.49`$) identically to a catastrophic collapse ($`p = 0.85 \to 0.40`$), and misses huge probability drops that don’t cross $`0.50`$. | **Pillar 2:** Margin-aware fragility metrics (high-confidence flip rate, margin-weighted fragility) and empirical **Local Lipschitz Constants** ($`\hat{L}_i`$). |
| **3. Per-iteration R [`predict()`](https://rdrr.io/r/stats/predict.html) loop** | Calling [`predict()`](https://rdrr.io/r/stats/predict.html) $`B`$ times pays R’s S3 dispatch and matrix-coercion overhead $`B`$ times—leaving multi-threaded C++ predictors underutilized. | **Pillar 3:** Memory-capped **batched inference** using `RcppArmadillo` and in-place [`data.table::set()`](https://rdrr.io/pkg/data.table/man/assign.html) swaps. |

------------------------------------------------------------------------

## Installation

``` r

# Install from GitHub:
pak::pak("aefremis/tremor")
# or: remotes::install_github("aefremis/tremor")
```

------------------------------------------------------------------------

## Quickstart

Compare a smooth logistic GLM against an overfitted deep decision tree
trained on the exact same correlated dataset ($`r = 0.85`$ between `x1`
and `x2`):

``` r

library(tremor)

set.seed(42)
n  <- 500L
x1 <- rnorm(n)
x2 <- 0.85 * x1 + sqrt(1 - 0.85^2) * rnorm(n)
x3 <- rnorm(n); x4 <- rnorm(n)
y  <- rbinom(n, 1L, plogis(2.0 * x1 - 1.3 * x2 + 0.9 * x3))
df <- data.frame(y = y, x1 = x1, x2 = x2, x3 = x3, x4 = x4)

fit_glm  <- glm(y ~ x1 + x2 + x3 + x4, data = df, family = binomial())
fit_tree <- rpart::rpart(
  factor(y) ~ x1 + x2 + x3 + x4, data = df, method = "class",
  control = rpart::rpart.control(cp = 0.001, minsplit = 5L, maxdepth = 15L)
)

# 1. Stress-test the GLM at sigma = 0.15 Mahalanobis SDs
set.seed(101)
res_glm <- tremor_test(fit_glm, df, sigma = 0.15, n_rep = 100L, margin = 0.20, type = "response")
print(res_glm)
#> <tremor_test> task: binary_prob | n = 500 | features = 4 | sigma = 0.15 | n_rep = 100 | lambda = 0.05
#>
#> Summary:
#>        metric estimate     sd    se ci_lower ci_upper
#>     stability   0.9435 0.0093 9e-04   0.9417   0.9454
#>     flip_rate   0.0565 0.0093 9e-04   0.0546   0.0583
#>  hc_flip_rate   0.0000 0.0000 0e+00   0.0000   0.0000
#>  mw_fragility   0.0038 0.0009 1e-04   0.0036   0.0040
#>    prob_shift   0.0322 0.0012 1e-04   0.0319   0.0324
#>  lip_q95_mean   0.2343     NA    NA       NA       NA
#>  lip_max_mean   0.2715     NA    NA       NA       NA

# 2. Stress-test the deep tree under the identical correlated perturbation budget
set.seed(101)
res_tree <- tremor_test(
  fit_tree, df, features = c("x1", "x2", "x3", "x4"),
  sigma = 0.15, n_rep = 100L, margin = 0.20,
  predict_fn = function(m, d) predict(m, d, type = "prob")[, "1"]
)
c(
  glm_hc_flip  = res_glm$summary$estimate[3],
  tree_hc_flip = res_tree$summary$estimate[3],
  glm_p95_lip  = unname(quantile(res_glm$obs$lip_max, 0.95)),
  tree_p95_lip = unname(quantile(res_tree$obs$lip_max, 0.95))
)
#>  glm_hc_flip tree_hc_flip  glm_p95_lip tree_p95_lip
#>       0.0000       0.2239       0.3579      11.9421
```

Under a $`0.15`$-SD correlated nudge, **0.00%** of the GLM’s
high-confidence predictions ($`\lvert p_0 - 0.5\rvert > 0.20`$) flip and
its 95th-percentile local Lipschitz slope is **0.36**. On the same
observations, **22.39%** of the overfitted tree’s high-confidence
predictions collapse across sharp axis-aligned splits, with a
95th-percentile local Lipschitz constant of **11.94** (**33× steeper**).

Visualize observation-level high-confidence collapses directly with
`plot(res_tree)`, sweep across noise intensities with
[`tremor_curve()`](https://aefremis.github.io/tremor/reference/tremor_curve.md),
and rank conditional feature fragility with
[`tremor_features()`](https://aefremis.github.io/tremor/reference/tremor_features.md)
(all S3 [`plot()`](https://rdrr.io/r/graphics/plot.default.html) methods
return customizable publication-styled `ggplot2` objects using a
colorblind-safe Okabe-Ito palette):

``` r

# Observation-level margin vs. flip-rate diagnostic (isolates high-confidence cliffs)
plot(res_tree)
```

![Decision Margin vs. Empirical Flip
Rate](reference/figures/margin-fragility.png)

Decision Margin vs. Empirical Flip Rate

``` r

# Noise-intensity stability decay & local Lipschitz profile
crv <- tremor_curve(
  fit_tree, df, features = c("x1", "x2", "x3", "x4"),
  sigmas = c(0.05, 0.10, 0.20, 0.35, 0.50), n_rep = 100L, margin = 0.20,
  predict_fn = function(m, d) predict(m, d, type = "prob")[, "1"]
)
plot(crv)
```

![Stability and Local Lipschitz
Profile](reference/figures/robustness-profile.png)

Stability and Local Lipschitz Profile

``` r

# Schur-complement conditional feature fragility ranking
feats <- tremor_features(fit_glm, df, sigma = 0.15, n_rep = 100L, margin = 0.20, type = "response")
plot(feats)
```

![Conditional Feature Fragility
Ranking](reference/figures/feature-fragility.png)

Conditional Feature Fragility Ranking

------------------------------------------------------------------------

## How It Works: The Three Pillars

### Pillar 1: Manifold-Aware Perturbations (Cholesky + Shrinkage + Free Mahalanobis)

Imagine two correlated features: **Height (cm)** and **Weight (kg)**
($`r = 0.8`$).

- **Turning a circle into your data’s ellipse:** The lower Cholesky
  factor $`L`$ is the matrix square root of the shrinkage covariance
  matrix
  $`\hat{\Sigma}_\lambda = (1 - \lambda)\hat{\Sigma} + \lambda \operatorname{diag}(\hat{\Sigma}) = L L^\top`$.
  Independent standard normal draws $`z = (z_1, z_2)^\top`$ form an
  isotropic circle; multiplying by $`L`$ stretches each axis to match
  feature units and tilts the circle onto the empirical data ellipse:
  ``` math
  \begin{pmatrix} \Delta \text{height} \\ \Delta \text{weight} \end{pmatrix} = \begin{pmatrix} L_{11} & 0 \\ L_{21} & L_{22} \end{pmatrix} \begin{pmatrix} z_1 \\ z_2 \end{pmatrix} = \begin{pmatrix} L_{11} z_1 \\ L_{21} z_1 + L_{22} z_2 \end{pmatrix}
  ```
  When height nudges up, weight nudges up proportionally via
  $`L_{21} z_1`$—avoiding unrealistic $`+10\text{ cm}, -10\text{ kg}`$
  shocks. Diagonal shrinkage ($`\lambda \in [0, 1]`$) guarantees
  positive definiteness even under collinearity or $`n < p`$.
- **Why Mahalanobis beats Euclidean distance:** Euclidean distance is
  blind to units and correlation, scoring an on-manifold nudge
  (`+5 cm, +5 kg`) identically (`7.07`) to an off-manifold shock
  (`+5 cm, -5 kg`). Mahalanobis distance measures movement in standard
  deviations *along the data ellipse* (`0.53` vs. `1.58` SDs).
- **The zero-inversion shortcut:** Because `tremor` generates
  $`\Delta x = \sigma L z`$, $`L`$ and $`L^{-1}`$ cancel inside the
  Mahalanobis quadratic form:
  ``` math
  d_M(\Delta x) = \sqrt{(\sigma L z)^\top (L L^\top)^{-1} (\sigma L z)} = \sigma \lVert z \rVert_2
  ```
  Every unclamped draw gets an exact, scale-invariant distance in
  $`O(p)`$ with zero matrix inversion (and when `[lower, upper]` bounds
  or partial `NA`s alter $`\Delta x`$, `tremor` recomputes the exact
  post-clamp / marginal distance via batched triangular
  forward-substitution).

``` r

Sigma <- matrix(c(100, 80, 80, 100), nrow = 2) # SD = 10 cm, 10 kg; r = 0.8

nudge_realistic   <- c(5,  5)  # taller AND heavier (on-manifold)
nudge_unrealistic <- c(5, -5)  # taller AND lighter (off-manifold)

# Euclidean distance scores both nudges identically (7.07), while Mahalanobis
# detects that the off-manifold nudge is 3x more extreme:
sqrt(mahalanobis(nudge_realistic,   c(0, 0), Sigma))  # 0.53 SDs
sqrt(mahalanobis(nudge_unrealistic, c(0, 0), Sigma))  # 1.58 SDs

# Cholesky cancellation inside tremor's C++ kernel:
L  <- t(chol(Sigma)); z <- c(0.6, -0.8); sigma <- 0.1
dx <- as.vector(sigma * (L %*% z))
all.equal(sqrt(mahalanobis(dx, c(0, 0), Sigma)), sigma * sqrt(sum(z^2))) # TRUE
```

For feature attribution,
[`tremor_features()`](https://aefremis.github.io/tremor/reference/tremor_features.md)
goes one step further: in `"conditional"` mode (default), perturbing a
feature subset $`S`$ while holding $`X_{-S}`$ fixed uses the
**Schur-complement conditional covariance**
$`\Sigma_{S \mid -S} = \Sigma_{S,S} - \Sigma_{S,-S}\Sigma_{-S,-S}^{-1}\Sigma_{-S,S}`$
so single-feature and group stress tests never wander off-manifold.

------------------------------------------------------------------------

### Pillar 2: Margin-Aware & Local Lipschitz Diagnostics

Picture a model’s predicted probability surface as **terrain**, and the
`0.50` decision threshold as **sea level** (above = Approve, below =
Reject). Raw flip rate only asks *“Did this observation get
wet?”*—ignoring where it started and how steep the terrain is.

Consider three loan applicants nudged by the exact same realistic
Mahalanobis step ($`d_M = 0.10`$ SDs):

| Applicant | Start $`p_0`$ | Perturbed $`p^{(b)}`$ | Flipped? | Margin $`\lvert p_0 - 0.5\rvert`$ | Local Lipschitz $`\hat{L}_i`$ | Diagnosis |
|:---|:--:|:--:|:--:|:--:|:--:|:---|
| **A (Flat Beach)** | 0.51 | 0.49 | Yes | 0.01 | $`\frac{0.02}{0.10} = \mathbf{0.20}`$ | **Smooth.** Standing at the water’s edge; flipping is expected. |
| **B (Cliff Edge)** | 0.85 | 0.40 | Yes | 0.35 | $`\frac{0.45}{0.10} = \mathbf{4.50}`$ | **Brittle.** High-confidence prediction collapsed on a sharp split. |
| **C (Hidden Cliff)** | 0.95 | 0.55 | **No** | 0.45 | $`\frac{0.40}{0.10} = \mathbf{4.00}`$ | **Hidden risk.** Missed by flip rate, immediately caught by $`\hat{L}_i`$. |

`tremor` separates all three regimes simultaneously:

1.  **Empirical Local Lipschitz Constants (`lip_max`, `lip_q95`):**
    Per-observation worst-case and 95th-percentile local slope
    $`\lvert f(x_i^{(b)}) - f(x_i)\rvert / d_M(x_i^{(b)}, x_i)`$ across
    $`B`$ draws—applicable identically to **regression**, **binary
    probabilities**, and **multiclass probability distributions** (via
    total-variation shift $`\frac{1}{2}\lVert P^{(b)} - P_0\rVert_1`$).
2.  **High-Confidence Flip Rate (`hc_flip_rate`):** Flip rate restricted
    strictly to observations safely clear of the boundary
    ($`\lvert p_0 - \tau\rvert > \text{margin}`$), isolating Applicant B
    from Applicant A.
3.  **Margin-Weighted Fragility (`mw_fragility`):** Weights every flip
    by its normalized baseline confidence
    $`\lvert p_0 - \tau\rvert / \max(\tau, 1 - \tau) \in [0, 1]`$,
    penalizing Applicant B’s collapse **35× more** than Applicant A’s
    borderline flip.

------------------------------------------------------------------------

### Pillar 3: Batched Inference Engine (`RcppArmadillo` + `data.table`)

Drawing [`rnorm()`](https://rdrr.io/r/stats/Normal.html) variates in R
already runs in C. The true bottleneck in Monte Carlo model validation
is **calling `predict(model, newdata)` $`B`$ separate times inside an R
loop**—paying S3 dispatch, formula/`model.frame` parsing, matrix
coercion, and C-boundary overhead on every iteration while starving
multi-threaded predictors of batch size.

`tremor` eliminates loop overhead in three steps:

1.  **Memory-Capped Chunked Batching:** Packs repetitions into chunks
    bounded by `max_rows` (default `100,000` rows), collapsing hundreds
    of [`predict()`](https://rdrr.io/r/stats/predict.html) calls into
    1–3 vectorized calls so multi-threaded C++ predictors (`ranger`,
    `xgboost`, `lightgbm`) saturate CPU cores.
2.  **In-Place
    [`data.table::set()`](https://rdrr.io/pkg/data.table/man/assign.html)
    Column Swaps:** Allocates a single working buffer matching the input
    container (`data.table`, `data.frame`, or numeric `matrix`) and
    overwrites only the perturbed numeric columns in-place—never
    mutating the user’s input `data` and never copying untouched
    categorical/ID columns across chunks.
3.  **C++ Aggregation:** Computes per-observation Type-7 Lipschitz
    quantiles (`q95`, `max`), minimum adversarial flip distances, and
    margin-stratified Monte Carlo standard errors directly on flat
    vectors in `RcppArmadillo`.

------------------------------------------------------------------------

## Model-Agnostic Design

Because `tremor` interacts with models exclusively through
`predict_fn(model, newdata, ...)` (defaulting to
[`stats::predict`](https://rdrr.io/r/stats/predict.html)), any R
modeling framework plugs in without wrappers or extra dependencies:

``` r

# 1. Base R GLM / LM (extra arguments like `type` forward via `...`)
tremor_test(glm_fit, test_df, sigma = 0.1, type = "response")
tremor_test(lm_fit,  test_df, sigma = 0.1, tol = 0.05)

# 2. ranger (list `$predictions` unpacked automatically; extract positive class or full matrix)
tremor_test(
  rf_fit, test_df, sigma = 0.1,
  predict_fn = function(m, d) predict(m, data = d)$predictions
)

# 3. xgboost / lightgbm (numeric matrix input supported natively)
tremor_test(xgb_fit, X_test_mat, sigma = 0.1, ref_data = X_train_mat)

# 4. glmnet (1-column and 3D array outputs normalized automatically)
tremor_test(cv_glmnet_fit, X_test_mat, sigma = 0.1, s = "lambda.1se", type = "response")

# 5. tidymodels / workflows
tremor_test(
  wf_fit, test_df, sigma = 0.1,
  predict_fn = function(m, d) as.matrix(predict(m, new_data = d, type = "prob"))
)
```

------------------------------------------------------------------------

## End-to-End Performance Benchmark

Full end-to-end wall-clock times—**including
[`predict()`](https://rdrr.io/r/stats/predict.html)**, shrinkage
Cholesky estimation, correlated noise generation, high-confidence flip
tracking, and per-observation `max` & `q95` local Lipschitz
quantiles—comparing a vectorized base-R Monte Carlo loop
(`for (b in 1:B)` + [`chol()`](https://rdrr.io/r/base/chol.html) +
[`predict()`](https://rdrr.io/r/stats/predict.html) +
[`quantile()`](https://rdrr.io/r/stats/quantile.html)) against
[`tremor_test()`](https://aefremis.github.io/tremor/reference/tremor_test.md)
on a mixed dataset ($`p = 15`$ correlated numeric features + 5 factor
columns):

| Model & Workload | Total Predictions | Base R Loop (incl. [`predict()`](https://rdrr.io/r/stats/predict.html)) | [`tremor_test()`](https://aefremis.github.io/tremor/reference/tremor_test.md) | End-to-End Speedup |
|:---|---:|---:|---:|---:|
| [`stats::glm`](https://rdrr.io/r/stats/glm.html) (`n = 200`, `B = 500`) | 100,000 | `1.79 s` | **`0.28 s`** | **`6.4x`** |
| [`rpart::rpart`](https://rdrr.io/pkg/rpart/man/rpart.html) (`n = 200`, `B = 500`) | 100,000 | `1.73 s` | **`0.32 s`** | **`5.5x`** |
| [`stats::glm`](https://rdrr.io/r/stats/glm.html) (`n = 1,000`, `B = 300`) | 300,000 | `1.82 s` | **`0.87 s`** | **`2.1x`** |
| [`rpart::rpart`](https://rdrr.io/pkg/rpart/man/rpart.html) (`n = 1,000`, `B = 300`) | 300,000 | `1.87 s` | **`1.01 s`** | **`1.9x`** |
| [`stats::glm`](https://rdrr.io/r/stats/glm.html) (`n = 5,000`, `B = 200`) | 1,000,000 | `3.75 s` | **`2.77 s`** | **`1.4x`** |
| [`rpart::rpart`](https://rdrr.io/pkg/rpart/man/rpart.html) (`n = 5,000`, `B = 200`) | 1,000,000 | `4.13 s` | **`2.96 s`** | **`1.4x`** |

*(Median of repeated runs on R 4.3.3, Ubuntu 24.04 x86_64,
`g++ 13.3 -O2`. At `n = 5,000`, single-threaded R
[`predict()`](https://rdrr.io/r/stats/predict.html) evaluation accounts
for \>80% of elapsed time; gains increase further for multi-threaded C++
predictors like `ranger` and `xgboost` that parallelize across batched
rows.)*

Reproducible benchmark script

``` r

library(tremor)
library(data.table)

set.seed(2026)
n <- 200L; p <- 15L; B <- 500L; sig <- 0.15
Rho <- 0.65 ^ abs(outer(seq_len(p), seq_len(p), "-"))
X <- matrix(rnorm(n * p), n, p) %*% chol(Rho)
colnames(X) <- paste0("x", seq_len(p))
df <- as.data.frame(X)
for (k in 1:5) df[[paste0("seg_", k)]] <- factor(sample(letters[1:4], n, replace = TRUE))
y <- rbinom(n, 1L, plogis(drop(X %*% c(1.6, -1.3, 1.0, -0.8, 0.6, rep(0.15, p - 5L)))))
fit <- glm(y ~ ., data = cbind(y = y, df), family = binomial())

dt <- copy(df)
setDT(dt)

# Standard R Monte Carlo loop (end-to-end including predict())
system.time({
  p0 <- predict(fit, newdata = df, type = "response")
  c0 <- p0 >= 0.5; hc <- abs(p0 - 0.5) > 0.2
  Xm <- as.matrix(df[, 1:p]); S <- cov(Xm)
  R_up <- chol(0.95 * S + 0.05 * diag(diag(S)))
  flips <- matrix(0, n, B); lip <- matrix(0, n, B)
  for (b in seq_len(B)) {
    Z <- matrix(rnorm(n * p), n, p)
    d_m <- sig * sqrt(rowSums(Z * Z))
    df_p <- df; df_p[, 1:p] <- Xm + sig * (Z %*% R_up)
    pp <- predict(fit, newdata = df_p, type = "response")
    flips[, b] <- (pp >= 0.5) != c0
    lip[, b] <- abs(pp - p0) / d_m
  }
  list(flip = mean(flips), hc_flip = mean(flips[hc, ]),
       lip_q95 = apply(lip, 1L, quantile, probs = 0.95))
})

# tremor batched engine (zero-copy RcppArmadillo + data.table)
system.time(
  tremor_test(fit, dt, sigma = sig, n_rep = B, margin = 0.2, type = "response")
)
```

------------------------------------------------------------------------

## License

MIT © tremor authors
