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
| **1. Independent column noise** | Perturbing correlated features independently invents impossible combinations (e.g., *short & very heavy*) where models behave erratically. | **Pillar 1:** Correlated perturbations that follow your data’s real shape, respecting domain bounds and missing values. |
| **2. Raw flip rate only** | Treats a harmless borderline flip (`0.51 -> 0.49`) identically to a confident collapse (`0.85 -> 0.40`), and misses steep drops (`0.95 -> 0.55`) that don’t cross `0.50`. | **Pillar 2:** Margin-aware flip metrics (**High-Confidence Flip Rate**, **Margin-Weighted Fragility**) plus **Local Steepness** (Lipschitz slope). |
| **3. Per-iteration R [`predict()`](https://rdrr.io/r/stats/predict.html) loop** | Calling [`predict()`](https://rdrr.io/r/stats/predict.html) hundreds of times in an R loop pays dispatch and table-copy overhead on every iteration. | **Pillar 3:** Memory-capped **batched inference** in `RcppArmadillo` with in-place [`data.table::set()`](https://rdrr.io/pkg/data.table/man/assign.html) column swaps. |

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

Under a `0.15`-SD correlated nudge, **0.00%** of the GLM’s confident
predictions (`margin > 0.20` from `0.50`) flip and its 95th-percentile
local steepness is **0.36**. On the same observations, **22.39%** of the
overfitted tree’s confident predictions collapse across sharp splits,
with a 95th-percentile local steepness of **11.94** (**33× steeper**).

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

### Pillar 1: Perturbations That Respect Real Data Correlations

Real-world features move together—taller people generally weigh more,
and higher-income borrowers qualify for larger loans. If you add
independent random noise to each column separately, you test your model
on impossible combinations (like *very short & very heavy*) that never
occur in production.

![Why correlated perturbations matter: Height
vs. Weight](reference/figures/pillar-1-manifold.png)

Why correlated perturbations matter: Height vs. Weight

- **Follows the data’s natural ellipse:** `tremor` learns how your
  numeric features co-move (with light shrinkage so collinear or wide
  datasets never break) and nudges features together along realistic
  directions.
- **Scale-free step sizes:** Step sizes are measured in
  correlation-aware standard deviations (Mahalanobis distance), so
  nudging height in centimeters and income in euros are compared on
  equal footing—while automatically honoring domain bounds (`lower` /
  `upper`) and preserving `NA`s.
- **On-manifold feature ranking:** When
  [`tremor_features()`](https://aefremis.github.io/tremor/reference/tremor_features.md)
  tests a single feature while holding correlated features fixed, it
  automatically restricts nudges to the variation that is actually
  realistic given those fixed features.

------------------------------------------------------------------------

### Pillar 2: Seeing the Difference Between a Flat Beach and a Cliff

Picture your model’s predicted probability surface as **terrain**, and
the `0.50` decision cutoff as **sea level**. Raw flip rate only asks
*“Did this prediction cross sea level?”*—ignoring where the observation
started and how steep the drop was.

![Why raw flip rates mislead: Probability terrain vs. 0.50 sea
level](reference/figures/pillar-2-terrain.png)

Why raw flip rates mislead: Probability terrain vs. 0.50 sea level

When nudged by the exact same small, realistic amount:

| Observation | Prediction Shift | Flipped? | What Actually Happened | How `tremor` Diagnoses It |
|:---|:--:|:--:|:---|:---|
| **A: Flat Beach** | `0.51 -> 0.49` | Yes | Sitting right on the `0.50` cutoff; gentle slope. | Ignored by **`hc_flip_rate`**; low steepness (**`0.20`**). |
| **B: Cliff Edge** | `0.85 -> 0.40` | Yes | Confident prediction fell off a sharp split. | Flagged by **`hc_flip_rate`**, **`mw_fragility`**, and high steepness (**`4.50`**). |
| **C: Hidden Cliff** | `0.95 -> 0.55` | **No** | Plunged 40 points without crossing `0.50`—missed by flip rate! | Immediately caught by **Local Steepness** (`lip_q95` / `lip_max` = **`4.00`**). |

*(The same local steepness metric works identically for **regression**
and **multiclass probabilities**, even when no binary cutoff exists. See
[`vignette("why-tremor")`](https://aefremis.github.io/tremor/articles/why-tremor.md)
for full mathematical details.)*

------------------------------------------------------------------------

### Pillar 3: Batched Inference Instead of Slow R Loops

Drawing random numbers in R is already fast—the real bottleneck in
stress-testing is **calling
[`predict()`](https://rdrr.io/r/stats/predict.html) hundreds of times
inside an R `for` loop**, rebuilding tables and paying R dispatch
overhead on every single repetition.

![Standard R loop vs. tremor batched
engine](reference/figures/pillar-3-batching.png)

Standard R loop vs. tremor batched engine

- **Memory-capped chunks (`max_rows`):** `tremor` packs hundreds of
  Monte Carlo repetitions into a few memory-safe chunks, letting
  multi-threaded C++ models (`ranger`, `xgboost`, `lightgbm`) saturate
  all CPU cores in one vectorized call.
- **Zero-copy column swaps:** Untouched categorical, ID, and date
  columns are never copied across
  repetitions—[`data.table::set()`](https://rdrr.io/pkg/data.table/man/assign.html)
  swaps only the perturbed numeric columns in-place, and C++ summarizes
  all flips, confidence intervals, and steepness quantiles in a single
  pass.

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
