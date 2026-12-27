# Why tremor? Manifold-Aware Local Robustness Testing

## The Pre-Deployment Question

Before deploying a credit-scoring, clinical-risk, pricing, or
forecasting model, validation teams face a fundamental local stability
question:

> *If incoming feature values shift slightly in realistic ways, does the
> model respond smoothly—or does it fall off a hidden decision cliff?*

Standard ad-hoc scripts inject independent Gaussian noise into each
column and count how often predicted classes flip. In practice, that
approach fails for three reasons:

1.  **Independent marginal noise breaks feature correlations**, testing
    models on impossible off-manifold combinations (e.g., taller *and*
    much lighter).
2.  **Raw flip rates conflate benign boundary noise with brittle
    collapses**, treating $`p = 0.51 \to 0.49`$ identically to
    $`p = 0.85 \to 0.40`$ while missing steep probability drops
    ($`p = 0.95 \to 0.55`$) that stay on the same side of the threshold.
3.  **R-level [`predict()`](https://rdrr.io/r/stats/predict.html) loops
    bottleneck on S3 dispatch and data coercion**, paying per-call
    overhead hundreds of times instead of feeding vectorized chunks to
    compiled predictors.

`tremor` addresses each flaw through three pillars.

------------------------------------------------------------------------

## Pillar 1: Manifold-Aware Perturbations

Consider two positively correlated features—**Height (cm)**
($`\text{SD} = 10`$) and **Weight (kg)** ($`\text{SD} = 10`$) with
correlation $`r = 0.8`$:

``` r

sigma_mat <- matrix(c(100, 80, 80, 100), nrow = 2)

nudge_realistic   <- c(5,  5)  # taller AND heavier (along the data ellipse)
nudge_unrealistic <- c(5, -5)  # taller AND lighter (against the data ellipse)

# Euclidean distance scores both perturbations identically:
c(
  euclid_realistic   = sqrt(sum(nudge_realistic^2)),
  euclid_unrealistic = sqrt(sum(nudge_unrealistic^2))
)
#>   euclid_realistic euclid_unrealistic 
#>           7.071068           7.071068

# Mahalanobis distance reveals the off-manifold shock is 3x more extreme:
c(
  mahal_realistic   = sqrt(mahalanobis(nudge_realistic,   c(0, 0), sigma_mat)),
  mahal_unrealistic = sqrt(mahalanobis(nudge_unrealistic, c(0, 0), sigma_mat))
)
#>   mahal_realistic mahal_unrealistic 
#>         0.5270463         1.5811388
```

`tremor` estimates a shrinkage-regularized covariance matrix
$`\hat{\Sigma}_\lambda = (1 - \lambda)\hat{\Sigma} + \lambda \operatorname{diag}(\hat{\Sigma})`$
(positive-definite even when features are collinear or $`n < p`$),
factors $`\hat{\Sigma}_\lambda = L L^\top`$, and generates perturbations
$`\Delta x = \sigma L z`$ with $`z \sim \mathcal{N}(0, I_p)`$. Because
$`L`$ cancels inside $`(\sigma L z)^\top (L L^\top)^{-1} (\sigma L z)`$,
the exact Mahalanobis distance reduces to $`\sigma \lVert z \rVert_2`$
with zero matrix inversion:

``` r

l_mat <- t(chol(sigma_mat))
z     <- c(0.6, -0.8)
sigma <- 0.1
dx    <- as.vector(sigma * (l_mat %*% z))

c(
  full_quadratic_form = sqrt(mahalanobis(dx, c(0, 0), sigma_mat)),
  cholesky_shortcut   = sigma * sqrt(sum(z^2))
)
#> full_quadratic_form   cholesky_shortcut 
#>                 0.1                 0.1
```

When domain bounds (`lower` / `upper`) or partial `NA`s modify
$`\Delta x`$, `tremor` automatically recomputes the exact post-clamp or
observed-subspace Mahalanobis distance via batched triangular solves.

------------------------------------------------------------------------

## Pillar 2: Margin-Aware & Local Lipschitz Diagnostics

Think of a classifier’s probability surface as **terrain** and the
`0.50` cutoff as **sea level**. Consider three observations nudged by
the exact same Mahalanobis step $`d_M = 0.10`$:

``` r

p0 <- c(A_beach = 0.51, B_cliff = 0.85, C_hidden_cliff = 0.95)
p1 <- c(A_beach = 0.49, B_cliff = 0.40, C_hidden_cliff = 0.55)
d_m <- c(0.10, 0.10, 0.10)

# 1. Raw flips flag A and B equally, and miss C completely:
flips <- (p1 >= 0.5) != (p0 >= 0.5)
flips
#>        A_beach        B_cliff C_hidden_cliff 
#>           TRUE           TRUE          FALSE

# 2. High-confidence flips (|p0 - 0.5| > 0.20) isolate genuine collapse (B):
high_conf <- abs(p0 - 0.5) > 0.20
flips[high_conf]
#>        B_cliff C_hidden_cliff 
#>           TRUE          FALSE

# 3. Empirical Local Lipschitz slope |p1 - p0| / d_m catches both B and C:
round(abs(p1 - p0) / d_m, 2)
#>        A_beach        B_cliff C_hidden_cliff 
#>            0.2            4.5            4.0
```

------------------------------------------------------------------------

## Catching Brittle Models in Practice

Let’s compare a smooth logistic regression (`glm`) against an overfitted
deep decision tree (`rpart`) on correlated synthetic data:

``` r

library(tremor)

set.seed(42)
n  <- 400L
x1 <- rnorm(n)
x2 <- 0.85 * x1 + sqrt(1 - 0.85^2) * rnorm(n)
x3 <- rnorm(n)
x4 <- rnorm(n)
y  <- rbinom(n, 1L, plogis(2.0 * x1 - 1.3 * x2 + 0.9 * x3))
df <- data.frame(y = y, x1 = x1, x2 = x2, x3 = x3, x4 = x4)

fit_glm  <- glm(y ~ x1 + x2 + x3 + x4, data = df, family = binomial())
fit_tree <- rpart::rpart(
  factor(y) ~ x1 + x2 + x3 + x4, data = df, method = "class",
  control = rpart::rpart.control(cp = 0.001, minsplit = 5L, maxdepth = 15L)
)

set.seed(101)
res_glm <- tremor_test(
  fit_glm, df,
  sigma = 0.15, n_rep = 80L, margin = 0.20, type = "response"
)
print(res_glm)
#> <tremor_test> task: binary_prob | n = 400 | features = 4 | sigma = 0.15 | n_rep = 80 | lambda = 0.05
#> 
#> Summary:
#>        metric estimate     sd     se ci_lower ci_upper
#>     stability   0.9533 0.0097 0.0011   0.9512   0.9555
#>     flip_rate   0.0467 0.0097 0.0011   0.0445   0.0488
#>  hc_flip_rate   0.0000 0.0000 0.0000   0.0000   0.0000
#>  mw_fragility   0.0029 0.0007 0.0001   0.0027   0.0030
#>    prob_shift   0.0299 0.0013 0.0001   0.0296   0.0302
#>  lip_q95_mean   0.2172     NA     NA       NA       NA
#>  lip_max_mean   0.2483     NA     NA       NA       NA

set.seed(101)
res_tree <- tremor_test(
  fit_tree, df,
  features = c("x1", "x2", "x3", "x4"),
  sigma = 0.15, n_rep = 80L, margin = 0.20,
  predict_fn = function(m, d) predict(m, d, type = "prob")[, "1"]
)
print(res_tree)
#> <tremor_test> task: binary_prob | n = 400 | features = 4 | sigma = 0.15 | n_rep = 80 | lambda = 0.05
#> 
#> Summary:
#>        metric estimate     sd     se ci_lower ci_upper
#>     stability   0.7786 0.0140 0.0016   0.7755   0.7817
#>     flip_rate   0.2214 0.0140 0.0016   0.2183   0.2245
#>  hc_flip_rate   0.2168 0.0148 0.0017   0.2135   0.2200
#>  mw_fragility   0.1923 0.0134 0.0015   0.1893   0.1953
#>    prob_shift   0.2032 0.0124 0.0014   0.2005   0.2060
#>  lip_q95_mean   2.6952     NA     NA       NA       NA
#>  lip_max_mean   4.7015     NA     NA       NA       NA

# Spotlighting high-confidence flips (points right of the dashed margin cutoff)
plot(res_tree)
```

![](why-tremor_files/figure-html/unnamed-chunk-5-1.png)

All [`plot()`](https://rdrr.io/r/graphics/plot.default.html) methods
return publication-styled `ggplot2` objects (14pt base typography, clean
white canvas, natural-language axis labels with units, and a
colorblind-safe Okabe-Ito palette) that you can further customize with
standard `ggplot2` layers (or save at print resolution via
`ggplot2::ggsave(..., dpi = 800)`).

### Sweeping Perturbation Intensity (`tremor_curve()`)

``` r

set.seed(101)
crv_tree <- tremor_curve(
  fit_tree, df,
  features = c("x1", "x2", "x3", "x4"),
  sigmas = c(0.05, 0.10, 0.20, 0.35, 0.50),
  n_rep = 60L, margin = 0.20,
  predict_fn = function(m, d) predict(m, d, type = "prob")[, "1"]
)
plot(crv_tree)
```

![](why-tremor_files/figure-html/unnamed-chunk-6-1.png)

### Conditional vs. Group Feature Fragility (`tremor_features()`)

When attributing fragility to individual features, holding `x2` fixed
while perturbing `x1` across its full unconditional variance would
create off-manifold combinations because
$`\operatorname{Corr}(x_1, x_2) = 0.85`$. By default
(`mode = "conditional"`),
[`tremor_features()`](https://aefremis.github.io/tremor/reference/tremor_features.md)
uses the Schur-complement conditional covariance $`\Sigma_{S \mid -S}`$:

``` r

set.seed(101)
feats <- tremor_features(
  fit_glm, df,
  sigma = 0.15, n_rep = 80L, margin = 0.20, type = "response"
)
print(feats)
#> <tremor_features> task: binary_prob | mode: conditional | n = 400 | sigma = 0.15 | n_rep = 80
#> 
#>  feature n_features mw_fragility ci_lower ci_upper flip_rate hc_flip_rate
#>       x3          1       0.0015   0.0014   0.0016    0.0328            0
#>       x1          1       0.0012   0.0011   0.0013    0.0294            0
#>       x2          1       0.0003   0.0003   0.0004    0.0153            0
#>       x4          1       0.0001   0.0001   0.0001    0.0060            0
#>  prob_shift lip_q95_mean lip_max_mean stability
#>      0.0213       0.1845       0.1878    0.9673
#>      0.0187       0.1629       0.1654    0.9706
#>      0.0101       0.0866       0.0873    0.9847
#>      0.0046       0.0391       0.0393    0.9940
plot(feats)
```

![](why-tremor_files/figure-html/unnamed-chunk-7-1.png)
