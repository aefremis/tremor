# Conditional and Group Feature Fragility Ranking

Ranks individual numeric features (or user-defined feature groups) by
how much perturbing each subset degrades prediction stability while
holding all remaining features fixed. In `"conditional"` mode (default),
perturbations use the Schur-complement conditional covariance
\\\Sigma\_{S \mid -S} = \Sigma\_{S,S} -
\Sigma\_{S,-S}\Sigma\_{-S,-S}^{-1}\Sigma\_{-S,S}\\ so draws respect
feature correlations and stay on-manifold.

## Usage

``` r
tremor_features(
  model,
  data,
  features = NULL,
  groups = NULL,
  mode = c("conditional", "marginal"),
  sigma = 0.1,
  n_rep = 100L,
  lambda = 0.05,
  task = c("auto", "prob", "class", "reg"),
  predict_fn = stats::predict,
  ref_data = NULL,
  lower = NULL,
  upper = NULL,
  threshold = 0.5,
  margin = 0.1,
  tol = 0.05,
  eps = 1e-08,
  q = 0.95,
  max_rows = 100000L,
  conf_level = 0.95,
  ...
)
```

## Arguments

- model:

  A trained model object passed as the first argument to `predict_fn`.

- data:

  A `data.frame`, `data.table`, or numeric `matrix` of test observations
  to evaluate. Never mutated in-place.

- features:

  Optional character vector (or integer column indices for matrices
  without column names) of numeric features to perturb. When `NULL`
  (default), all numeric columns in `data` (excluding any formula
  response variable detected on `model` and any zero-variance columns)
  are perturbed.

- groups:

  Optional named `list` of character vectors defining feature groups to
  perturb jointly (e.g., `list(bp = c("sbp", "dbp"))`). When `NULL`
  (default), each active numeric feature is evaluated individually.

- mode:

  Perturbation geometry when holding non-target features fixed:
  `"conditional"` (default, Schur-complement conditional covariance
  \\\Sigma\_{S \mid -S}\\) or `"marginal"` (unconditional submatrix
  \\\Sigma\_{S,S}\\).

- sigma:

  Non-negative scalar noise intensity (in Mahalanobis / Cholesky
  standard deviation units). Default is `0.1`.

- n_rep:

  Positive integer number of Monte Carlo perturbation repetitions per
  observation. Default is `100L`.

- lambda:

  Shrinkage intensity in `[0, 1]` toward the diagonal variance matrix
  when estimating feature covariance. Default is `0.05`.

- task:

  Prediction task type: `"auto"` (default), `"prob"` (binary probability
  vector or \\N \times K\\ multiclass probability matrix), `"class"`
  (hard class labels), or `"reg"` (continuous regression).

- predict_fn:

  Prediction function with signature `function(model, newdata, ...)`.
  Defaults to [stats::predict](https://rdrr.io/r/stats/predict.html).

- ref_data:

  Optional reference `data.frame`, `data.table`, or numeric `matrix`
  (e.g., training data) used to estimate the shrinkage covariance
  matrix. Defaults to `NULL` (uses complete cases of `data`).

- lower, upper:

  Optional numeric vectors of per-feature lower/upper clamping bounds.
  Can be named by feature name or positional matching `features` (with
  `NA` or `-Inf`/`Inf` meaning unbounded).

- threshold:

  Classification probability cutoff in `(0, 1)` for binary `"prob"`
  tasks. Default is `0.5`.

- margin:

  High-confidence probability margin \\\ge 0\\. Observations with
  baseline margin `> margin` are included in `hc_flip_rate`. Default is
  `0.1`.

- tol:

  Relative drift tolerance \\\ge 0\\ for regression exceedance rate
  (`exceed_rate`). Default is `0.05` (5%).

- eps:

  Positive denominator floor \\\> 0\\ for relative regression drift
  \\\|\hat{y}' - \hat{y}\_0\| / \max(\|\hat{y}\_0\|, \epsilon)\\.
  Default is `1e-8`.

- q:

  Quantile probability in `[0, 1]` for the empirical local Lipschitz
  quantile (`lip_q95`). Default is `0.95`.

- max_rows:

  Maximum number of perturbed rows evaluated per `predict_fn` chunk
  (minimum `nrow(data)` per chunk). Default is `100000L`.

- conf_level:

  Confidence level in `(0, 1)` for Monte Carlo confidence intervals
  across repetitions. Default is `0.95`.

- ...:

  Additional arguments forwarded to `predict_fn(model, newdata, ...)`,
  such as `type = "response"` or `type = "prob"`.

## Value

An S3 object of class `"tremor_features"` containing:

- `ranking`:

  A `data.table` of features/groups sorted from most to least fragile.

- `primary_metric`:

  Name of the primary fragility metric used for ranking
  (`"mw_fragility"`, `"flip_rate"`, or `"exceed_rate"`).

- `params`:

  Configuration metadata.

## Examples

``` r
fit <- lm(mpg ~ wt + hp + qsec, data = mtcars)
set.seed(42)
feats <- tremor_features(
  fit, mtcars,
  features = c("wt", "hp", "qsec"),
  sigma = 0.15, n_rep = 25L
)
print(feats)
#> <tremor_features> task: reg | mode: conditional | n = 32 | sigma = 0.15 | n_rep = 25
#> 
#>  feature n_features exceed_rate ci_lower ci_upper rel_drift abs_drift
#>       wt          1      0.0488   0.0353   0.0622    0.0188    0.3455
#>       hp          1      0.0000   0.0000   0.0000    0.0042    0.0771
#>     qsec          1      0.0000   0.0000   0.0000    0.0040    0.0728
#>  lip_q95_mean lip_max_mean stability
#>        2.9839       2.9839    0.9512
#>        0.6414       0.6414    1.0000
#>        0.6058       0.6058    1.0000
```
