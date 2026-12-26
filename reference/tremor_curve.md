# Prediction Stability and Local Lipschitz Decay Curve Across Noise Levels

Evaluates local prediction robustness across a sequence of perturbation
intensities `sigmas`, reusing baseline predictions and the shrinkage
Cholesky factor \\L\\ across all noise levels.

## Usage

``` r
tremor_curve(
  model,
  data,
  sigmas = c(0.05, 0.1, 0.2, 0.3, 0.5),
  features = NULL,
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
  keep_runs = FALSE,
  ...
)
```

## Arguments

- model:

  A trained model object passed as the first argument to `predict_fn`.

- data:

  A `data.frame`, `data.table`, or numeric `matrix` of test observations
  to evaluate. Never mutated in-place.

- sigmas:

  Numeric vector of non-negative perturbation intensities (sorted
  ascending and deduplicated automatically). Default is
  `c(0.05, 0.1, 0.2, 0.3, 0.5)`.

- features:

  Optional character vector (or integer column indices for matrices
  without column names) of numeric features to perturb. When `NULL`
  (default), all numeric columns in `data` (excluding any formula
  response variable detected on `model` and any zero-variance columns)
  are perturbed.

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

- keep_runs:

  Logical; if `TRUE`, retains each individual `"tremor_test"` result in
  `$runs`. Default is `FALSE`.

- ...:

  Additional arguments forwarded to `predict_fn(model, newdata, ...)`,
  such as `type = "response"` or `type = "prob"`.

## Value

An S3 object of class `"tremor_curve"` containing:

- `curve`:

  A tidy `data.table` with columns `sigma`, `metric`, `estimate`, `sd`,
  `se`, `ci_lower`, and `ci_upper`.

- `runs`:

  Named list of `"tremor_test"` objects when `keep_runs = TRUE`,
  otherwise `NULL`.

- `params`:

  Configuration metadata.

## Examples

``` r
fit <- lm(mpg ~ wt + hp + qsec, data = mtcars)
set.seed(42)
crv <- tremor_curve(fit, mtcars, sigmas = c(0.05, 0.15, 0.3), n_rep = 25L)
print(crv)
#> <tremor_curve> task: reg | n = 32 | features = 10 | sigmas = [0.05, 0.15, 0.30] | n_rep = 25
#> 
#>  sigma stability exceed_rate rel_drift abs_drift lip_q95_mean lip_max_mean
#>   0.05    0.9938      0.0063    0.0113    0.2127       3.0554       3.6038
#>   0.15    0.7588      0.2412    0.0361    0.6572       3.0325       3.6008
#>   0.30    0.4575      0.5425    0.0746    1.3446       3.0831       3.6484
```
