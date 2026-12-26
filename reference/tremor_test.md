# Local Prediction Robustness Test under Correlated Feature Perturbations

Stress-tests a trained model around `data` by injecting correlated
Gaussian perturbations \\\Delta X = \sigma Z L^\top\\ using a shrinkage
covariance Cholesky factor \\L\\, evaluating `predict_fn` in
memory-capped batches via
[`data.table::set()`](https://rdrr.io/pkg/data.table/man/assign.html),
and aggregating local Lipschitz and task-aware fragility metrics in C++.

## Usage

``` r
tremor_test(
  model,
  data,
  features = NULL,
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

An S3 object of class `"tremor_test"` containing:

- `summary`:

  A `data.table` of dataset-level estimates, Monte Carlo `sd`, `se`, and
  confidence bounds (`ci_lower`, `ci_upper`).

- `obs`:

  A `data.table` of per-observation local robustness and Lipschitz
  metrics.

- `reps`:

  A `data.table` of per-repetition dataset averages.

- `params`:

  A list of configuration and geometry metadata.

## Examples

``` r
fit <- lm(mpg ~ wt + hp + qsec, data = mtcars)
set.seed(42)
res <- tremor_test(fit, mtcars, sigma = 0.1, n_rep = 30L)
print(res)
#> <tremor_test> task: reg | n = 32 | features = 10 | sigma = 0.1 | n_rep = 30 | lambda = 0.05
#> 
#> Summary:
#>        metric estimate     sd     se ci_lower ci_upper
#>     stability   0.9104 0.0432 0.0079   0.8943   0.9266
#>   exceed_rate   0.0896 0.0432 0.0079   0.0734   0.1057
#>     rel_drift   0.0224 0.0033 0.0006   0.0212   0.0237
#>     abs_drift   0.4135 0.0614 0.0112   0.3905   0.4364
#>  lip_q95_mean   3.0235     NA     NA       NA       NA
#>  lip_max_mean   3.6215     NA     NA       NA       NA
head(res$obs)
#>    row_id    pred0 abs_drift  rel_drift exceed_rate  lip_q95  lip_max
#>     <int>    <num>     <num>      <num>       <num>    <num>    <num>
#> 1:      1 22.63835 0.4463453 0.01971634  0.00000000 3.052026 3.391054
#> 2:      2 21.81292 0.3028112 0.01388219  0.00000000 2.260211 2.906448
#> 3:      3 25.34726 0.4036574 0.01592509  0.03333333 2.899738 3.638481
#> 4:      4 21.56715 0.4289523 0.01988915  0.03333333 3.042384 3.459433
#> 5:      5 18.19176 0.4889791 0.02687916  0.16666667 2.975483 3.597682
#> 6:      6 20.98681 0.3867019 0.01842595  0.03333333 2.903403 3.867916
#>    n_valid_lip
#>          <int>
#> 1:          30
#> 2:          30
#> 3:          30
#> 4:          30
#> 5:          30
#> 6:          30
```
