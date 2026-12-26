# Plot Stability and Local Lipschitz Decay Curves

Visualizes a `"tremor_curve"` object using publication-styled `ggplot2`
(when installed) or base R `graphics`. By default (`metric = "auto"`),
renders a two-panel **Stability & Local Lipschitz Profile** for
continuous/probability models, or a single-panel **Stability Decay
Curve** for hard-label classifiers.

## Usage

``` r
# S3 method for class 'tremor_curve'
plot(x, metric = "auto", engine = c("auto", "ggplot2", "base"), ...)
```

## Arguments

- x:

  A `"tremor_curve"` object returned by
  [`tremor_curve()`](https://aefremis.github.io/tremor/reference/tremor_curve.md).

- metric:

  `"auto"` (default), `"profile"` (two-panel stability + local Lipschitz
  profile), or the name of a specific metric in `x$curve$metric` (e.g.,
  `"stability"`, `"hc_flip_rate"`, `"mw_fragility"`, `"exceed_rate"`,
  `"rel_drift"`, `"lip_q95_mean"`).

- engine:

  Plotting backend: `"auto"` (default; uses `ggplot2` if installed,
  otherwise base `graphics`), `"ggplot2"`, or `"base"`.

- ...:

  Unused; included for S3 method compatibility.

## Value

A `ggplot` object when using the `"ggplot2"` engine, or `invisible(x)`
when using the `"base"` engine.

## Examples

``` r
fit <- lm(mpg ~ wt + hp, data = mtcars)
crv <- tremor_curve(fit, mtcars, sigmas = c(0.05, 0.2), n_rep = 20L)
plot(crv)

```
