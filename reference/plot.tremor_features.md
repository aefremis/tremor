# Plot Conditional or Group Feature Fragility Rankings

Plot Conditional or Group Feature Fragility Rankings

## Usage

``` r
# S3 method for class 'tremor_features'
plot(
  x,
  metric = "auto",
  top_n = 20L,
  engine = c("auto", "ggplot2", "base"),
  ...
)
```

## Arguments

- x:

  A `"tremor_features"` object returned by
  [`tremor_features()`](https://aefremis.github.io/tremor/reference/tremor_features.md).

- metric:

  `"auto"` (default; uses `x$primary_metric`) or the name of any numeric
  metric column in `x$ranking`.

- top_n:

  Maximum number of features/groups to display. Default is `20L`.

- engine:

  Plotting backend: `"auto"` (default), `"ggplot2"`, or `"base"`.

- ...:

  Unused; included for S3 method compatibility.

## Value

A `ggplot` object when using `"ggplot2"`, or `invisible(x)` when using
`"base"`.
