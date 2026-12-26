# Plot Observation-Level Local Fragility Diagnostics

Plot Observation-Level Local Fragility Diagnostics

## Usage

``` r
# S3 method for class 'tremor_test'
plot(
  x,
  type = c("auto", "fragility", "lipschitz"),
  engine = c("auto", "ggplot2", "base"),
  ...
)
```

## Arguments

- x:

  A `"tremor_test"` object returned by
  [`tremor_test()`](https://aefremis.github.io/tremor/reference/tremor_test.md).

- type:

  Diagnostic view: `"auto"` (default; margin vs. flip rate for
  probability tasks, baseline prediction vs. `lip_q95` for regression,
  ranked flip rate for hard classes), `"fragility"`, or `"lipschitz"`.

- engine:

  Plotting backend: `"auto"` (default), `"ggplot2"`, or `"base"`.

- ...:

  Unused; included for S3 method compatibility.

## Value

A `ggplot` object when using `"ggplot2"`, or `invisible(x)` when using
`"base"`.
