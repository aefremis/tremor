# Package index

## Robustness Testing & Diagnostics

Core functions for evaluating local prediction stability, sweeping noise
decay curves, and ranking conditional or group feature fragility.

- [`tremor_test()`](https://aefremis.github.io/tremor/reference/tremor_test.md)
  : Local Prediction Robustness Test under Correlated Feature
  Perturbations
- [`tremor_curve()`](https://aefremis.github.io/tremor/reference/tremor_curve.md)
  : Prediction Stability and Local Lipschitz Decay Curve Across Noise
  Levels
- [`tremor_features()`](https://aefremis.github.io/tremor/reference/tremor_features.md)
  : Conditional and Group Feature Fragility Ranking

## Visualization

S3 plotting methods for stability decay curves, local Lipschitz
profiles, feature fragility rankings, and observation-level margin
diagnostics.

- [`plot(`*`<tremor_curve>`*`)`](https://aefremis.github.io/tremor/reference/plot.tremor_curve.md)
  : Plot Stability and Local Lipschitz Decay Curves
- [`plot(`*`<tremor_features>`*`)`](https://aefremis.github.io/tremor/reference/plot.tremor_features.md)
  : Plot Conditional or Group Feature Fragility Rankings
- [`plot(`*`<tremor_test>`*`)`](https://aefremis.github.io/tremor/reference/plot.tremor_test.md)
  : Plot Observation-Level Local Fragility Diagnostics
