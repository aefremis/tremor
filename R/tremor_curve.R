#' Prediction Stability and Local Lipschitz Decay Curve Across Noise Levels
#'
#' Evaluates local prediction robustness across a sequence of perturbation
#' intensities `sigmas`, reusing baseline predictions and the shrinkage Cholesky
#' factor \eqn{L} across all noise levels.
#'
#' @inheritParams tremor_test
#' @param sigmas Numeric vector of non-negative perturbation intensities
#'   (sorted ascending and deduplicated automatically). Default is
#'   `c(0.05, 0.1, 0.2, 0.3, 0.5)`.
#' @param keep_runs Logical; if `TRUE`, retains each individual `"tremor_test"`
#'   result in `$runs`. Default is `FALSE`.
#'
#' @return An S3 object of class `"tremor_curve"` containing:
#' \describe{
#'   \item{`curve`}{A tidy `data.table` with columns `sigma`, `metric`,
#'     `estimate`, `sd`, `se`, `ci_lower`, and `ci_upper`.}
#'   \item{`runs`}{Named list of `"tremor_test"` objects when
#'     `keep_runs = TRUE`, otherwise `NULL`.}
#'   \item{`params`}{Configuration metadata.}
#' }
#'
#' @examples
#' fit <- lm(mpg ~ wt + hp + qsec, data = mtcars)
#' set.seed(42)
#' crv <- tremor_curve(fit, mtcars, sigmas = c(0.05, 0.15, 0.3), n_rep = 25L)
#' print(crv)
#'
#' @export
tremor_curve <- function(
  model, data, sigmas = c(0.05, 0.1, 0.2, 0.3, 0.5), features = NULL,
  n_rep = 100L, lambda = 0.05, task = c("auto", "prob", "class", "reg"),
  predict_fn = stats::predict, ref_data = NULL, lower = NULL, upper = NULL,
  threshold = 0.5, margin = 0.1, tol = 0.05, eps = 1e-8, q = 0.95,
  max_rows = 100000L, conf_level = 0.95, keep_runs = FALSE, ...
) {
  bad_sig <- !is.numeric(sigmas) || length(sigmas) < 1L || anyNA(sigmas) ||
    any(!is.finite(sigmas)) || any(sigmas < 0)
  if (bad_sig) {
    stop(
      "'sigmas' must be a non-empty numeric vector of finite >= 0 values.",
      call. = FALSE
    )
  }
  # Sort ascending and deduplicate noise intensities for a monotonic sweep
  sigmas <- sort(unique(as.double(sigmas)))

  # Precompute baseline predictions f(X) and Cholesky factor L once; only the
  # scalar multiplier sigma changes across Delta X = sigma * Z * L'.
  prep <- .tremor_prepare(
    model = model, data = data, features = features, lambda = lambda,
    task = match.arg(task), predict_fn = predict_fn, ref_data = ref_data,
    lower = lower, upper = upper, conf_level = conf_level, ...
  )

  curve_parts <- vector("list", length(sigmas))
  runs_list <- if (isTRUE(keep_runs)) vector("list", length(sigmas)) else NULL

  for (idx in seq_along(sigmas)) {
    s <- sigmas[idx]
    run <- .tremor_run_core(
      prep = prep, model = model, data = data, sigma = s, n_rep = n_rep,
      predict_fn = predict_fn, threshold = threshold, margin = margin,
      tol = tol, eps = eps, q = q, max_rows = max_rows,
      conf_level = conf_level, ...
    )
    # Tag summary rows with current sigma in-place before binding all levels
    part <- data.table::copy(run$summary)
    data.table::set(part, j = "sigma", value = s)
    data.table::setcolorder(part, "sigma")
    curve_parts[[idx]] <- part
    if (isTRUE(keep_runs)) runs_list[[idx]] <- run
  }

  if (isTRUE(keep_runs)) names(runs_list) <- format(sigmas, trim = TRUE)

  structure(
    list(
      curve = data.table::rbindlist(curve_parts),
      runs = runs_list,
      params = list(
        sigmas = sigmas, n_rep = as.integer(n_rep), lambda = prep$lambda,
        task = prep$task, subtask = prep$subtask, n_obs = prep$n,
        features = prep$active_features,
        excluded_features = prep$excluded_features,
        threshold = threshold, margin = margin, tol = tol, eps = eps, q = q,
        conf_level = conf_level
      )
    ),
    class = "tremor_curve"
  )
}

#' @export
print.tremor_curve <- function(x, digits = 4L, ...) {
  p <- x$params
  cat(sprintf(
    paste0(
      "<tremor_curve> task: %s | n = %d | features = %d | ",
      "sigmas = [%s] | n_rep = %d\n\n"
    ),
    p$subtask, p$n_obs, length(p$features),
    paste(format(p$sigmas, trim = TRUE), collapse = ", "), p$n_rep
  ))
  # Pivot long curve estimates into a compact sigma-by-metric summary table
  wide <- data.table::dcast(
    x$curve,
    stats::as.formula("sigma ~ metric"),
    value.var = "estimate"
  )
  data.table::setcolorder(wide, c("sigma", unique(x$curve$metric)))
  .print_dt(wide, digits = digits)
  invisible(x)
}
