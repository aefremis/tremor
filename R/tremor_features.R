#' Conditional and Group Feature Fragility Ranking
#'
#' Ranks individual numeric features (or user-defined feature groups) by how
#' much perturbing each subset degrades prediction stability while holding all
#' remaining features fixed. In `"conditional"` mode (default), perturbations
#' use the Schur-complement conditional covariance
#' \eqn{\Sigma_{S \mid -S} = \Sigma_{S,S} - \Sigma_{S,-S}\Sigma_{-S,-S}^{-1}\Sigma_{-S,S}}
#' so draws respect feature correlations and stay on-manifold.
#'
#' @inheritParams tremor_test
#' @param groups Optional named `list` of character vectors defining feature
#'   groups to perturb jointly (e.g., `list(bp = c("sbp", "dbp"))`). When `NULL`
#'   (default), each active numeric feature is evaluated individually.
#' @param mode Perturbation geometry when holding non-target features fixed:
#'   `"conditional"` (default, Schur-complement conditional covariance
#'   \eqn{\Sigma_{S \mid -S}}) or `"marginal"` (unconditional submatrix
#'   \eqn{\Sigma_{S,S}}).
#'
#' @return An S3 object of class `"tremor_features"` containing:
#' \describe{
#'   \item{`ranking`}{A `data.table` of features/groups sorted from most to
#'     least fragile.}
#'   \item{`primary_metric`}{Name of the primary fragility metric used for
#'     ranking (`"mw_fragility"`, `"flip_rate"`, or `"exceed_rate"`).}
#'   \item{`params`}{Configuration metadata.}
#' }
#'
#' @examples
#' fit <- lm(mpg ~ wt + hp + qsec, data = mtcars)
#' set.seed(42)
#' feats <- tremor_features(
#'   fit, mtcars,
#'   features = c("wt", "hp", "qsec"),
#'   sigma = 0.15, n_rep = 25L
#' )
#' print(feats)
#'
#' @export
tremor_features <- function(
    model, data, features = NULL, groups = NULL,
    mode = c("conditional", "marginal"), sigma = 0.1, n_rep = 100L,
    lambda = 0.05, task = c("auto", "prob", "class", "reg"),
    predict_fn = stats::predict, ref_data = NULL, lower = NULL, upper = NULL,
    threshold = 0.5, margin = 0.1, tol = 0.05, eps = 1e-8, q = 0.95,
    max_rows = 100000L, conf_level = 0.95, ...) {

  mode <- match.arg(mode)
  features_prep <- features

  if (!is.null(groups)) {
    if (!is.list(groups) || length(groups) < 1L ||
        is.null(names(groups)) || any(!nzchar(names(groups)))) {
      stop("'groups' must be a non-empty named list of feature name vectors.", call. = FALSE)
    }
    if (any(!vapply(groups, function(g) is.character(g) && length(g) >= 1L && !anyNA(g), logical(1L)))) {
      stop("Each element of 'groups' must be a non-empty character vector of feature names.", call. = FALSE)
    }
    if (!is.null(features)) {
      features_prep <- unique(c(features, unlist(groups, use.names = FALSE)))
    }
  }

  prep <- .tremor_prepare(
    model = model, data = data, features = features_prep, lambda = lambda,
    task = match.arg(task), predict_fn = predict_fn, ref_data = ref_data,
    lower = lower, upper = upper, conf_level = conf_level, ...
  )

  active <- prep$active_features
  if (is.null(groups)) {
    eval_groups <- stats::setNames(as.list(active), active)
  } else {
    all_known <- c(active, prep$excluded_features)
    eval_groups <- list()
    for (gname in names(groups)) {
      gfeats <- unique(groups[[gname]])
      unk <- setdiff(gfeats, all_known)
      if (length(unk) > 0L) {
        stop(sprintf("Group '%s' references unknown or non-numeric feature(s): %s.",
                     gname, paste(unk, collapse = ", ")), call. = FALSE)
      }
      g_act <- intersect(gfeats, active)
      if (length(g_act) > 0L) eval_groups[[gname]] <- g_act
    }
    if (length(eval_groups) == 0L) stop("No groups contain active (non-constant) numeric features.", call. = FALSE)
  }

  # Reconstruct full regularized covariance Sigma = L * L' once for subset extraction.
  Sigma <- tcrossprod(prep$L)
  p <- ncol(Sigma)
  spec <- .feature_task_spec(prep$subtask)
  rows_out <- vector("list", length(eval_groups))

  for (idx in seq_along(eval_groups)) {
    gfeats <- eval_groups[[idx]]
    pos_S <- data.table::chmatch(gfeats, active)
    L_S <- .group_cholesky(Sigma, pos_S, setdiff(seq_len(p), pos_S), mode = mode)

    run <- .tremor_run_core(
      prep = prep, model = model, data = data, sigma = sigma, n_rep = n_rep,
      predict_fn = predict_fn, threshold = threshold, margin = margin,
      tol = tol, eps = eps, q = q, max_rows = max_rows, conf_level = conf_level,
      L_override = L_S, active_pos = pos_S, ...
    )
    rows_out[[idx]] <- .extract_feature_row(names(eval_groups)[idx], length(pos_S), run$summary, spec)
  }

  rank_dt <- data.table::rbindlist(rows_out)
  data.table::setorderv(rank_dt, cols = spec$sort_cols, order = -1L)

  structure(
    list(
      ranking = rank_dt,
      primary_metric = spec$primary,
      params = list(
        mode = mode, grouped = !is.null(groups), sigma = sigma, n_rep = as.integer(n_rep),
        lambda = prep$lambda, task = prep$task, subtask = prep$subtask, n_obs = prep$n,
        features = active, excluded_features = prep$excluded_features, conf_level = conf_level
      )
    ),
    class = "tremor_features"
  )
}

#' @export
print.tremor_features <- function(x, digits = 4L, ...) {
  p <- x$params
  cat(sprintf(
    "<tremor_features> task: %s | mode: %s | n = %d | sigma = %g | n_rep = %d\n\n",
    p$subtask, p$mode, p$n_obs, p$sigma, p$n_rep
  ))
  .print_dt(x$ranking, digits = digits)
  invisible(x)
}

# ---- Internal Conditional Geometry & Extraction Helpers ---------------------

# Compute lower Cholesky factor L_S for target subset S when holding complement -S fixed.
# Math (Schur complement): under a joint Gaussian N(0, Sigma), the covariance of X_S given
# X_{-S} is held fixed equals Sigma_{S| -S} = Sigma_{S,S} - Sigma_{S,-S} * Sigma_{-S,-S}^-1 * Sigma_{-S,S}.
# Intuitively, we subtract the variance of S that is linearly predictable from the fixed features -S,
# leaving only realistic on-manifold variation. Factoring Sigma_{-S,-S} = R' * R and solving
# R' * V = Sigma_{-S,S} gives V' * V = Sigma_{S,-S} * Sigma_{-S,-S}^-1 * Sigma_{-S,S} without matrix inversion.
.group_cholesky <- function(Sigma, pos_S, comp_S, mode) {
  Sigma_SS <- Sigma[pos_S, pos_S, drop = FALSE]
  if (mode == "marginal" || length(comp_S) == 0L) {
    Sigma_use <- Sigma_SS
  } else {
    R_comp <- base::chol(Sigma[comp_S, comp_S, drop = FALSE])
    V <- backsolve(R_comp, Sigma[comp_S, pos_S, drop = FALSE], transpose = TRUE)
    Sigma_use <- Sigma_SS - crossprod(V)
    Sigma_use <- 0.5 * (Sigma_use + t(Sigma_use))
  }

  R_S <- tryCatch(base::chol(Sigma_use), error = function(e) NULL)
  if (is.null(R_S)) {
    ridge <- 1e-12 * max(1e-12, mean(diag(Sigma_SS)))
    R_S <- base::chol(Sigma_use + diag(ridge, nrow = length(pos_S)))
  }
  t(R_S)
}

.feature_task_spec <- function(subtask) {
  if (subtask %in% c("binary_prob", "multiclass_prob")) {
    list(
      primary = "mw_fragility",
      metrics = c("mw_fragility", "flip_rate", "hc_flip_rate", "prob_shift", "lip_q95_mean", "lip_max_mean", "stability"),
      sort_cols = c("mw_fragility", "flip_rate", "lip_q95_mean")
    )
  } else if (subtask == "class") {
    list(
      primary = "flip_rate",
      metrics = c("flip_rate", "stability"),
      sort_cols = "flip_rate"
    )
  } else {
    list(
      primary = "exceed_rate",
      metrics = c("exceed_rate", "rel_drift", "abs_drift", "lip_q95_mean", "lip_max_mean", "stability"),
      sort_cols = c("exceed_rate", "rel_drift", "lip_q95_mean")
    )
  }
}

.extract_feature_row <- function(fname, n_feat, sum_dt, spec) {
  idx <- data.table::chmatch(spec$metrics, sum_dt$metric)
  vals <- as.list(sum_dt$estimate[idx])
  names(vals) <- spec$metrics
  p_idx <- idx[1L]
  out <- c(
    list(feature = fname, n_features = as.integer(n_feat),
         primary_val = vals[[1L]], ci_lower = sum_dt$ci_lower[p_idx], ci_upper = sum_dt$ci_upper[p_idx]),
    vals[-1L]
  )
  names(out)[3L] <- spec$primary
  data.table::setDT(out)[]
}
