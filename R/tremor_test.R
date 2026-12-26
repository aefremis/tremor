#' Local Prediction Robustness Test under Correlated Feature Perturbations
#'
#' Stress-tests a trained model around `data` by injecting correlated
#' Gaussian perturbations \eqn{\Delta X = \sigma Z L^\top} using a shrinkage
#' covariance Cholesky factor \eqn{L}, evaluating `predict_fn` in memory-capped
#' batches via `data.table::set()`, and aggregating local Lipschitz and
#' task-aware fragility metrics in C++.
#'
#' @param model A trained model object passed as the first argument to
#'   `predict_fn`.
#' @param data A `data.frame`, `data.table`, or numeric `matrix` of test
#'   observations to evaluate. Never mutated in-place.
#' @param features Optional character vector (or integer column indices for
#'   matrices without column names) of numeric features to perturb. When `NULL`
#'   (default), all numeric columns in `data` (excluding any formula response
#'   variable detected on `model` and any zero-variance columns) are perturbed.
#' @param sigma Non-negative scalar noise intensity (in Mahalanobis / Cholesky
#'   standard deviation units). Default is `0.1`.
#' @param n_rep Positive integer number of Monte Carlo perturbation repetitions
#'   per observation. Default is `100L`.
#' @param lambda Shrinkage intensity in `[0, 1]` toward the diagonal variance
#'   matrix when estimating feature covariance. Default is `0.05`.
#' @param task Prediction task type: `"auto"` (default), `"prob"` (binary
#'   probability vector or \eqn{N \times K} multiclass probability matrix),
#'   `"class"` (hard class labels), or `"reg"` (continuous regression).
#' @param predict_fn Prediction function with signature
#'   `function(model, newdata, ...)`. Defaults to [stats::predict].
#' @param ref_data Optional reference `data.frame`, `data.table`, or numeric
#'   `matrix` (e.g., training data) used to estimate the shrinkage covariance
#'   matrix. Defaults to `NULL` (uses complete cases of `data`).
#' @param lower,upper Optional numeric vectors of per-feature lower/upper
#'   clamping bounds. Can be named by feature name or positional matching
#'   `features` (with `NA` or `-Inf`/`Inf` meaning unbounded).
#' @param threshold Classification probability cutoff in `(0, 1)` for binary
#'   `"prob"` tasks. Default is `0.5`.
#' @param margin High-confidence probability margin \eqn{\ge 0}. Observations
#'   with baseline margin `> margin` are included in `hc_flip_rate`. Default is
#'   `0.1`.
#' @param tol Relative drift tolerance \eqn{\ge 0} for regression exceedance
#'   rate (`exceed_rate`). Default is `0.05` (5%).
#' @param eps Positive denominator floor \eqn{> 0} for relative regression drift
#'   \eqn{|\hat{y}' - \hat{y}_0| / \max(|\hat{y}_0|, \epsilon)}. Default is
#'   `1e-8`.
#' @param q Quantile probability in `[0, 1]` for the empirical local Lipschitz
#'   quantile (`lip_q95`). Default is `0.95`.
#' @param max_rows Maximum number of perturbed rows evaluated per `predict_fn`
#'   chunk (minimum `nrow(data)` per chunk). Default is `100000L`.
#' @param conf_level Confidence level in `(0, 1)` for Monte Carlo confidence
#'   intervals across repetitions. Default is `0.95`.
#' @param ... Additional arguments forwarded to `predict_fn(model, newdata, ...)`,
#'   such as `type = "response"` or `type = "prob"`.
#'
#' @return An S3 object of class `"tremor_test"` containing:
#' \describe{
#'   \item{`summary`}{A `data.table` of dataset-level estimates, Monte Carlo
#'     `sd`, `se`, and confidence bounds (`ci_lower`, `ci_upper`).}
#'   \item{`obs`}{A `data.table` of per-observation local robustness and
#'     Lipschitz metrics.}
#'   \item{`reps`}{A `data.table` of per-repetition dataset averages.}
#'   \item{`params`}{A list of configuration and geometry metadata.}
#' }
#'
#' @examples
#' fit <- lm(mpg ~ wt + hp + qsec, data = mtcars)
#' set.seed(42)
#' res <- tremor_test(fit, mtcars, sigma = 0.1, n_rep = 30L)
#' print(res)
#' head(res$obs)
#'
#' @export
tremor_test <- function(
    model, data, features = NULL, sigma = 0.1, n_rep = 100L, lambda = 0.05,
    task = c("auto", "prob", "class", "reg"), predict_fn = stats::predict,
    ref_data = NULL, lower = NULL, upper = NULL, threshold = 0.5, margin = 0.1,
    tol = 0.05, eps = 1e-8, q = 0.95, max_rows = 100000L, conf_level = 0.95, ...) {

  prep <- .tremor_prepare(
    model = model, data = data, features = features, lambda = lambda,
    task = match.arg(task), predict_fn = predict_fn, ref_data = ref_data,
    lower = lower, upper = upper, conf_level = conf_level, ...
  )
  .tremor_run_core(
    prep = prep, model = model, data = data, sigma = sigma, n_rep = n_rep,
    predict_fn = predict_fn, threshold = threshold, margin = margin,
    tol = tol, eps = eps, q = q, max_rows = max_rows, conf_level = conf_level, ...
  )
}

#' @export
print.tremor_test <- function(x, digits = 4L, ...) {
  p <- x$params
  cat(sprintf(
    "<tremor_test> task: %s | n = %d | features = %d | sigma = %g | n_rep = %d | lambda = %g\n",
    p$subtask, p$n_obs, length(p$features), p$sigma, p$n_rep, p$lambda
  ))
  if (length(p$excluded_features) > 0L) {
    cat(sprintf("Excluded zero-variance feature(s): %s\n", paste(p$excluded_features, collapse = ", ")))
  }
  cat("\nSummary:\n")
  .print_dt(x$summary, digits = digits)
  invisible(x)
}

# ---- Shared data.table & Statistical Helpers --------------------------------

# Round floating-point columns in-place on a shallow data.table copy and print cleanly.
.print_dt <- function(dt, digits = 4L) {
  out <- data.table::copy(dt)
  for (j in which(vapply(out, is.double, logical(1L)))) {
    data.table::set(out, j = j, value = round(out[[j]], digits = digits))
  }
  print(out, row.names = FALSE, class = FALSE)
}

# Extract selected numeric columns in a single flat allocation without touching context columns.
.extract_dbl_matrix <- function(src, col_idx) {
  if (is.matrix(src)) {
    mat <- src[, col_idx, drop = FALSE]
    storage.mode(mat) <- "double"
    return(mat)
  }
  cols <- unclass(src)[col_idx]
  matrix(as.double(unlist(cols, use.names = FALSE)), nrow = nrow(src), ncol = length(col_idx))
}

.normalize_predictions <- function(pred, n_expected) {
  if (is.list(pred) && !is.data.frame(pred) && !is.null(pred$predictions)) {
    pred <- pred$predictions
  }
  if (is.data.frame(pred)) {
    if (!data.table::is.data.table(pred)) data.table::setDT(pred)
    if (ncol(pred) == 1L) {
      pred <- pred[[1L]]
    } else if (all(vapply(pred, is.numeric, logical(1L)))) {
      pred <- as.matrix(pred)
    } else {
      stop("'predict_fn' returned a multi-column non-numeric data.frame.", call. = FALSE)
    }
  }
  if (is.array(pred)) {
    d <- dim(pred)
    if (length(d) == 3L && d[3L] == 1L) {
      cn <- dimnames(pred)[[2L]]
      pred <- matrix(pred, nrow = d[1L], ncol = d[2L], dimnames = list(NULL, cn))
    }
    if (length(dim(pred)) == 1L || (is.matrix(pred) && ncol(pred) == 1L)) {
      pred <- as.vector(pred)
    }
  }

  n_got <- if (is.matrix(pred)) nrow(pred) else length(pred)
  if (n_got != n_expected) {
    stop(sprintf("'predict_fn' returned %d predictions, expected %d (check na.action).",
                 n_got, n_expected), call. = FALSE)
  }
  pred
}

.detect_task <- function(y0, task, model) {
  if (is.matrix(y0)) {
    if (!is.numeric(y0) || ncol(y0) < 2L) stop("Matrix predictions must be numeric with >= 2 columns.", call. = FALSE)
    if (task %in% c("class", "reg")) stop(sprintf("task = '%s' is incompatible with an N x K prediction matrix.", task), call. = FALSE)
    return(list(task = "prob", subtask = "multiclass_prob"))
  }
  if (is.factor(y0) || is.character(y0) || is.logical(y0)) {
    if (task %in% c("prob", "reg")) stop(sprintf("task = '%s' requires numeric predictions, got %s.", task, class(y0)[1L]), call. = FALSE)
    return(list(task = "class", subtask = "class"))
  }
  if (!is.numeric(y0)) stop(sprintf("Unsupported prediction type '%s' from 'predict_fn'.", class(y0)[1L]), call. = FALSE)

  if (task != "auto") {
    return(list(task = task, subtask = if (task == "prob") "binary_prob" else task))
  }
  if (inherits(model, "lm") && !inherits(model, "glm")) return(list(task = "reg", subtask = "reg"))
  if (inherits(model, "glm")) {
    fam <- tryCatch(model$family$family, error = function(e) NULL)
    if (!isTRUE(fam %in% c("binomial", "quasibinomial"))) return(list(task = "reg", subtask = "reg"))
  }
  if (all(is.finite(y0)) && all(y0 >= 0 & y0 <= 1)) {
    return(list(task = "prob", subtask = "binary_prob"))
  }
  list(task = "reg", subtask = "reg")
}

.detect_response_vars <- function(model) {
  tryCatch({
    tt <- stats::terms(model)
    if (inherits(tt, "terms") && isTRUE(attr(tt, "response") > 0L)) all.vars(tt[[2L]]) else character(0L)
  }, error = function(e) character(0L))
}

.resolve_bounds <- function(bound, cand_names, active_mask, arg_name) {
  if (is.null(bound)) return(NULL)
  if (!is.numeric(bound)) stop(sprintf("'%s' must be a numeric vector or NULL.", arg_name), call. = FALSE)

  active_names <- cand_names[active_mask]
  if (!is.null(names(bound)) && any(nzchar(names(bound)))) {
    unknown <- setdiff(names(bound), cand_names)
    if (length(unknown) > 0L) {
      stop(sprintf("'%s' contains unknown feature name(s): %s.", arg_name, paste(unknown, collapse = ", ")), call. = FALSE)
    }
    out <- rep(if (arg_name == "lower") -Inf else Inf, length(active_names))
    idx <- data.table::chmatch(names(bound), active_names)
    keep <- !is.na(idx)
    out[idx[keep]] <- bound[keep]
    return(out)
  }

  if (length(bound) == length(cand_names)) return(unname(as.double(bound[active_mask])))
  if (length(bound) == sum(active_mask)) return(unname(as.double(bound)))
  stop(sprintf("'%s' length (%d) must match the number of target features (%d).",
               arg_name, length(bound), length(cand_names)), call. = FALSE)
}

# Build a summary data.table across all Monte Carlo repetition series in reps_dt.
# Math: each repetition b = 1..R gives one dataset-level realization v_b. By the Central
# Limit Theorem across independent noise batches, the Monte Carlo mean v_bar has standard
# error SE = SD(v) / sqrt(R), and v_bar +/- t_{1 - alpha/2, R - 1} * SE forms a Student-t
# confidence interval for the true expected metric under the perturbation distribution.
.summarize_reps_dt <- function(reps_dt, conf_level, clamp01_cols = character(0L), extra_points = NULL) {
  m_names <- setdiff(names(reps_dt), "rep")
  k <- length(m_names)
  est <- sd_v <- se_v <- lo_v <- hi_v <- rep(NA_real_, k)
  alpha_tail <- 1 - (1 - conf_level) / 2

  for (j in seq_len(k)) {
    v <- reps_dt[[m_names[j]]]
    v <- v[!is.na(v)]
    R <- length(v)
    if (R == 0L) next
    est[j] <- mean(v)
    if (R >= 2L) {
      sd_v[j] <- stats::sd(v)
      se_v[j] <- sd_v[j] / sqrt(R)
      half_w <- stats::qt(alpha_tail, df = R - 1L) * se_v[j]
      lo_v[j] <- est[j] - half_w
      hi_v[j] <- est[j] + half_w
      if (m_names[j] %in% clamp01_cols) {
        lo_v[j] <- max(0, lo_v[j])
        hi_v[j] <- min(1, hi_v[j])
      }
    }
  }

  out <- data.table::data.table(
    metric = m_names, estimate = est, sd = sd_v, se = se_v, ci_lower = lo_v, ci_upper = hi_v
  )
  if (!is.null(extra_points)) {
    pt_dt <- data.table::data.table(
      metric = names(extra_points), estimate = as.double(extra_points),
      sd = NA_real_, se = NA_real_, ci_lower = NA_real_, ci_upper = NA_real_
    )
    out <- data.table::rbindlist(list(out, pt_dt))
  }
  out
}

.tremor_prepare <- function(
    model, data, features = NULL, lambda = 0.05, task = "auto",
    predict_fn = stats::predict, ref_data = NULL, lower = NULL, upper = NULL,
    conf_level = 0.95, ...) {

  if (!is.function(predict_fn)) stop("'predict_fn' must be a function.", call. = FALSE)
  if (!is.numeric(conf_level) || length(conf_level) != 1L || is.na(conf_level) ||
      conf_level <= 0 || conf_level >= 1) {
    stop("'conf_level' must be a number strictly in (0, 1).", call. = FALSE)
  }

  is_mat <- is.matrix(data)
  if (!is_mat && !is.data.frame(data)) stop("'data' must be a data.frame, data.table, or numeric matrix.", call. = FALSE)
  if (is_mat && !is.numeric(data)) stop("Matrix 'data' must be numeric.", call. = FALSE)

  n <- nrow(data)
  if (is.null(n) || n < 1L || ncol(data) < 1L) stop("'data' must have at least 1 row and 1 column.", call. = FALSE)

  was_dt <- data.table::is.data.table(data)
  col_list <- if (is_mat) NULL else unclass(data)
  col_names <- colnames(data)
  had_colnames <- !is.null(col_names)
  if (!had_colnames) col_names <- paste0("V", seq_len(ncol(data)))

  # Resolve candidate numeric feature indices
  if (is.null(features)) {
    cand_idx <- if (is_mat) {
      seq_len(ncol(data))
    } else {
      which(vapply(col_list, is.numeric, logical(1L)) & !(col_names %in% .detect_response_vars(model)))
    }
    if (length(cand_idx) == 0L) stop("No numeric features found in 'data' to perturb.", call. = FALSE)
  } else if (is.character(features)) {
    if (!had_colnames) stop("Cannot select 'features' by name when 'data' has no column names.", call. = FALSE)
    f_u <- unique(features)
    cand_idx <- data.table::chmatch(f_u, col_names)
    if (anyNA(cand_idx)) {
      stop(sprintf("Feature(s) not found in 'data': %s.", paste(f_u[is.na(cand_idx)], collapse = ", ")), call. = FALSE)
    }
    if (length(cand_idx) == 0L) stop("'features' must specify at least 1 column.", call. = FALSE)
  } else if (is.numeric(features)) {
    cand_idx <- unique(as.integer(features))
    if (length(cand_idx) == 0L) stop("'features' must specify at least 1 column.", call. = FALSE)
    if (any(is.na(cand_idx) | cand_idx < 1L | cand_idx > ncol(data))) {
      stop("'features' indices are out of bounds for 'data'.", call. = FALSE)
    }
  } else {
    stop("'features' must be a character vector, integer indices, or NULL.", call. = FALSE)
  }

  if (!is_mat) {
    non_num <- cand_idx[!vapply(cand_idx, function(j) is.numeric(col_list[[j]]), logical(1L))]
    if (length(non_num) > 0L) {
      stop(sprintf("Selected 'features' must be numeric; non-numeric column(s): %s.",
                   paste(col_names[non_num], collapse = ", ")), call. = FALSE)
    }
  }
  cand_names <- col_names[cand_idx]

  # Extract reference feature matrix for covariance estimation
  cov_src <- if (is.null(ref_data)) data else ref_data
  if (!is.matrix(cov_src) && !is.data.frame(cov_src)) {
    stop("'ref_data' must be a data.frame, data.table, or numeric matrix.", call. = FALSE)
  }
  ref_idx <- if (is.null(ref_data)) {
    cand_idx
  } else if (had_colnames && !is.null(colnames(cov_src))) {
    idx <- data.table::chmatch(cand_names, colnames(cov_src))
    if (anyNA(idx)) {
      stop(sprintf("Feature(s) missing from 'ref_data': %s.",
                   paste(cand_names[is.na(idx)], collapse = ", ")), call. = FALSE)
    }
    idx
  } else {
    if (ncol(cov_src) < max(cand_idx)) stop("'ref_data' has fewer columns than required by 'features'.", call. = FALSE)
    cand_idx
  }

  X_ref_raw <- .extract_dbl_matrix(cov_src, ref_idx)
  complete_rows <- rowSums(!is.finite(X_ref_raw)) == 0L
  n_cc <- sum(complete_rows)
  if (n_cc < 2L) {
    stop("At least 2 complete (non-NA) rows are required to estimate feature covariance (supply 'ref_data' when evaluating single rows or heavily missing batches).", call. = FALSE)
  }
  X_ref_cc <- X_ref_raw[complete_rows, , drop = FALSE]

  # Sample variance s_j^2 = sum_i (x_{ij} - x_bar_j)^2 / (n_cc - 1), evaluated column-by-column
  # in L3 cache to avoid allocating three temporary n_cc x p matrices on massive datasets.
  # Constant features have s_j^2 == 0 (singular Cholesky diagonal) and are excluded/held fixed.
  cm <- colMeans(X_ref_cc)
  col_vars <- vapply(seq_len(ncol(X_ref_cc)), function(j) {
    d <- X_ref_cc[, j] - cm[j]
    sum(d * d) / (n_cc - 1L)
  }, numeric(1L))
  active_mask <- is.finite(col_vars) & (col_vars > 0)
  if (!any(active_mask)) stop("All targeted numeric features have zero variance; nothing to perturb.", call. = FALSE)

  active_idx <- cand_idx[active_mask]
  active_features <- cand_names[active_mask]
  X_target <- .extract_dbl_matrix(data, active_idx)
  colnames(X_target) <- active_features

  y0 <- .normalize_predictions(predict_fn(model, data, ...), n_expected = n)
  task_info <- .detect_task(y0, task = task, model = model)

  list(
    n = n, is_mat = is_mat, was_dt = was_dt,
    active_idx = active_idx, active_features = active_features,
    excluded_features = cand_names[!active_mask],
    X_target = X_target, L = cholesky_shrink_cpp(X_ref_cc[, active_mask, drop = FALSE], lambda = lambda),
    lambda = lambda,
    lo_vec = .resolve_bounds(lower, cand_names, active_mask, "lower"),
    hi_vec = .resolve_bounds(upper, cand_names, active_mask, "upper"),
    y0 = y0, task = task_info$task, subtask = task_info$subtask
  )
}

# Replicate rows 1..n b_cur times using native [.data.table when input is a data.table,
# or single-pass column indexing + in-place setDF() when input is a data.frame.
.make_work_buffer <- function(prep, data, b_cur) {
  rep_idx <- rep.int(seq_len(prep$n), times = b_cur)
  if (prep$is_mat) {
    buf <- data[rep_idx, , drop = FALSE]
    storage.mode(buf) <- "double"
    return(buf)
  }
  if (prep$was_dt) return(data[rep_idx])
  buf <- lapply(unclass(data), `[`, rep_idx)
  data.table::setDF(buf)
  buf
}

.tremor_run_core <- function(
    prep, model, data, sigma, n_rep, predict_fn, threshold, margin, tol, eps, q,
    max_rows, conf_level, L_override = NULL, active_pos = NULL, ...) {

  if (!is.numeric(sigma) || length(sigma) != 1L || is.na(sigma) || !is.finite(sigma) || sigma < 0) {
    stop("'sigma' must be a finite non-negative number.", call. = FALSE)
  }
  if (!is.numeric(n_rep) || length(n_rep) != 1L || is.na(n_rep) || n_rep < 1L) {
    stop("'n_rep' must be a positive integer.", call. = FALSE)
  }
  if (!is.numeric(max_rows) || length(max_rows) != 1L || is.na(max_rows) || max_rows < 1L) {
    stop("'max_rows' must be a positive integer.", call. = FALSE)
  }

  R <- as.integer(n_rep)
  n <- prep$n
  N_total <- n * R
  subtask <- prep$subtask
  y0 <- prep$y0

  if (is.null(active_pos)) {
    X_use <- prep$X_target
    L_use <- if (is.null(L_override)) prep$L else L_override
    cols_in_data <- prep$active_idx
    feat_names <- prep$active_features
    lo_use <- prep$lo_vec
    hi_use <- prep$hi_vec
  } else {
    X_use <- prep$X_target[, active_pos, drop = FALSE]
    L_use <- L_override
    cols_in_data <- prep$active_idx[active_pos]
    feat_names <- prep$active_features[active_pos]
    lo_use <- if (is.null(prep$lo_vec)) NULL else prep$lo_vec[active_pos]
    hi_use <- if (is.null(prep$hi_vec)) NULL else prep$hi_vec[active_pos]
  }

  # Memory-capped chunk size: how many full n-row Monte Carlo repetitions fit in max_rows.
  batch_reps <- min(R, max(1L, as.integer(floor(as.double(max_rows) / n))))
  d_all <- numeric(N_total)

  if (subtask %in% c("binary_prob", "reg")) {
    yp_all <- numeric(N_total)
  } else if (subtask == "multiclass_prob") {
    tv_all <- numeric(N_total)
    flip_all <- integer(N_total)
    base_margin_mc <- conf_weight_mc <- NULL
  } else {
    if (anyNA(y0)) stop("Baseline class predictions must not contain NA.", call. = FALSE)
    vocab <- if (is.factor(y0)) levels(y0) else unique(as.character(y0))
    c0_int <- data.table::chmatch(as.character(y0), vocab)
    cp_all <- integer(N_total)
  }

  work_buf <- .make_work_buffer(prep, data, batch_reps)
  done_reps <- 0L

  while (done_reps < R) {
    b_cur <- min(batch_reps, R - done_reps)
    pert <- perturb_batch_cpp(X_use, L_use, sigma = sigma, n_batch = b_cur, lower = lo_use, upper = hi_use)
    buf_cur <- if (b_cur == batch_reps) work_buf else .make_work_buffer(prep, data, b_cur)

    if (prep$is_mat) {
      buf_cur[, cols_in_data] <- pert$X_pert
    } else {
      for (k in seq_along(cols_in_data)) {
        data.table::set(buf_cur, j = cols_in_data[k], value = pert$X_pert[, k])
      }
    }

    yp_chunk <- .normalize_predictions(predict_fn(model, buf_cur, ...), n_expected = n * b_cur)
    idx_range <- (done_reps * n + 1L):((done_reps + b_cur) * n)
    d_all[idx_range] <- pert$d_mahal

    if (subtask %in% c("binary_prob", "reg")) {
      if (!is.numeric(yp_chunk) || is.matrix(yp_chunk)) {
        stop("Perturbed predictions changed shape/type relative to baseline.", call. = FALSE)
      }
      yp_all[idx_range] <- as.double(yp_chunk)
    } else if (subtask == "multiclass_prob") {
      if (!is.matrix(yp_chunk) || !is.numeric(yp_chunk) || ncol(yp_chunk) != ncol(y0)) {
        stop("Perturbed multiclass matrix dimensions do not match baseline.", call. = FALSE)
      }
      red <- reduce_multiclass_chunk_cpp(y0, yp_chunk)
      tv_all[idx_range] <- red$tv_shift
      flip_all[idx_range] <- red$flipped
      if (is.null(base_margin_mc)) {
        base_margin_mc <- red$base_margin
        conf_weight_mc <- red$conf_weight
      }
    } else {
      if (anyNA(yp_chunk)) stop("Perturbed class predictions must not contain NA.", call. = FALSE)
      yp_chr <- as.character(yp_chunk)
      new_lvls <- setdiff(unique(yp_chr), vocab)
      if (length(new_lvls) > 0L) vocab <- c(vocab, new_lvls)
      cp_all[idx_range] <- data.table::chmatch(yp_chr, vocab)
    }
    done_reps <- done_reps + b_cur
  }

  # Aggregate task metrics in C++ and format output data.tables
  if (subtask %in% c("binary_prob", "multiclass_prob")) {
    if (subtask == "binary_prob") {
      m <- metrics_prob_cpp(as.double(y0), yp_all, d_all, threshold = threshold, margin = margin, q = q)
      pred0_col <- as.double(y0)
    } else {
      m <- metrics_multiclass_reduced_cpp(tv_all, flip_all, base_margin_mc, conf_weight_mc, d_all, margin = margin, q = q)
      top_idx <- max.col(y0, ties.method = "first")
      pred0_col <- if (!is.null(colnames(y0))) colnames(y0)[top_idx] else top_idx
    }
    obs_dt <- data.table::data.table(
      row_id = seq_len(n), pred0 = pred0_col, flip_rate = m$flip_rate, prob_shift = m$prob_shift,
      margin = m$margin, is_high_conf = m$is_high_conf, mw_fragility = m$mw_fragility,
      min_flip_dist = m$min_flip_dist, lip_q95 = m$lip_q95, lip_max = m$lip_max, n_valid_lip = m$n_valid_lip
    )
    reps_dt <- data.table::data.table(
      rep = seq_len(R), stability = 1 - m$rep_flip_rate, flip_rate = m$rep_flip_rate,
      hc_flip_rate = m$rep_hc_flip_rate, mw_fragility = m$rep_mw_fragility, prob_shift = m$rep_prob_shift
    )
    sum_dt <- .summarize_reps_dt(
      reps_dt, conf_level,
      clamp01_cols = c("stability", "flip_rate", "hc_flip_rate", "mw_fragility", "prob_shift"),
      extra_points = c(lip_q95_mean = mean(m$lip_q95, na.rm = TRUE), lip_max_mean = mean(m$lip_max, na.rm = TRUE))
    )
    n_hc <- m$n_high_conf
  } else if (subtask == "class") {
    m <- metrics_class_cpp(c0_int, cp_all, d_all)
    obs_dt <- data.table::data.table(
      row_id = seq_len(n), pred0 = y0, flip_rate = m$flip_rate, min_flip_dist = m$min_flip_dist
    )
    reps_dt <- data.table::data.table(
      rep = seq_len(R), stability = 1 - m$rep_flip_rate, flip_rate = m$rep_flip_rate
    )
    sum_dt <- .summarize_reps_dt(reps_dt, conf_level, clamp01_cols = c("stability", "flip_rate"))
    n_hc <- NA_integer_
  } else {
    m <- metrics_reg_cpp(as.double(y0), yp_all, d_all, tol = tol, eps = eps, q = q)
    obs_dt <- data.table::data.table(
      row_id = seq_len(n), pred0 = as.double(y0), abs_drift = m$abs_drift, rel_drift = m$rel_drift,
      exceed_rate = m$exceed_rate, lip_q95 = m$lip_q95, lip_max = m$lip_max, n_valid_lip = m$n_valid_lip
    )
    reps_dt <- data.table::data.table(
      rep = seq_len(R), stability = 1 - m$rep_exceed_rate, exceed_rate = m$rep_exceed_rate,
      rel_drift = m$rep_rel_drift, abs_drift = m$rep_abs_drift
    )
    sum_dt <- .summarize_reps_dt(
      reps_dt, conf_level,
      clamp01_cols = c("stability", "exceed_rate"),
      extra_points = c(lip_q95_mean = mean(m$lip_q95, na.rm = TRUE), lip_max_mean = mean(m$lip_max, na.rm = TRUE))
    )
    n_hc <- NA_integer_
  }

  structure(
    list(
      summary = sum_dt, obs = obs_dt, reps = reps_dt,
      params = list(
        sigma = sigma, n_rep = R, lambda = prep$lambda, task = prep$task, subtask = subtask,
        n_obs = n, features = feat_names, excluded_features = prep$excluded_features,
        threshold = threshold, margin = margin, tol = tol, eps = eps, q = q,
        conf_level = conf_level, n_high_conf = n_hc
      )
    ),
    class = "tremor_test"
  )
}
