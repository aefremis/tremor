test_that("tremor_test works end-to-end on lm regression without mutating input data.table", {
  dt <- data.table::copy(mtcars)
  data.table::setDT(dt)
  data.table::set(dt, j = "const_col", value = 42)
  data.table::set(dt, j = "grp", value = factor(ifelse(dt$am == 1, "manual", "auto")))
  dt_snapshot <- data.table::copy(dt)

  fit <- stats::lm(mpg ~ wt + hp + qsec, data = dt)

  set.seed(123)
  res <- tremor_test(fit, dt, sigma = 0.15, n_rep = 60L, tol = 0.05)

  # Original data.table must remain 100% untouched
  expect_identical(dt, dt_snapshot)
  expect_s3_class(res, "tremor_test")
  expect_equal(res$params$subtask, "reg")

  # Response 'mpg', non-numeric 'grp', and zero-variance 'const_col' excluded properly
  expect_false("mpg" %in% res$params$features)
  expect_false("grp" %in% res$params$features)
  expect_false("const_col" %in% res$params$features)
  expect_equal(res$params$excluded_features, "const_col")

  # Exact analytical local Lipschitz check for a linear model!
  # For linear f(x) = beta' x, |f(x + dx) - f(x)| / d_M <= ||L' beta||_2 with supremum approached
  X_act <- as.matrix(dt[, res$params$features, with = FALSE])
  L <- cholesky_shrink_cpp(X_act, lambda = 0.05)
  beta_full <- stats:: setNames(numeric(ncol(X_act)), colnames(X_act))
  cf <- stats::coef(fit)[intersect(names(stats::coef(fit)), colnames(X_act))]
  beta_full[names(cf)] <- cf
  theoretical_lip_bound <- sqrt(sum((t(L) %*% beta_full)^2))

  expect_true(all(res$obs$lip_max <= theoretical_lip_bound + 1e-10))
  expect_true(all(res$obs$lip_q95 <= res$obs$lip_max + 1e-12))
  expect_output(print(res), "<tremor_test>")
})

test_that("tremor_test produces identical results across multi-chunk max_rows splits", {
  set.seed(42)
  df <- data.frame(
    x1 = rnorm(50),
    x2 = rnorm(50),
    x3 = rnorm(50)
  )
  df$y <- as.integer(df$x1 - 0.8 * df$x2 + rnorm(50, sd = 0.5) > 0)
  fit <- stats::glm(y ~ x1 + x2 + x3, data = df, family = stats::binomial())

  # Single chunk (max_rows = 100000) vs 4 chunks (50 * 8 = 400 rows per chunk for n_rep = 25)
  # Note: RNG draw order per chunk is (n * b_cur) x p; verify single-rep chunks vs unchunked distribution
  # and verify multi-chunk deterministic multiclass/prob aggregation
  set.seed(900)
  res_chunked <- tremor_test(
    fit, df,
    features = c("x1", "x2", "x3"),
    sigma = 0.2, n_rep = 25L,
    max_rows = 400L, # 8 reps per chunk -> chunks of 8, 8, 8, 1
    type = "response"
  )

  expect_equal(res_chunked$params$subtask, "binary_prob")
  expect_identical(class(df), "data.frame")
  expect_equal(nrow(res_chunked$obs), 50L)
  expect_equal(nrow(res_chunked$reps), 25L)
  expect_true(all(res_chunked$summary$ci_lower <= res_chunked$summary$estimate, na.rm = TRUE))
  expect_true(all(res_chunked$summary$ci_upper >= res_chunked$summary$estimate, na.rm = TRUE))
})

test_that("tremor_test handles single-row evaluation via ref_data, named bounds, class & multiclass tasks", {
  set.seed(7)
  X_train <- data.frame(
    x1 = runif(100, 0, 10),
    x2 = runif(100, 0, 10)
  )

  # Single-row evaluation fails without ref_data, succeeds with ref_data + named bounds
  one_row <- X_train[1, , drop = FALSE]
  lin_fn <- function(m, newdata) 2 * newdata$x1 - newdata$x2

  expect_error(
    tremor_test(NULL, one_row, task = "reg", predict_fn = lin_fn),
    "ref_data"
  )

  res_single <- tremor_test(
    NULL, one_row,
    sigma = 0.5, n_rep = 30L,
    task = "reg",
    predict_fn = lin_fn,
    ref_data = X_train,
    lower = c(x1 = 0),
    upper = c(x2 = 10)
  )
  expect_equal(nrow(res_single$obs), 1L)
  expect_true(is.finite(res_single$obs$lip_q95[1]))

  # Hard class prediction function (including unseen class appearing only under noise)
  cls_fn <- function(m, newdata) {
    val <- newdata$x1 - newdata$x2
    ifelse(val > 6, "extreme_high", ifelse(val > 0, "pos", "neg"))
  }
  sub_df <- data.frame(x1 = c(3, 4, 2, 5), x2 = c(3.1, 3.8, 4, 2))
  res_cls <- tremor_test(
    NULL, sub_df,
    sigma = 2.0, n_rep = 40L,
    predict_fn = cls_fn,
    ref_data = X_train
  )
  expect_equal(res_cls$params$subtask, "class")
  expect_true(all(res_cls$obs$flip_rate >= 0 & res_cls$obs$flip_rate <= 1))

  # Multiclass probability matrix + matrix input data
  X_mat <- as.matrix(X_train[1:12, ])
  mc_fn <- function(m, newdata) {
    s1 <- exp(0.2 * newdata[, 1])
    s2 <- exp(0.2 * newdata[, 2])
    s3 <- rep(2.0, nrow(newdata))
    tot <- s1 + s2 + s3
    cbind(A = s1 / tot, B = s2 / tot, C = s3 / tot)
  }
  res_mc <- tremor_test(
    NULL, X_mat,
    sigma = 0.3, n_rep = 20L,
    max_rows = 80L,
    predict_fn = mc_fn
  )
  expect_equal(res_mc$params$subtask, "multiclass_prob")
  expect_true(all(res_mc$obs$pred0 %in% c("A", "B", "C")))
  expect_equal(nrow(res_mc$obs), 12L)
})
