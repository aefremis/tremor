test_that("tremor_curve sorts sigmas, hits 1 at sigma = 0, and prints", {
  set.seed(202)
  df <- data.frame(
    x1 = rnorm(60),
    x2 = rnorm(60),
    x3 = rnorm(60)
  )
  probs <- stats::plogis(1.2 * df$x1 - 0.9 * df$x2)
  df$y <- stats::rbinom(60, size = 1L, prob = probs)
  fit <- stats::glm(y ~ x1 + x2 + x3, data = df, family = stats::binomial())

  set.seed(303)
  crv <- tremor_curve(
    fit, df,
    sigmas = c(0.4, 0.0, 0.15, 0.15),
    n_rep = 40L,
    keep_runs = TRUE,
    type = "response"
  )

  expect_s3_class(crv, "tremor_curve")
  expect_equal(crv$params$sigmas, c(0.0, 0.15, 0.4))
  expect_length(crv$runs, 3L)

  stab <- crv$curve[crv$curve$metric == "stability", ]
  expect_equal(stab$estimate[stab$sigma == 0.0], 1.0)
  expect_true(
    stab$estimate[stab$sigma == 0.4] <= stab$estimate[stab$sigma == 0.15]
  )
  expect_output(print(crv), "<tremor_curve>")
})

test_that("tremor_features ranks signal and respects conditional covariance", {
  set.seed(404)
  n <- 150L
  x1 <- rnorm(n)
  # x2 strongly correlated with x1 (rho ~ 0.95)
  x2 <- 0.95 * x1 + sqrt(1 - 0.95^2) * rnorm(n)
  x3 <- rnorm(n) # pure noise feature

  df <- data.frame(x1 = x1, x2 = x2, x3 = x3)
  # Linear model depending strongly on x1, mildly on x2, zero on x3
  lin_pred <- function(m, newdata) 4.0 * newdata$x1 + 0.5 * newdata$x2

  set.seed(11)
  f_cond <- tremor_features(
    NULL, df,
    mode = "conditional",
    sigma = 0.3, n_rep = 50L,
    lambda = 0.02,
    task = "reg",
    tol = 0.05,
    predict_fn = lin_pred
  )

  set.seed(11)
  f_marg <- tremor_features(
    NULL, df,
    mode = "marginal",
    sigma = 0.3, n_rep = 50L,
    lambda = 0.02,
    task = "reg",
    tol = 0.05,
    predict_fn = lin_pred
  )

  expect_s3_class(f_cond, "tremor_features")
  expect_equal(f_cond$ranking$feature[1L], "x1")
  expect_equal(f_cond$ranking$feature[3L], "x3")
  # Pure noise feature x3 has exact zero drift and Lipschitz
  x3_row <- f_cond$ranking[f_cond$ranking$feature == "x3", ]
  expect_equal(x3_row$abs_drift, 0)
  expect_equal(x3_row$exceed_rate, 0)
  expect_equal(x3_row$lip_max_mean, 0)

  # Conditioning on correlated x2 reduces x1 on-manifold drift vs marginal
  d_cond_x1 <- f_cond$ranking$abs_drift[f_cond$ranking$feature == "x1"]
  d_marg_x1 <- f_marg$ranking$abs_drift[f_marg$ranking$feature == "x1"]
  expect_lt(d_cond_x1, d_marg_x1 * 0.6)

  # Grouped feature fragility
  f_grp <- tremor_features(
    NULL, df,
    groups = list(correlated_pair = c("x1", "x2"), noise_only = "x3"),
    mode = "conditional",
    sigma = 0.3, n_rep = 30L,
    task = "reg",
    predict_fn = lin_pred
  )
  expect_equal(f_grp$ranking$feature, c("correlated_pair", "noise_only"))
  expect_equal(f_grp$ranking$n_features, c(2L, 1L))
  expect_output(print(f_grp), "<tremor_features>")
})

test_that("plot() S3 methods render cleanly for curve, features, and test", {
  set.seed(505)
  df <- data.frame(x1 = rnorm(40), x2 = rnorm(40))
  prob_fn <- function(m, newdata) {
    stats::plogis(2 * newdata$x1 - 1.5 * newdata$x2)
  }
  cls_fn <- function(m, newdata) ifelse(newdata$x1 > newdata$x2, "A", "B")
  reg_fn <- function(m, newdata) 3 * newdata$x1 + newdata$x2

  t_prob <- tremor_test(
    NULL, df,
    sigma = 0.25, n_rep = 20L, task = "prob", predict_fn = prob_fn
  )
  t_reg <- tremor_test(
    NULL, df,
    sigma = 0.25, n_rep = 20L, task = "reg", predict_fn = reg_fn
  )
  t_cls <- tremor_test(
    NULL, df,
    sigma = 0.25, n_rep = 20L, task = "class", predict_fn = cls_fn
  )

  c_prob <- tremor_curve(
    NULL, df,
    sigmas = c(0.1, 0.3), n_rep = 15L, task = "prob", predict_fn = prob_fn
  )
  c_cls <- tremor_curve(
    NULL, df,
    sigmas = c(0.1, 0.3), n_rep = 15L, task = "class", predict_fn = cls_fn
  )
  f_prob <- tremor_features(
    NULL, df,
    sigma = 0.25, n_rep = 15L, task = "prob", predict_fn = prob_fn
  )

  tmp_pdf <- tempfile(fileext = ".pdf")
  grDevices::pdf(tmp_pdf)
  on.exit({
    try(grDevices::dev.off(), silent = TRUE)
    unlink(tmp_pdf)
  }, add = TRUE)

  # Base engine tests (guaranteed available everywhere)
  expect_invisible(plot(c_prob, engine = "base"))
  expect_invisible(plot(c_prob, metric = "hc_flip_rate", engine = "base"))
  expect_invisible(plot(c_cls, engine = "base"))
  expect_invisible(plot(f_prob, engine = "base"))
  expect_invisible(plot(t_prob, engine = "base"))
  expect_invisible(plot(t_prob, type = "lipschitz", engine = "base"))
  expect_invisible(plot(t_reg, engine = "base"))
  expect_invisible(plot(t_reg, type = "fragility", engine = "base"))
  expect_invisible(plot(t_cls, engine = "base"))

  # Error guards
  expect_error(plot(c_cls, metric = "profile", engine = "base"), "Lipschitz")
  expect_error(plot(t_cls, type = "lipschitz", engine = "base"), "hard-class")
  expect_error(
    plot(c_prob, metric = "nonexistent", engine = "base"),
    "not found"
  )

  # Auto engine dispatch (returns ggplot if installed, invisible x if base)
  if (requireNamespace("ggplot2", quietly = TRUE)) {
    p1 <- plot(c_prob)
    p2 <- plot(f_prob)
    p3 <- plot(t_prob)
    p4 <- plot(c_prob, metric = "hc_flip_rate")
    p5 <- plot(t_reg)
    expect_s3_class(p1, "ggplot")
    expect_s3_class(p2, "ggplot")
    expect_s3_class(p3, "ggplot")
    expect_no_error(print(p1))
    expect_no_error(print(p2))
    expect_no_error(print(p3))
    expect_no_error(print(p4))
    expect_no_error(print(p5))
  } else {
    expect_invisible(plot(c_prob))
    expect_error(plot(c_prob, engine = "ggplot2"), "not installed")
  }
})
