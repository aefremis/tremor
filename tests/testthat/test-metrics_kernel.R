test_that("summarize_lipschitz_cpp matches R max() and Type-7 quantile() while skipping d_M == 0", {
  set.seed(11)
  n <- 4L
  R <- 25L
  delta_f <- matrix(abs(rnorm(n * R)), nrow = n, ncol = R)
  d_mahal <- matrix(runif(n * R, min = 0.05, max = 1.5), nrow = n, ncol = R)

  # Inject zero-distance immobilized draws in row 1, and make row 4 completely immobilized
  d_mahal[1, c(3, 8, 15)] <- 0
  d_mahal[4, ] <- 0

  res <- summarize_lipschitz_cpp(delta_f, d_mahal, q = 0.95)

  expect_null(dim(res$lip_max))
  expect_equal(res$n_valid_lip, c(22L, 25L, 25L, 0L))
  expect_true(is.na(res$lip_max[4]) && !is.nan(res$lip_max[4]))
  expect_true(is.na(res$lip_q95[4]) && !is.nan(res$lip_q95[4]))

  for (i in 1:3) {
    ok <- d_mahal[i, ] > 0
    ratios <- delta_f[i, ok] / d_mahal[i, ok]
    expect_equal(res$lip_max[i], max(ratios), tolerance = 1e-12)
    expect_equal(res$lip_q95[i], unname(stats::quantile(ratios, probs = 0.95, type = 7)), tolerance = 1e-12)
  }
})

test_that("metrics_prob_cpp computes flip rates, high-conf flips, margin fragility, and Lipschitz", {
  # 3 rows: row 1 near boundary (p0 = 0.52), row 2 high-conf positive (p0 = 0.90), row 3 high-conf negative (p0 = 0.05)
  y0 <- c(0.52, 0.90, 0.05)
  # 4 repetitions (rep-stacked: length 12)
  y_pert <- c(
    0.48, 0.85, 0.04, # rep 1: row 1 flips
    0.40, 0.45, 0.08, # rep 2: row 1 & row 2 flip (row 2 is high-conf flip!)
    0.55, 0.92, 0.60, # rep 3: row 3 flips (high-conf flip!)
    0.49, 0.88, 0.02  # rep 4: row 1 flips
  )
  d_mahal <- seq(0.1, 1.2, by = 0.1)
  d_mahal[10] <- 0 # immobilized draw on rep 4, row 1

  res <- metrics_prob_cpp(y0, y_pert, d_mahal, threshold = 0.5, margin = 0.2, q = 0.95)

  expect_equal(res$flip_rate, c(3 / 4, 1 / 4, 1 / 4))
  expect_equal(res$margin, c(0.02, 0.40, 0.45))
  expect_equal(res$is_high_conf, c(FALSE, TRUE, TRUE))
  expect_equal(res$n_high_conf, 2L)

  # Confidence weights w = |p0 - 0.5| / 0.5 = c(0.04, 0.80, 0.90)
  w <- c(0.04, 0.80, 0.90)
  expect_equal(res$mw_fragility, w * c(3 / 4, 1 / 4, 1 / 4), tolerance = 1e-12)

  # Per-rep metrics
  expect_equal(res$rep_flip_rate, c(1 / 3, 2 / 3, 1 / 3, 1 / 3))
  expect_equal(res$rep_hc_flip_rate, c(0.0, 0.5, 0.5, 0.0))
  expect_equal(mean(res$rep_mw_fragility), mean(res$mw_fragility), tolerance = 1e-12)

  # Minimum flip distance: row 1 flipped at r = 1 (d = 0.1), r = 4 (d = 0.4), r = 10 (d = 0.0) -> min = 0.0
  # row 2 flipped at r = 5 (d = 0.5); row 3 flipped at r = 9 (d = 0.9)
  expect_equal(res$min_flip_dist, c(0.0, 0.5, 0.9))

  # Lipschitz for row 1 skips r = 10 where d_mahal == 0 (uses r = 1, 4, 7)
  r1_valid <- c(1, 4, 7)
  ratios_1 <- abs(y_pert[r1_valid] - y0[1]) / d_mahal[r1_valid]
  expect_equal(res$n_valid_lip[1], 3L)
  expect_equal(res$lip_max[1], max(ratios_1), tolerance = 1e-12)
  expect_equal(res$lip_q95[1], unname(stats::quantile(ratios_1, 0.95, type = 7)), tolerance = 1e-12)

  # When no rows exceed margin, rep_hc_flip_rate is NA_real_
  res_no_hc <- metrics_prob_cpp(y0, y_pert, d_mahal, threshold = 0.5, margin = 0.49)
  expect_equal(res_no_hc$n_high_conf, 0L)
  expect_true(all(is.na(res_no_hc$rep_hc_flip_rate)))

  # Guard against raw log-odds outside [0, 1]
  expect_error(metrics_prob_cpp(c(-1.5, 2.3), rep(0.5, 4), rep(0.1, 4)), "type = 'response'")
})

test_that("metrics_multiclass_cpp agrees identically with binary metrics_prob_cpp for K = 2 and handles K > 2", {
  set.seed(303)
  n <- 8L
  R <- 15L
  y0 <- runif(n, 0.05, 0.95)
  y_pert <- runif(n * R, 0.01, 0.99)
  d_mahal <- runif(n * R, 0.05, 1.0)

  P0 <- cbind(1 - y0, y0)
  P_pert <- cbind(1 - y_pert, y_pert)

  bin_res <- metrics_prob_cpp(y0, y_pert, d_mahal, threshold = 0.5, margin = 0.15)
  mc_res <- metrics_multiclass_cpp(P0, P_pert, d_mahal, margin = 0.15)

  expect_equal(mc_res$flip_rate, bin_res$flip_rate, tolerance = 1e-12)
  expect_equal(mc_res$prob_shift, bin_res$prob_shift, tolerance = 1e-12)
  expect_equal(mc_res$margin, bin_res$margin, tolerance = 1e-12)
  expect_equal(mc_res$is_high_conf, bin_res$is_high_conf)
  expect_equal(mc_res$mw_fragility, bin_res$mw_fragility, tolerance = 1e-12)
  expect_equal(mc_res$lip_max, bin_res$lip_max, tolerance = 1e-12)
  expect_equal(mc_res$lip_q95, bin_res$lip_q95, tolerance = 1e-12)
  expect_equal(mc_res$rep_hc_flip_rate, bin_res$rep_hc_flip_rate, tolerance = 1e-12)

  # Verify 3-class multi-chunk reduction equivalence
  raw3_0 <- matrix(runif(6 * 3), nrow = 6, ncol = 3)
  P3_0 <- raw3_0 / rowSums(raw3_0)
  raw3_p <- matrix(runif(6 * 10 * 3), nrow = 60, ncol = 3)
  P3_p <- raw3_p / rowSums(raw3_p)
  dm3 <- runif(60, 0.1, 1.0)

  full3 <- metrics_multiclass_cpp(P3_0, P3_p, dm3, margin = 0.1)
  c1 <- reduce_multiclass_chunk_cpp(P3_0, P3_p[1:24, ])
  c2 <- reduce_multiclass_chunk_cpp(P3_0, P3_p[25:60, ])
  chunked3 <- metrics_multiclass_reduced_cpp(
    c(c1$tv_shift, c2$tv_shift),
    c(c1$flipped, c2$flipped),
    c1$base_margin,
    c1$conf_weight,
    dm3,
    margin = 0.1
  )
  expect_equal(chunked3, full3, tolerance = 1e-12)
})

test_that("metrics_class_cpp and metrics_reg_cpp handle hard labels, near-zero y0, and Lipschitz", {
  # Hard class labels
  c0 <- c(1L, 2L, 3L)
  c_pert <- c(
    1L, 3L, 3L,
    2L, 2L, 3L,
    1L, 1L, 3L
  )
  dm <- c(0.2, 0.4, 0.1, 0.5, 0.3, 0.2, 0.6, 0.15, 0.4)
  cls_res <- metrics_class_cpp(c0, c_pert, dm)

  expect_equal(cls_res$flip_rate, c(1 / 3, 2 / 3, 0))
  expect_equal(cls_res$min_flip_dist[1:2], c(0.5, 0.15))
  expect_true(is.na(cls_res$min_flip_dist[3]))
  expect_equal(cls_res$rep_flip_rate, c(1 / 3, 1 / 3, 1 / 3))

  # Regression with y0 == 0 protected by eps floor
  y0 <- c(0.0, 10.0, -20.0)
  y_pert <- c(
    0.0,  10.2, -22.0, # rep 1: rel drifts = (0, 0.02, 0.10) -> row 3 exceeds tol = 0.05
    1e-4, 11.0, -20.5, # rep 2: rel drifts = (1e4, 0.10, 0.025) -> rows 1 & 2 exceed tol = 0.05
    0.0,  10.0, -20.0  # rep 3: 0 drift
  )
  reg_res <- metrics_reg_cpp(y0, y_pert, dm, tol = 0.05, eps = 1e-8, q = 0.95)

  expect_true(all(is.finite(reg_res$rel_drift)))
  expect_equal(reg_res$exceed_rate, c(1 / 3, 1 / 3, 1 / 3))
  expect_equal(reg_res$rep_exceed_rate, c(1 / 3, 2 / 3, 0))

  r2_idx <- c(2, 5, 8)
  r2_lip <- abs(y_pert[r2_idx] - y0[2]) / dm[r2_idx]
  expect_equal(reg_res$lip_max[2], max(r2_lip), tolerance = 1e-12)
  expect_equal(reg_res$lip_q95[2], unname(stats::quantile(r2_lip, 0.95, type = 7)), tolerance = 1e-12)
})
