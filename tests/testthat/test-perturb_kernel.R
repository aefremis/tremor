test_that("cholesky_shrink_cpp matches base R chol() across shrinkage values", {
  set.seed(42)
  x_mat <- matrix(rnorm(120 * 5), nrow = 120, ncol = 5)
  x_mat[, 2] <- 0.8 * x_mat[, 1] + 0.2 * x_mat[, 2]

  for (lam in c(0, 0.05, 0.5, 1)) {
    s_mat <- stats::cov(x_mat)
    s_reg <- (1 - lam) * s_mat + lam * diag(diag(s_mat), nrow = ncol(x_mat))
    l_r <- t(base::chol(s_reg))
    l_cpp <- cholesky_shrink_cpp(x_mat, lambda = lam)

    expect_equal(l_cpp, l_r, tolerance = 1e-12)
    expect_equal(tcrossprod(l_cpp), s_reg, tolerance = 1e-12)
  }
})

test_that("cholesky_shrink_cpp regularizes rank-deficient (n < p) matrices", {
  set.seed(99)
  x_wide <- matrix(rnorm(6 * 15), nrow = 6, ncol = 15)

  l_cpp <- cholesky_shrink_cpp(x_wide, lambda = 0.05)
  s_mat <- stats::cov(x_wide)
  s_reg <- 0.95 * s_mat + 0.05 * diag(diag(s_mat), nrow = ncol(x_wide))

  expect_equal(dim(l_cpp), c(15L, 15L))
  expect_true(all(l_cpp[upper.tri(l_cpp)] == 0))
  expect_equal(tcrossprod(l_cpp), s_reg, tolerance = 1e-12)
  expect_error(cholesky_shrink_cpp(x_wide, lambda = 0), "positive-definite")
})

test_that("cholesky_shrink_cpp enforces defensive input guards", {
  x_ok <- matrix(c(1, 2, 3, 4, 5, 7), nrow = 3, ncol = 2)

  expect_error(
    cholesky_shrink_cpp(x_ok[1, , drop = FALSE]),
    "at least 2 rows"
  )
  expect_error(
    cholesky_shrink_cpp(matrix(numeric(0), nrow = 3, ncol = 0)),
    "1 column"
  )

  x_na <- x_ok
  x_na[2, 1] <- NA_real_
  expect_error(cholesky_shrink_cpp(x_na), "finite")

  expect_error(cholesky_shrink_cpp(x_ok, lambda = -0.1), "\\[0, 1\\]")
  expect_error(cholesky_shrink_cpp(x_ok, lambda = 1.1), "\\[0, 1\\]")
  expect_error(cholesky_shrink_cpp(x_ok, lambda = NA_real_), "\\[0, 1\\]")

  x_const <- cbind(x_ok, 5)
  expect_error(cholesky_shrink_cpp(x_const), "zero-variance")
})

test_that("perturb_batch_cpp respects seed, covariance, and exact d_mahal", {
  set.seed(101)
  x_ref <- matrix(rnorm(200 * 3), nrow = 200, ncol = 3)
  x_ref[, 2] <- 0.85 * x_ref[, 1] + 0.3 * x_ref[, 2]
  l_mat <- cholesky_shrink_cpp(x_ref, lambda = 0.05)
  sigma_reg <- tcrossprod(l_mat)
  sigma_inv <- solve(sigma_reg)

  x_test <- x_ref[1:4, , drop = FALSE]

  # Reproducibility via R RNG
  set.seed(777)
  res1 <- perturb_batch_cpp(x_test, l_mat, sigma = 0.25, n_batch = 500L)
  set.seed(777)
  res2 <- perturb_batch_cpp(x_test, l_mat, sigma = 0.25, n_batch = 500L)
  expect_identical(res1, res2)

  # Dimensions and 1D atomic vector check for d_mahal
  expect_equal(dim(res1$X_pert), c(2000L, 3L))
  expect_null(dim(res1$d_mahal))
  expect_length(res1$d_mahal, 2000L)

  # Exact Mahalanobis parity: d_M == sqrt(dx' * Sigma_reg^-1 * dx)
  x_rep <- x_test[rep(seq_len(nrow(x_test)), times = 500L), ]
  dx_mat <- res1$X_pert - x_rep
  d_manual <- sqrt(rowSums((dx_mat %*% sigma_inv) * dx_mat))
  expect_equal(res1$d_mahal, d_manual, tolerance = 1e-12)

  # Empirical covariance of perturbations matches sigma^2 * Sigma_reg
  set.seed(2026)
  res_big <- perturb_batch_cpp(
    x_test[1, , drop = FALSE], l_mat,
    sigma = 0.5, n_batch = 20000L
  )
  dx_big <- sweep(res_big$X_pert, 2, x_test[1, ], "-")
  expect_equal(stats::cov(dx_big), 0.25 * sigma_reg, tolerance = 0.02)
})

test_that("perturb_batch_cpp clamps bounds and recomputes post-clamp d_mahal", {
  set.seed(12)
  x_ref <- matrix(rnorm(80 * 3), nrow = 80, ncol = 3)
  x_ref[, 2] <- 0.7 * x_ref[, 1] + 0.5 * x_ref[, 2]
  l_mat <- cholesky_shrink_cpp(x_ref, lambda = 0.05)
  sigma_inv <- solve(tcrossprod(l_mat))

  # Row 2 sits on boundary corner (0.0, 0.0, 0.3) -> ~25% clamp to zero move
  x_test <- rbind(
    c(0.2, 0.2, 0.2),
    c(0.0, 0.0, 0.3)
  )
  lo <- c(0.0, 0.0, -Inf)
  hi <- c(0.3, 0.0, 0.3)

  set.seed(55)
  res <- perturb_batch_cpp(
    x_test, l_mat,
    sigma = 1.0, n_batch = 40L, lower = lo, upper = hi
  )

  expect_true(all(res$X_pert[, 1] >= 0.0 & res$X_pert[, 1] <= 0.3))
  expect_true(all(res$X_pert[, 2] == 0.0))
  expect_true(all(res$X_pert[, 3] <= 0.3))

  x_rep <- x_test[rep(1:2, times = 40L), ]
  dx_mat <- res$X_pert - x_rep
  d_manual <- sqrt(pmax(0, rowSums((dx_mat %*% sigma_inv) * dx_mat)))
  expect_equal(res$d_mahal, d_manual, tolerance = 1e-12)

  # Completely immobilized rows (where dx == 0) yield exact 0
  zero_move <- rowSums(abs(dx_mat)) == 0
  expect_true(any(zero_move))
  expect_true(all(res$d_mahal[zero_move] == 0))
})

test_that("perturb_batch_cpp preserves NAs and computes marginal d_mahal", {
  # High correlation rho = 0.99 verifies marginal precision on partial NAs
  sigma_mat <- matrix(c(1, 0.99, 0.99, 1), nrow = 2)
  l_mat <- t(chol(sigma_mat))

  x_test <- rbind(
    c(NA_real_, 1.0), # partial NA
    c(NA_real_, NA_real_), # all NA
    c(0.5, -0.5) # complete
  )

  set.seed(88)
  res <- perturb_batch_cpp(
    x_test, l_mat,
    sigma = 0.2, n_batch = 10L,
    lower = c(-1, 0.95), upper = c(1, 1.05)
  )

  idx_row1 <- seq(1L, 30L, by = 3L)
  idx_row2 <- seq(2L, 30L, by = 3L)
  idx_row3 <- seq(3L, 30L, by = 3L)

  # Exact NA_real_ preservation (is.na TRUE and is.nan FALSE)
  r1_c1 <- res$X_pert[idx_row1, 1]
  r2_all <- res$X_pert[idx_row2, ]
  expect_true(all(is.na(r1_c1) & !is.nan(r1_c1)))
  expect_true(all(!is.na(res$X_pert[idx_row1, 2])))
  expect_true(all(is.na(r2_all) & !is.nan(r2_all)))

  # Marginal d_mahal on row 1 (col 2 observed with variance Sigma[2, 2] == 1)
  expect_equal(
    res$d_mahal[idx_row1],
    abs(res$X_pert[idx_row1, 2] - 1.0),
    tolerance = 1e-12
  )

  # All-NA row 2 has d_mahal == 0
  expect_true(all(res$d_mahal[idx_row2] == 0))

  # Complete row 3 matches full 2D post-clamp Mahalanobis distance
  dx3 <- sweep(res$X_pert[idx_row3, , drop = FALSE], 2, x_test[3, ], "-")
  d3 <- sqrt(rowSums((dx3 %*% solve(sigma_mat)) * dx3))
  expect_equal(res$d_mahal[idx_row3], d3, tolerance = 1e-12)
})

test_that("perturb_batch_cpp rejects invalid inputs cleanly", {
  l2 <- diag(2)
  x2 <- matrix(1:4, nrow = 2, ncol = 2)

  # Upper-triangular L caught cleanly
  l_upper <- matrix(c(1, 0, 0.5, 1), nrow = 2, ncol = 2)
  expect_error(
    perturb_batch_cpp(x2, l_upper, sigma = 0.1),
    "lower-triangular"
  )
  expect_error(perturb_batch_cpp(x2, diag(3), sigma = 0.1), "dimensions")
  expect_error(perturb_batch_cpp(x2, l2, sigma = -0.1), "non-negative")
  expect_error(
    perturb_batch_cpp(x2, l2, sigma = 0.1, n_batch = 0L),
    "at least 1"
  )
  expect_error(
    perturb_batch_cpp(x2, l2, sigma = 0.1, lower = c(1, 2), upper = c(0, 3)),
    "exceed"
  )
  expect_error(
    perturb_batch_cpp(matrix(c(1, Inf, 2, 3), 2, 2), l2, sigma = 0.1),
    "Inf"
  )
})
