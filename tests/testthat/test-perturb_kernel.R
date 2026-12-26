test_that("cholesky_shrink_cpp matches base R chol() across shrinkage regimes", {
  set.seed(42)
  X <- matrix(rnorm(120 * 5), nrow = 120, ncol = 5)
  X[, 2] <- 0.8 * X[, 1] + 0.2 * X[, 2]

  for (lam in c(0, 0.05, 0.5, 1)) {
    S <- stats::cov(X)
    S_reg <- (1 - lam) * S + lam * diag(diag(S), nrow = ncol(X))
    L_r <- t(base::chol(S_reg))
    L_cpp <- cholesky_shrink_cpp(X, lambda = lam)

    expect_equal(L_cpp, L_r, tolerance = 1e-12)
    expect_equal(tcrossprod(L_cpp), S_reg, tolerance = 1e-12)
  }
})

test_that("cholesky_shrink_cpp regularizes rank-deficient (n < p) matrices", {
  set.seed(99)
  X_wide <- matrix(rnorm(6 * 15), nrow = 6, ncol = 15)

  L_cpp <- cholesky_shrink_cpp(X_wide, lambda = 0.05)
  S <- stats::cov(X_wide)
  S_reg <- 0.95 * S + 0.05 * diag(diag(S), nrow = ncol(X_wide))

  expect_equal(dim(L_cpp), c(15L, 15L))
  expect_true(all(L_cpp[upper.tri(L_cpp)] == 0))
  expect_equal(tcrossprod(L_cpp), S_reg, tolerance = 1e-12)
  expect_error(cholesky_shrink_cpp(X_wide, lambda = 0), "positive-definite")
})

test_that("cholesky_shrink_cpp enforces defensive input guards", {
  X_ok <- matrix(c(1, 2, 3, 4, 5, 7), nrow = 3, ncol = 2)

  expect_error(cholesky_shrink_cpp(X_ok[1, , drop = FALSE]), "at least 2 rows")
  expect_error(cholesky_shrink_cpp(matrix(numeric(0), nrow = 3, ncol = 0)), "1 column")

  X_na <- X_ok
  X_na[2, 1] <- NA_real_
  expect_error(cholesky_shrink_cpp(X_na), "finite")

  expect_error(cholesky_shrink_cpp(X_ok, lambda = -0.1), "\\[0, 1\\]")
  expect_error(cholesky_shrink_cpp(X_ok, lambda = 1.1), "\\[0, 1\\]")
  expect_error(cholesky_shrink_cpp(X_ok, lambda = NA_real_), "\\[0, 1\\]")

  X_const <- cbind(X_ok, 5)
  expect_error(cholesky_shrink_cpp(X_const), "zero-variance")
})

test_that("perturb_batch_cpp respects set.seed, covariance geometry, and exact d_mahal", {
  set.seed(101)
  X_ref <- matrix(rnorm(200 * 3), nrow = 200, ncol = 3)
  X_ref[, 2] <- 0.85 * X_ref[, 1] + 0.3 * X_ref[, 2]
  L <- cholesky_shrink_cpp(X_ref, lambda = 0.05)
  Sigma_reg <- tcrossprod(L)
  Sigma_inv <- solve(Sigma_reg)

  X_test <- X_ref[1:4, , drop = FALSE]

  # Reproducibility via R RNG
  set.seed(777)
  res1 <- perturb_batch_cpp(X_test, L, sigma = 0.25, n_batch = 500L)
  set.seed(777)
  res2 <- perturb_batch_cpp(X_test, L, sigma = 0.25, n_batch = 500L)
  expect_identical(res1, res2)

  # Dimensions & 1D atomic vector check for d_mahal
  expect_equal(dim(res1$X_pert), c(2000L, 3L))
  expect_null(dim(res1$d_mahal))
  expect_length(res1$d_mahal, 2000L)

  # Exact Mahalanobis parity: d_M == sqrt(dx' * Sigma_reg^-1 * dx)
  X_rep <- X_test[rep(seq_len(nrow(X_test)), times = 500L), ]
  DX <- res1$X_pert - X_rep
  d_manual <- sqrt(rowSums((DX %*% Sigma_inv) * DX))
  expect_equal(res1$d_mahal, d_manual, tolerance = 1e-12)

  # Empirical covariance of perturbations around X_rep matches sigma^2 * Sigma_reg
  set.seed(2026)
  res_big <- perturb_batch_cpp(X_test[1, , drop = FALSE], L, sigma = 0.5, n_batch = 20000L)
  DX_big <- sweep(res_big$X_pert, 2, X_test[1, ], "-")
  expect_equal(stats::cov(DX_big), 0.25 * Sigma_reg, tolerance = 0.02)
})

test_that("perturb_batch_cpp clamps bounds and recomputes post-clamp Mahalanobis distance", {
  set.seed(12)
  X_ref <- matrix(rnorm(80 * 3), nrow = 80, ncol = 3)
  X_ref[, 2] <- 0.7 * X_ref[, 1] + 0.5 * X_ref[, 2]
  L <- cholesky_shrink_cpp(X_ref, lambda = 0.05)
  Sigma_inv <- solve(tcrossprod(L))

  # Row 2 sits on boundary corner (0.0, 0.0, 0.3) -> ~25% of draws clamp back to zero movement
  X_test <- rbind(
    c(0.2, 0.2, 0.2),
    c(0.0, 0.0, 0.3)
  )
  lo <- c(0.0, 0.0, -Inf)
  hi <- c(0.3, 0.0, 0.3)

  set.seed(55)
  res <- perturb_batch_cpp(X_test, L, sigma = 1.0, n_batch = 40L, lower = lo, upper = hi)

  expect_true(all(res$X_pert[, 1] >= 0.0 & res$X_pert[, 1] <= 0.3))
  expect_true(all(res$X_pert[, 2] == 0.0))
  expect_true(all(res$X_pert[, 3] <= 0.3))

  X_rep <- X_test[rep(1:2, times = 40L), ]
  DX <- res$X_pert - X_rep
  d_manual <- sqrt(pmax(0, rowSums((DX %*% Sigma_inv) * DX)))
  expect_equal(res$d_mahal, d_manual, tolerance = 1e-12)

  # Specifically verify completely immobilized rows (where DX == 0) yield exact 0
  zero_move <- rowSums(abs(DX)) == 0
  expect_true(any(zero_move))
  expect_true(all(res$d_mahal[zero_move] == 0))
})

test_that("perturb_batch_cpp preserves NA payloads and computes marginal observed d_mahal", {
  # High correlation rho = 0.99 to verify marginal (not conditional) precision on partial NAs
  Sigma <- matrix(c(1, 0.99, 0.99, 1), nrow = 2)
  L <- t(chol(Sigma))

  X_test <- rbind(
    c(NA_real_, 1.0),     # partial NA
    c(NA_real_, NA_real_),# all NA
    c(0.5, -0.5)          # complete
  )

  set.seed(88)
  res <- perturb_batch_cpp(X_test, L, sigma = 0.2, n_batch = 10L,
                           lower = c(-1, 0.95), upper = c(1, 1.05))

  idx_row1 <- seq(1L, 30L, by = 3L)
  idx_row2 <- seq(2L, 30L, by = 3L)
  idx_row3 <- seq(3L, 30L, by = 3L)

  # Exact NA_real_ preservation (is.na TRUE and is.nan FALSE)
  expect_true(all(is.na(res$X_pert[idx_row1, 1]) & !is.nan(res$X_pert[idx_row1, 1])))
  expect_true(all(!is.na(res$X_pert[idx_row1, 2])))
  expect_true(all(is.na(res$X_pert[idx_row2, ]) & !is.nan(res$X_pert[idx_row2, ])))

  # Marginal d_mahal on row 1 (col 2 observed with marginal variance Sigma[2,2] == 1)
  expect_equal(res$d_mahal[idx_row1], abs(res$X_pert[idx_row1, 2] - 1.0), tolerance = 1e-12)

  # All-NA row 2 has d_mahal == 0
  expect_true(all(res$d_mahal[idx_row2] == 0))

  # Complete row 3 matches full 2D post-clamp Mahalanobis distance
  DX3 <- sweep(res$X_pert[idx_row3, , drop = FALSE], 2, X_test[3, ], "-")
  d3 <- sqrt(rowSums((DX3 %*% solve(Sigma)) * DX3))
  expect_equal(res$d_mahal[idx_row3], d3, tolerance = 1e-12)
})

test_that("perturb_batch_cpp rejects invalid inputs cleanly", {
  L2 <- diag(2)
  X2 <- matrix(1:4, nrow = 2, ncol = 2)

  # Upper-triangular L caught cleanly
  L_upper <- matrix(c(1, 0, 0.5, 1), nrow = 2, ncol = 2)
  expect_error(perturb_batch_cpp(X2, L_upper, sigma = 0.1), "lower-triangular")
  expect_error(perturb_batch_cpp(X2, diag(3), sigma = 0.1), "dimensions")
  expect_error(perturb_batch_cpp(X2, L2, sigma = -0.1), "non-negative")
  expect_error(perturb_batch_cpp(X2, L2, sigma = 0.1, n_batch = 0L), "at least 1")
  expect_error(perturb_batch_cpp(X2, L2, sigma = 0.1, lower = c(1, 2), upper = c(0, 3)), "exceed")
  expect_error(perturb_batch_cpp(matrix(c(1, Inf, 2, 3), 2, 2), L2, sigma = 0.1), "Inf")
})

