#include <RcppArmadillo.h>
#include <cmath>
#include <cstdint>
#include <vector>
// [[Rcpp::depends(RcppArmadillo)]]

namespace {

// Parse optional per-column lower (sign = -1) or upper (sign = +1) bounds.
// R's NA means "unbounded" (-Inf or +Inf) so partial bounds like c(0, NA) work naturally.
arma::vec parse_bound(const Rcpp::Nullable<Rcpp::NumericVector>& bound, arma::uword p,
                      double sign, const char* name, bool& has_bounds) {
  const double unb = sign * arma::datum::inf;
  arma::vec out(p);
  out.fill(unb);
  if (bound.isNull()) return out;

  Rcpp::NumericVector b_rcpp(bound);
  if (static_cast<arma::uword>(b_rcpp.size()) != p) {
    Rcpp::stop("'%s' must have length equal to ncol(X).", name);
  }
  for (arma::uword j = 0; j < p; ++j) {
    const double v = b_rcpp[static_cast<R_xlen_t>(j)];
    if (Rcpp::NumericVector::is_na(v)) continue;
    if (std::isnan(v) || v == -unb) Rcpp::stop("'%s' cannot contain NaN or opposite-sign Inf.", name);
    out[j] = v;
    if (std::isfinite(v)) has_bounds = true;
  }
  return out;
}

// Exact Mahalanobis distances ||L_low^-1 * dx||_2 for a batch of displacement columns DX.
// Because Sigma = L * L', d_M^2 = dx' * (L * L')^-1 * dx = ||L^-1 * dx||_2^2.
// Forward-solving the triangular system L * U = DX avoids ever inverting Sigma.
inline arma::vec solve_mahal(const arma::mat& L_low, const arma::mat& DX) {
  arma::mat U = arma::solve(arma::trimatl(L_low), DX, arma::solve_opts::fast);
  return arma::sqrt(arma::sum(arma::square(U), 0)).t();
}

} // namespace

// [[Rcpp::export]]
arma::mat cholesky_shrink_cpp(const arma::mat& X, double lambda = 0.05) {
  if (X.n_rows < 2 || X.n_cols < 1) Rcpp::stop("'X' must have at least 2 rows and 1 column.");
  if (!X.is_finite()) Rcpp::stop("'X' must contain only finite values (no NA, NaN, or Inf).");
  if (!std::isfinite(lambda) || lambda < 0.0 || lambda > 1.0) {
    Rcpp::stop("'lambda' must be a finite number in [0, 1].");
  }

  // 1. Sample covariance S (p x p) captures each feature's variance (diagonal)
  //    and pairwise linear co-movement (off-diagonals).
  arma::mat S = arma::cov(X);
  arma::vec d = S.diag();
  if (arma::any(d <= 0.0)) {
    Rcpp::stop("'X' contains zero-variance column(s); exclude constant features first.");
  }

  // 2. Linear shrinkage blends S toward its diagonal variances:
  //    S_reg = (1 - lambda) * S + lambda * diag(S).
  //    Dampening off-diagonal correlations by (1 - lambda) guarantees S_reg is strictly
  //    invertible even when features are collinear or observations are fewer than features (n < p).
  arma::mat S_reg = (1.0 - lambda) * S + lambda * arma::diagmat(d);

  // 3. Lower Cholesky factor L is the "matrix square root" (L * L' = S_reg) that stretches
  //    and tilts spherical standard-normal noise into the data's correlated ellipse.
  arma::mat L;
  if (!arma::chol(L, S_reg, "lower")) {
    Rcpp::stop("Cholesky decomposition failed: covariance is not positive-definite (try lambda > 0).");
  }
  return L;
}

// [[Rcpp::export]]
Rcpp::List perturb_batch_cpp(const arma::mat& X, const arma::mat& L, double sigma, int n_batch = 1,
                             Rcpp::Nullable<Rcpp::NumericVector> lower = R_NilValue,
                             Rcpp::Nullable<Rcpp::NumericVector> upper = R_NilValue) {
  const arma::uword n = X.n_rows, p = X.n_cols;
  if (n < 1 || p < 1) Rcpp::stop("'X' must have at least 1 row and 1 column.");
  if (L.n_rows != p || L.n_cols != p) Rcpp::stop("'L' dimensions must match ncol(X) x ncol(X).");
  if (!L.is_finite()) Rcpp::stop("'L' must contain only finite values.");
  if (arma::any(L.diag() <= 0.0)) Rcpp::stop("'L' must have strictly positive diagonal entries.");
  for (arma::uword c = 1; c < p; ++c) {
    for (arma::uword r = 0; r < c; ++r) {
      if (std::abs(L(r, c)) > 1e-12) {
        Rcpp::stop("'L' must be lower-triangular (use cholesky_shrink_cpp() or t(chol(...))).");
      }
    }
  }
  if (!std::isfinite(sigma) || sigma < 0.0) Rcpp::stop("'sigma' must be a finite non-negative number.");
  if (n_batch < 1) Rcpp::stop("'n_batch' must be at least 1.");

  bool has_bounds = false, has_na = false;
  arma::vec lo = parse_bound(lower, p, -1.0, "lower", has_bounds);
  arma::vec hi = parse_bound(upper, p,  1.0, "upper", has_bounds);
  if (arma::any(lo > hi)) Rcpp::stop("'lower' cannot exceed 'upper' in any column.");

  std::vector<uint8_t> row_has_na(n, 0);
  for (arma::uword j = 0; j < p; ++j) {
    for (arma::uword i = 0; i < n; ++i) {
      const double x0 = X(i, j);
      if (std::isinf(x0)) Rcpp::stop("'X' cannot contain Inf or -Inf values.");
      if (std::isnan(x0)) { has_na = true; row_has_na[i] = 1; }
    }
  }

  const arma::uword B = static_cast<arma::uword>(n_batch), N = n * B;

  // Zero-copy Armadillo views bound directly onto R's return buffers (saves N*p + N copies).
  Rcpp::NumericMatrix X_out(static_cast<R_xlen_t>(N), static_cast<R_xlen_t>(p));
  Rcpp::NumericVector d_out(static_cast<R_xlen_t>(N));
  arma::mat X_pert(REAL(X_out), N, p, false, true);
  arma::vec d_mahal(REAL(d_out), N, false, true);

  X_pert = arma::repmat(X, B, 1);

  if (sigma > 0.0) {
    // Draw Z ~ N(0, 1) via R's RNG (respects set.seed) while accumulating ||z_r||_2^2 in registers.
    arma::mat Z(N, p);
    for (arma::uword j = 0; j < p; ++j) {
      double* z_col = Z.colptr(j);
      for (arma::uword r = 0; r < N; ++r) {
        const double z = R::rnorm(0.0, 1.0);
        z_col[r] = z;
        d_mahal[r] += z * z;
      }
    }
    // Correlated nudge: X_pert = X_rep + sigma * Z * L', giving row shifts covariance sigma^2 * S_reg.
    X_pert += sigma * Z * arma::trimatl(L).t();

    // Zero-inversion shortcut: L cancels inside (sigma*L*z)'*(L*L')^-1*(sigma*L*z), so d_M = sigma * ||z||_2.
    for (arma::uword r = 0; r < N; ++r) d_mahal[r] = sigma * std::sqrt(d_mahal[r]);
  }

  if (has_na || has_bounds) {
    std::vector<uint8_t> row_clamped(N, 0);
    for (arma::uword j = 0; j < p; ++j) {
      const double lo_j = lo[j], hi_j = hi[j];
      const bool check_lo = std::isfinite(lo_j), check_hi = std::isfinite(hi_j);
      if (!has_na && !check_lo && !check_hi) continue;

      double* xp_col = X_pert.colptr(j);
      const double* x0_col = X.colptr(j);
      for (arma::uword b = 0; b < B; ++b) {
        const arma::uword base = b * n;
        for (arma::uword i = 0; i < n; ++i) {
          const arma::uword r = base + i;
          const double x0 = x0_col[i];
          if (std::isnan(x0)) {
            xp_col[r] = x0; // preserve exact R NA_real_ bit payload
          } else if (check_lo && xp_col[r] < lo_j) {
            xp_col[r] = lo_j;
            if (!row_has_na[i]) row_clamped[r] = 1;
          } else if (check_hi && xp_col[r] > hi_j) {
            xp_col[r] = hi_j;
            if (!row_has_na[i]) row_clamped[r] = 1;
          }
        }
      }
    }

    // Clamping alters dx away from sigma*L*z; recompute exact ||L^-1 * dx||_2 on clamped rows.
    if (has_bounds) {
      std::vector<arma::uword> clamped_idx;
      for (arma::uword r = 0; r < N; ++r) if (row_clamped[r]) clamped_idx.push_back(r);
      if (!clamped_idx.empty()) {
        const arma::uword m = clamped_idx.size();
        arma::mat DX(p, m);
        for (arma::uword c = 0; c < m; ++c) {
          const arma::uword r = clamped_idx[c], i = r % n;
          for (arma::uword j = 0; j < p; ++j) DX(j, c) = X_pert(r, j) - X(i, j);
        }
        arma::vec d_fix = solve_mahal(L, DX);
        for (arma::uword c = 0; c < m; ++c) d_mahal[clamped_idx[c]] = d_fix[c];
      }
    }

    // Partial-NA rows: project onto the marginal covariance Sigma_{O,O} of observed columns O
    // rather than full Sigma^-1 (which would treat missing features as observed zero movement).
    if (has_na) {
      arma::mat L_low = arma::trimatl(L), Sigma = L_low * L_low.t();
      for (arma::uword i = 0; i < n; ++i) {
        if (!row_has_na[i]) continue;
        arma::uvec obs = arma::find_finite(X.row(i));
        if (obs.is_empty()) {
          for (arma::uword b = 0; b < B; ++b) d_mahal[b * n + i] = 0.0;
          continue;
        }
        arma::mat DX_obs(obs.n_elem, B), L_obs;
        for (arma::uword b = 0; b < B; ++b) {
          for (arma::uword k = 0; k < obs.n_elem; ++k) {
            DX_obs(k, b) = X_pert(b * n + i, obs[k]) - X(i, obs[k]);
          }
        }
        if (!arma::chol(L_obs, Sigma.submat(obs, obs), "lower")) {
          Rcpp::stop("Cholesky failed on observed feature submatrix.");
        }
        arma::vec d_obs = solve_mahal(L_obs, DX_obs);
        for (arma::uword b = 0; b < B; ++b) d_mahal[b * n + i] = d_obs[b];
      }
    }
  }

  return Rcpp::List::create(Rcpp::Named("X_pert") = X_out, Rcpp::Named("d_mahal") = d_out);
}
