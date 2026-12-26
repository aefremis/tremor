#include <RcppArmadillo.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
// [[Rcpp::depends(RcppArmadillo)]]

namespace {

inline void validate_quantile_prob(double q) {
  if (!std::isfinite(q) || q < 0.0 || q > 1.0) Rcpp::stop("'q' must be a finite probability in [0, 1].");
}

inline void check_rep_dims(arma::uword n, arma::uword N, arma::uword d_len,
                           const char* n_msg, const char* mult_msg) {
  if (n < 1) Rcpp::stop(n_msg);
  if (N < n || (N % n) != 0) Rcpp::stop(mult_msg);
  if (d_len != N) Rcpp::stop("'d_mahal' length must match perturbed predictions.");
}

inline double check_dm(double dm) {
  if (!std::isfinite(dm)) Rcpp::stop("'d_mahal' must contain only finite values.");
  if (dm < 0.0) Rcpp::stop("'d_mahal' must be non-negative.");
  return dm;
}

inline double clamp_prob(double v, const char* range_msg) {
  if (!std::isfinite(v)) Rcpp::stop("Probability predictions must be finite (no NA, NaN, or Inf).");
  if (v < -1e-9 || v > 1.0 + 1e-9) Rcpp::stop(range_msg);
  return std::clamp(v, 0.0, 1.0);
}

inline void record_flip(arma::uword i, double dm, double* flip_row, double* min_d, double& sum_flip) {
  flip_row[i] += 1.0;
  sum_flip += 1.0;
  if (dm < min_d[i]) min_d[i] = dm;
}

// Replace untouched +Inf sentinels (observations that never flipped) with R's NA_real_.
inline void finalize_min_dist(Rcpp::NumericVector& min_dist) {
  double* ptr = REAL(min_dist);
  for (R_xlen_t i = 0; i < min_dist.size(); ++i) {
    if (!std::isfinite(ptr[i])) ptr[i] = NA_REAL;
  }
}

// Per-observation worst-case (max) and q-th quantile local Lipschitz constants.
// Local Lipschitz measures local steepness ("rise over run"): |f(x_pert) - f(x)| / d_M(x_pert, x).
// ratios_RxN has layout (R rows x n cols) so observation i's R draws sit contiguously in memory;
// -1.0 marks immobilized draws (d_M == 0) skipped to prevent 0/0 division.
Rcpp::List compute_lipschitz_rows(const arma::mat& ratios_RxN, double q) {
  const arma::uword R = ratios_RxN.n_rows, n = ratios_RxN.n_cols;
  Rcpp::NumericVector lip_max(static_cast<R_xlen_t>(n), NA_REAL);
  Rcpp::NumericVector lip_q(static_cast<R_xlen_t>(n), NA_REAL);
  Rcpp::IntegerVector n_valid(static_cast<R_xlen_t>(n), 0);

  std::vector<double> buf;
  buf.reserve(R);

  for (arma::uword i = 0; i < n; ++i) {
    buf.clear();
    double max_v = -1.0;
    const double* col_ptr = ratios_RxN.colptr(i);
    for (arma::uword b = 0; b < R; ++b) {
      if (col_ptr[b] >= 0.0) {
        buf.push_back(col_ptr[b]);
        if (col_ptr[b] > max_v) max_v = col_ptr[b];
      }
    }

    const R_xlen_t i_r = static_cast<R_xlen_t>(i);
    n_valid[i_r] = static_cast<int>(buf.size());
    if (buf.empty()) continue;
    lip_max[i_r] = max_v;

    // R Type-7 quantile via linear interpolation at continuous rank h = q * (m - 1),
    // computed in O(m) linear time via std::nth_element rather than a full O(m log m) sort.
    const double h = q * static_cast<double>(buf.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(h));
    const std::size_t hi = std::min(buf.size() - 1, static_cast<std::size_t>(std::ceil(h)));
    std::nth_element(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(lo), buf.end());
    const double v_lo = buf[lo];
    const double v_hi = (hi > lo)
      ? *std::min_element(buf.begin() + static_cast<std::ptrdiff_t>(hi), buf.end())
      : v_lo;
    lip_q[i_r] = v_lo + (h - static_cast<double>(lo)) * (v_hi - v_lo);
  }

  return Rcpp::List::create(
    Rcpp::Named("lip_max") = lip_max, Rcpp::Named("lip_q95") = lip_q,
    Rcpp::Named("n_valid_lip") = n_valid
  );
}

// Fused single-pass probability fragility aggregator shared by binary and multiclass kernels.
// Evaluates each draw (i, r) on the fly via draw_fn(i, r, shift, flipped) with zero length-N temporaries.
template <typename DrawFn>
Rcpp::List aggregate_prob_core(arma::uword n, arma::uword R, const arma::vec& d_mahal,
                               const Rcpp::NumericVector& margin_out, const arma::vec& conf_weight,
                               double margin, double q, DrawFn&& draw_fn) {
  if (!std::isfinite(margin) || margin < 0.0) Rcpp::stop("'margin' must be a finite non-negative number.");
  validate_quantile_prob(q);

  const R_xlen_t n_r = static_cast<R_xlen_t>(n), R_r = static_cast<R_xlen_t>(R);
  Rcpp::NumericVector flip_out(n_r), shift_out(n_r), mw_out(n_r), min_flip_dist(n_r, arma::datum::inf);
  Rcpp::NumericVector rep_flip_rate(R_r), rep_hc_flip_rate(R_r, NA_REAL), rep_mw_fragility(R_r), rep_prob_shift(R_r);
  Rcpp::LogicalVector is_high_conf(n_r, false);

  double *flip_row = REAL(flip_out), *shift_row = REAL(shift_out), *min_d = REAL(min_flip_dist);
  const double *bm = REAL(margin_out), *cw = conf_weight.memptr(), *d_ptr = d_mahal.memptr();

  // High-confidence subset H = {i : margin_i > margin} isolates predictions safely clear of the boundary.
  arma::uword n_hc = 0;
  for (arma::uword i = 0; i < n; ++i) {
    if (bm[i] > margin) { is_high_conf[static_cast<R_xlen_t>(i)] = true; ++n_hc; }
  }

  arma::mat ratios_RxN(R, n);
  ratios_RxN.fill(-1.0);
  const double inv_n = 1.0 / static_cast<double>(n), inv_R = 1.0 / static_cast<double>(R);
  const double inv_hc = (n_hc > 0) ? (1.0 / static_cast<double>(n_hc)) : 0.0;

  for (arma::uword b = 0; b < R; ++b) {
    const arma::uword base = b * n;
    double sum_flip = 0.0, sum_hc = 0.0, sum_mw = 0.0, sum_sh = 0.0;

    for (arma::uword i = 0; i < n; ++i) {
      const arma::uword r = base + i;
      const double dm = check_dm(d_ptr[r]);
      double sh = 0.0;
      bool fl = false;
      draw_fn(i, r, sh, fl);

      shift_row[i] += sh;
      sum_sh += sh;
      if (fl) {
        record_flip(i, dm, flip_row, min_d, sum_flip);
        // Weight each flip by baseline confidence cw[i] in [0, 1] so confident collapses
        // contribute proportionally more than borderline flips near the threshold.
        sum_mw += cw[i];
        if (bm[i] > margin) sum_hc += 1.0;
      }
      if (dm > 0.0) ratios_RxN(b, i) = sh / dm;
    }

    const R_xlen_t b_r = static_cast<R_xlen_t>(b);
    rep_flip_rate[b_r] = sum_flip * inv_n;
    if (n_hc > 0) rep_hc_flip_rate[b_r] = sum_hc * inv_hc;
    rep_mw_fragility[b_r] = sum_mw * inv_n;
    rep_prob_shift[b_r] = sum_sh * inv_n;
  }

  double* mw_row = REAL(mw_out);
  for (arma::uword i = 0; i < n; ++i) {
    flip_row[i] *= inv_R;
    shift_row[i] *= inv_R;
    mw_row[i] = cw[i] * flip_row[i];
  }
  finalize_min_dist(min_flip_dist);
  Rcpp::List lip = compute_lipschitz_rows(ratios_RxN, q);

  return Rcpp::List::create(
    Rcpp::Named("flip_rate") = flip_out, Rcpp::Named("prob_shift") = shift_out,
    Rcpp::Named("margin") = margin_out, Rcpp::Named("is_high_conf") = is_high_conf,
    Rcpp::Named("mw_fragility") = mw_out, Rcpp::Named("min_flip_dist") = min_flip_dist,
    Rcpp::Named("lip_max") = lip["lip_max"], Rcpp::Named("lip_q95") = lip["lip_q95"],
    Rcpp::Named("n_valid_lip") = lip["n_valid_lip"], Rcpp::Named("rep_flip_rate") = rep_flip_rate,
    Rcpp::Named("rep_hc_flip_rate") = rep_hc_flip_rate, Rcpp::Named("rep_mw_fragility") = rep_mw_fragility,
    Rcpp::Named("rep_prob_shift") = rep_prob_shift, Rcpp::Named("n_high_conf") = static_cast<int>(n_hc)
  );
}

} // namespace

// [[Rcpp::export]]
Rcpp::List summarize_lipschitz_cpp(const arma::mat& delta_f, const arma::mat& d_mahal, double q = 0.95) {
  const arma::uword n = delta_f.n_rows, R = delta_f.n_cols;
  if (n < 1 || R < 1) Rcpp::stop("'delta_f' must have at least 1 row and 1 column.");
  if (d_mahal.n_rows != n || d_mahal.n_cols != R) Rcpp::stop("'d_mahal' dimensions must match 'delta_f'.");
  validate_quantile_prob(q);

  arma::mat ratios_RxN(R, n);
  ratios_RxN.fill(-1.0);
  for (arma::uword b = 0; b < R; ++b) {
    for (arma::uword i = 0; i < n; ++i) {
      const double df = delta_f(i, b), dm = d_mahal(i, b);
      if (!std::isfinite(df) || !std::isfinite(dm)) {
        Rcpp::stop("'delta_f' and 'd_mahal' must contain only finite values.");
      }
      if (df < 0.0 || dm < 0.0) Rcpp::stop("'delta_f' and 'd_mahal' must be non-negative.");
      if (dm > 0.0) ratios_RxN(b, i) = df / dm;
    }
  }
  return compute_lipschitz_rows(ratios_RxN, q);
}

// [[Rcpp::export]]
Rcpp::List metrics_prob_cpp(const arma::vec& y0, const arma::vec& y_pert, const arma::vec& d_mahal,
                            double threshold = 0.5, double margin = 0.1, double q = 0.95) {
  const arma::uword n = y0.n_elem, N = y_pert.n_elem;
  check_rep_dims(n, N, d_mahal.n_elem, "'y0' must have length >= 1.",
                 "'y_pert' length must be a positive multiple of length(y0).");
  if (!std::isfinite(threshold) || threshold <= 0.0 || threshold >= 1.0) {
    Rcpp::stop("'threshold' must be strictly in (0, 1).");
  }

  constexpr const char* kProbMsg =
    "Probability predictions must lie in [0, 1] (for glm, ensure predict_fn uses type = 'response').";

  // Baseline margin |p0 - threshold| rescaled by max(threshold, 1 - threshold) yields confidence in [0, 1].
  const double max_m = std::max(threshold, 1.0 - threshold);
  Rcpp::NumericVector margin_out(static_cast<R_xlen_t>(n));
  arma::vec p0_c(n), conf_weight(n);
  std::vector<uint8_t> c0(n);
  double* bm = REAL(margin_out);

  for (arma::uword i = 0; i < n; ++i) {
    p0_c[i] = clamp_prob(y0[i], kProbMsg);
    c0[i] = (p0_c[i] >= threshold) ? 1 : 0;
    bm[i] = std::abs(p0_c[i] - threshold);
    conf_weight[i] = std::min(1.0, bm[i] / max_m);
  }

  const double *yp = y_pert.memptr(), *p0_ptr = p0_c.memptr();
  return aggregate_prob_core(
    n, N / n, d_mahal, margin_out, conf_weight, margin, q,
    [&](arma::uword i, arma::uword r, double& sh, bool& fl) {
      const double pp = clamp_prob(yp[r], kProbMsg);
      sh = std::abs(pp - p0_ptr[i]);
      fl = (((pp >= threshold) ? 1 : 0) != c0[i]);
    }
  );
}

// [[Rcpp::export]]
Rcpp::List reduce_multiclass_chunk_cpp(const arma::mat& P0, const arma::mat& P_pert) {
  const arma::uword n = P0.n_rows, K = P0.n_cols, N = P_pert.n_rows;
  if (n < 1 || K < 2) Rcpp::stop("'P0' must have at least 1 row and 2 columns.");
  if (P_pert.n_cols != K || N < n || (N % n) != 0) {
    Rcpp::stop("'P_pert' must have ncol == ncol(P0) and nrow a positive multiple of nrow(P0).");
  }

  constexpr const char* kMcMsg = "Multiclass probability entries must lie in [0, 1].";
  const arma::uword B = N / n;

  // Half-gap 0.5*(p_(1) - p_(2)) between top-2 classes is the exact probability shift needed to cause a tie
  // (matching |p0 - 0.5| when K = 2); full gap in [0, 1] is normalized confidence weight.
  arma::mat P0_c(n, K);
  std::vector<arma::uword> k_star(n);
  Rcpp::NumericVector base_margin(static_cast<R_xlen_t>(n)), conf_weight(static_cast<R_xlen_t>(n));

  for (arma::uword i = 0; i < n; ++i) {
    double best = -1.0, second = -1.0;
    arma::uword best_k = 0;
    for (arma::uword k = 0; k < K; ++k) {
      const double pk = clamp_prob(P0(i, k), kMcMsg);
      P0_c(i, k) = pk;
      if (pk > best) { second = best; best = pk; best_k = k; }
      else if (pk > second) { second = pk; }
    }
    k_star[i] = best_k;
    const double gap = std::max(0.0, best - second);
    base_margin[static_cast<R_xlen_t>(i)] = 0.5 * gap;
    conf_weight[static_cast<R_xlen_t>(i)] = std::min(1.0, gap);
  }

  // Column-major pass over K accumulates Total Variation distance TV(P', P0) = 0.5 * sum_k |P'_k - P0_k|
  // (which reduces identically to |p' - p0| for binary K = 2) and tracks argmax class per row.
  Rcpp::NumericVector tv_shift(static_cast<R_xlen_t>(N));
  Rcpp::IntegerVector flipped(static_cast<R_xlen_t>(N));
  double* tv_ptr = REAL(tv_shift);
  int* fl_ptr = INTEGER(flipped);
  arma::vec best_pert(N);
  best_pert.fill(-1.0);
  std::vector<arma::uword> k_pert(N, 0);

  for (arma::uword k = 0; k < K; ++k) {
    const double *p0_col = P0_c.colptr(k), *pp_col = P_pert.colptr(k);
    for (arma::uword b = 0; b < B; ++b) {
      const arma::uword base = b * n;
      for (arma::uword i = 0; i < n; ++i) {
        const arma::uword r = base + i;
        const double pp = clamp_prob(pp_col[r], kMcMsg);
        tv_ptr[r] += std::abs(pp - p0_col[i]);
        if (pp > best_pert[r]) { best_pert[r] = pp; k_pert[r] = k; }
      }
    }
  }
  for (arma::uword b = 0; b < B; ++b) {
    const arma::uword base = b * n;
    for (arma::uword i = 0; i < n; ++i) {
      const arma::uword r = base + i;
      tv_ptr[r] *= 0.5;
      fl_ptr[r] = (k_pert[r] != k_star[i]) ? 1 : 0;
    }
  }

  return Rcpp::List::create(
    Rcpp::Named("tv_shift") = tv_shift, Rcpp::Named("flipped") = flipped,
    Rcpp::Named("base_margin") = base_margin, Rcpp::Named("conf_weight") = conf_weight
  );
}

// [[Rcpp::export]]
Rcpp::List metrics_multiclass_reduced_cpp(const arma::vec& tv_shift, const Rcpp::IntegerVector& flipped,
                                          const arma::vec& base_margin, const arma::vec& conf_weight,
                                          const arma::vec& d_mahal, double margin = 0.1, double q = 0.95) {
  const arma::uword n = base_margin.n_elem, N = tv_shift.n_elem;
  if (n < 1 || conf_weight.n_elem != n) {
    Rcpp::stop("'base_margin' and 'conf_weight' must have matching non-zero length.");
  }
  if (!base_margin.is_finite() || !conf_weight.is_finite()) Rcpp::stop("Reduced multiclass vectors must be finite.");
  if (static_cast<arma::uword>(flipped.size()) != N) {
    Rcpp::stop("'tv_shift' and 'flipped' lengths must be a positive multiple of nrow(P0).");
  }
  check_rep_dims(n, N, d_mahal.n_elem, "'base_margin' must be non-empty.",
                 "'tv_shift' and 'flipped' lengths must be a positive multiple of nrow(P0).");

  Rcpp::NumericVector margin_out(base_margin.begin(), base_margin.end());
  const double* tv_ptr = tv_shift.memptr();
  const int* fl_ptr = INTEGER(flipped);

  return aggregate_prob_core(
    n, N / n, d_mahal, margin_out, conf_weight, margin, q,
    [&](arma::uword /*i*/, arma::uword r, double& sh, bool& fl) {
      sh = tv_ptr[r];
      if (!std::isfinite(sh) || sh < 0.0) Rcpp::stop("Reduced multiclass vectors must be finite.");
      fl = (fl_ptr[r] != 0);
    }
  );
}

// [[Rcpp::export]]
Rcpp::List metrics_multiclass_cpp(const arma::mat& P0, const arma::mat& P_pert, const arma::vec& d_mahal,
                                  double margin = 0.1, double q = 0.95) {
  Rcpp::List red = reduce_multiclass_chunk_cpp(P0, P_pert);
  return metrics_multiclass_reduced_cpp(
    Rcpp::as<arma::vec>(red["tv_shift"]), red["flipped"],
    Rcpp::as<arma::vec>(red["base_margin"]), Rcpp::as<arma::vec>(red["conf_weight"]),
    d_mahal, margin, q
  );
}

// [[Rcpp::export]]
Rcpp::List metrics_class_cpp(const Rcpp::IntegerVector& c0, const Rcpp::IntegerVector& c_pert,
                             const arma::vec& d_mahal) {
  const arma::uword n = static_cast<arma::uword>(c0.size()), N = static_cast<arma::uword>(c_pert.size());
  check_rep_dims(n, N, d_mahal.n_elem, "'c0' must have length >= 1.",
                 "'c_pert' length must be a positive multiple of length(c0).");

  const arma::uword R = N / n;
  const int *c0_ptr = INTEGER(c0), *cp_ptr = INTEGER(c_pert);
  const double* d_ptr = d_mahal.memptr();
  for (arma::uword i = 0; i < n; ++i) {
    if (c0_ptr[i] == NA_INTEGER) Rcpp::stop("Class predictions must not contain NA.");
  }

  Rcpp::NumericVector flip_out(c0.size()), min_flip_dist(c0.size(), arma::datum::inf);
  Rcpp::NumericVector rep_flip_rate(static_cast<R_xlen_t>(R));
  double *flip_row = REAL(flip_out), *min_d = REAL(min_flip_dist);
  const double inv_n = 1.0 / static_cast<double>(n), inv_R = 1.0 / static_cast<double>(R);

  for (arma::uword b = 0; b < R; ++b) {
    const arma::uword base = b * n;
    double sum_flip = 0.0;
    for (arma::uword i = 0; i < n; ++i) {
      const arma::uword r = base + i;
      if (cp_ptr[r] == NA_INTEGER) Rcpp::stop("Class predictions must not contain NA.");
      const double dm = check_dm(d_ptr[r]);
      if (cp_ptr[r] != c0_ptr[i]) record_flip(i, dm, flip_row, min_d, sum_flip);
    }
    rep_flip_rate[static_cast<R_xlen_t>(b)] = sum_flip * inv_n;
  }

  for (arma::uword i = 0; i < n; ++i) flip_row[i] *= inv_R;
  finalize_min_dist(min_flip_dist);

  return Rcpp::List::create(
    Rcpp::Named("flip_rate") = flip_out, Rcpp::Named("min_flip_dist") = min_flip_dist,
    Rcpp::Named("rep_flip_rate") = rep_flip_rate
  );
}

// [[Rcpp::export]]
Rcpp::List metrics_reg_cpp(const arma::vec& y0, const arma::vec& y_pert, const arma::vec& d_mahal,
                           double tol = 0.05, double eps = 1e-8, double q = 0.95) {
  const arma::uword n = y0.n_elem, N = y_pert.n_elem;
  check_rep_dims(n, N, d_mahal.n_elem, "'y0' must have length >= 1.",
                 "'y_pert' length must be a positive multiple of length(y0).");
  if (!std::isfinite(tol) || tol < 0.0) Rcpp::stop("'tol' must be a finite non-negative number.");
  if (!std::isfinite(eps) || eps <= 0.0) Rcpp::stop("'eps' must be a finite strictly positive number.");
  validate_quantile_prob(q);

  // Pre-invert floored baseline scale 1 / max(|y0_i|, eps) to avoid division by zero near y0 = 0
  // and replace per-draw division inside the N-row loop with fast multiplication.
  arma::vec inv_denom(n);
  for (arma::uword i = 0; i < n; ++i) {
    if (!std::isfinite(y0[i])) Rcpp::stop("Regression predictions must be finite (no NA, NaN, or Inf).");
    inv_denom[i] = 1.0 / std::max(std::abs(y0[i]), eps);
  }

  const arma::uword R = N / n;
  const R_xlen_t n_r = static_cast<R_xlen_t>(n), R_r = static_cast<R_xlen_t>(R);
  Rcpp::NumericVector abs_out(n_r), rel_out(n_r), exc_out(n_r);
  Rcpp::NumericVector rep_abs_drift(R_r), rep_rel_drift(R_r), rep_exceed_rate(R_r);
  double *row_abs = REAL(abs_out), *row_rel = REAL(rel_out), *row_exc = REAL(exc_out);
  const double *y0_ptr = y0.memptr(), *yp_ptr = y_pert.memptr(), *d_ptr = d_mahal.memptr(), *id_ptr = inv_denom.memptr();

  arma::mat ratios_RxN(R, n);
  ratios_RxN.fill(-1.0);
  const double inv_n = 1.0 / static_cast<double>(n), inv_R = 1.0 / static_cast<double>(R);

  for (arma::uword b = 0; b < R; ++b) {
    const arma::uword base = b * n;
    double sum_abs = 0.0, sum_rel = 0.0, sum_exc = 0.0;

    for (arma::uword i = 0; i < n; ++i) {
      const arma::uword r = base + i;
      const double yp = yp_ptr[r];
      if (!std::isfinite(yp)) Rcpp::stop("Regression predictions must be finite (no NA, NaN, or Inf).");
      const double dm = check_dm(d_ptr[r]);
      const double ad = std::abs(yp - y0_ptr[i]);
      const double rd = ad * id_ptr[i];

      row_abs[i] += ad; row_rel[i] += rd;
      sum_abs += ad;    sum_rel += rd;
      if (rd > tol) { row_exc[i] += 1.0; sum_exc += 1.0; }
      if (dm > 0.0) ratios_RxN(b, i) = ad / dm;
    }

    const R_xlen_t b_r = static_cast<R_xlen_t>(b);
    rep_abs_drift[b_r] = sum_abs * inv_n;
    rep_rel_drift[b_r] = sum_rel * inv_n;
    rep_exceed_rate[b_r] = sum_exc * inv_n;
  }

  for (arma::uword i = 0; i < n; ++i) {
    row_abs[i] *= inv_R; row_rel[i] *= inv_R; row_exc[i] *= inv_R;
  }
  Rcpp::List lip = compute_lipschitz_rows(ratios_RxN, q);

  return Rcpp::List::create(
    Rcpp::Named("abs_drift") = abs_out, Rcpp::Named("rel_drift") = rel_out,
    Rcpp::Named("exceed_rate") = exc_out, Rcpp::Named("lip_max") = lip["lip_max"],
    Rcpp::Named("lip_q95") = lip["lip_q95"], Rcpp::Named("n_valid_lip") = lip["n_valid_lip"],
    Rcpp::Named("rep_abs_drift") = rep_abs_drift, Rcpp::Named("rep_rel_drift") = rep_rel_drift,
    Rcpp::Named("rep_exceed_rate") = rep_exceed_rate
  );
}
