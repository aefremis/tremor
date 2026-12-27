#' Plot Stability and Local Lipschitz Decay Curves
#'
#' Visualizes a `"tremor_curve"` object using publication-styled `ggplot2` (when
#' installed) or base R `graphics`. By default (`metric = "auto"`), renders a
#' two-panel **Stability & Local Lipschitz Profile** for continuous/probability
#' models, or a single-panel **Stability Decay Curve** for hard-label
#' classifiers.
#'
#' @param x A `"tremor_curve"` object returned by [tremor_curve()].
#' @param metric `"auto"` (default), `"profile"` (two-panel stability + local
#'   Lipschitz profile), or the name of a specific metric in `x$curve$metric`
#'   (e.g., `"stability"`, `"hc_flip_rate"`, `"mw_fragility"`, `"exceed_rate"`,
#'   `"rel_drift"`, `"lip_q95_mean"`).
#' @param engine Plotting backend: `"auto"` (default; uses `ggplot2` if
#'   installed, otherwise base `graphics`), `"ggplot2"`, or `"base"`.
#' @param ... Unused; included for S3 method compatibility.
#'
#' @return A `ggplot` object when using `"ggplot2"`, or `invisible(x)` when
#'   using `"base"`.
#'
#' @examples
#' fit <- lm(mpg ~ wt + hp, data = mtcars)
#' crv <- tremor_curve(fit, mtcars, sigmas = c(0.05, 0.2), n_rep = 20L)
#' plot(crv)
#'
#' @export
plot.tremor_curve <- function(x, metric = "auto",
                              engine = c("auto", "ggplot2", "base"), ...) {
  .data <- NULL
  eng <- .resolve_plot_engine(match.arg(engine))
  crv <- x$curve
  avail <- unique(crv$metric)
  has_lip <- all(c("lip_q95_mean", "lip_max_mean") %in% avail)
  if (identical(metric, "auto")) {
    metric <- if (has_lip) "profile" else "stability"
  }

  sub_txt <- sprintf(
    "%s (n = %d, B = %d)",
    .pretty_label(x$params$subtask), x$params$n_obs, x$params$n_rep
  )
  x_lab <- "Perturbation Intensity (Mahalanobis SD)"

  if (identical(metric, "profile")) {
    if (!has_lip) {
      stop(
        paste0(
          "metric = 'profile' requires continuous Lipschitz metrics ",
          "(not available for hard-class tasks)."
        ),
        call. = FALSE
      )
    }
    return(.plot_curve_profile(x, crv, eng, sub_txt, x_lab))
  }

  if (!(metric %in% avail)) {
    stop(
      sprintf(
        "Metric '%s' not found in curve; available: %s.",
        metric, paste(avail, collapse = ", ")
      ),
      call. = FALSE
    )
  }
  sub <- data.table::copy(crv[crv$metric == metric, ])
  has_ci <- any(is.finite(sub$ci_lower) & is.finite(sub$ci_upper))
  m_lab <- .pretty_label(metric)

  if (eng == "ggplot2") {
    p <- ggplot2::ggplot(sub, ggplot2::aes(x = .data$sigma, y = .data$estimate))
    if (has_ci) {
      p <- p + ggplot2::geom_ribbon(
        ggplot2::aes(ymin = .data$ci_lower, ymax = .data$ci_upper),
        fill = .tremor_pal$sky, alpha = 0.24, na.rm = TRUE
      )
    }
    return(
      p +
        ggplot2::geom_line(
          color = .tremor_pal$blue, linewidth = 0.95, na.rm = TRUE
        ) +
        ggplot2::geom_point(
          color = .tremor_pal$blue, size = 2.8, na.rm = TRUE
        ) +
        ggplot2::labs(
          title = sprintf("%s across perturbation intensities", m_lab),
          subtitle = sub_txt, x = x_lab, y = m_lab
        ) +
        .theme_tremor()
    )
  }

  .base_curve_panel(
    sub$sigma, sub$estimate,
    lo = if (has_ci) sub$ci_lower else NULL,
    hi = if (has_ci) sub$ci_upper else NULL,
    xlab = x_lab, ylab = m_lab,
    main = sprintf("%s (%s)", m_lab, .pretty_label(x$params$subtask))
  )
  invisible(x)
}

#' Plot Conditional or Group Feature Fragility Rankings
#'
#' @param x A `"tremor_features"` object returned by [tremor_features()].
#' @param metric `"auto"` (default; uses `x$primary_metric`) or the name of any
#'   numeric metric column in `x$ranking`.
#' @param top_n Maximum number of features/groups to display. Default is `20L`.
#' @param engine Plotting backend: `"auto"` (default), `"ggplot2"`, or `"base"`.
#' @param ... Unused; included for S3 method compatibility.
#'
#' @return A `ggplot` object when using `"ggplot2"`, or `invisible(x)` when
#'   using `"base"`.
#'
#' @export
plot.tremor_features <- function(x, metric = "auto", top_n = 20L,
                                 engine = c("auto", "ggplot2", "base"), ...) {
  .data <- NULL
  eng <- .resolve_plot_engine(match.arg(engine))
  if (identical(metric, "auto")) metric <- x$primary_metric

  dt <- data.table::copy(x$ranking)
  num_cols <- names(dt)[vapply(dt, is.numeric, logical(1L))]
  valid_cols <- setdiff(num_cols, c("n_features", "ci_lower", "ci_upper"))
  if (!(metric %in% valid_cols)) {
    stop(
      sprintf(
        "Metric '%s' not found in ranking; available: %s.",
        metric, paste(valid_cols, collapse = ", ")
      ),
      call. = FALSE
    )
  }

  # Sort so the most fragile features appear at the top (ascending for
  # stability, descending for fragility/drift/Lipschitz metrics).
  sort_dir <- if (identical(metric, "stability")) 1L else -1L
  data.table::setorderv(dt, cols = metric, order = sort_dir)
  dt <- dt[seq_len(min(nrow(dt), max(1L, as.integer(top_n))))]

  show_ci <- identical(metric, x$primary_metric) &&
    all(c("ci_lower", "ci_upper") %in% names(dt)) &&
    any(is.finite(dt$ci_lower) & is.finite(dt$ci_upper))

  # Reverse factor levels so rank #1 plots at the top of the horizontal y-axis
  data.table::set(
    dt, j = "feature_ord", value = factor(dt$feature, levels = rev(dt$feature))
  )
  data.table::set(dt, j = "val", value = dt[[metric]])
  m_lab <- .pretty_label(metric)
  mode_lbl <- if (x$params$mode == "conditional") "Conditional" else "Marginal"
  title_txt <- sprintf("%s feature fragility ranking", mode_lbl)
  sub_txt <- sprintf(
    "Perturbation intensity sigma = %g (n = %d, B = %d)",
    x$params$sigma, x$params$n_obs, x$params$n_rep
  )

  if (eng == "ggplot2") {
    p <- ggplot2::ggplot(
      dt, ggplot2::aes(x = .data$val, y = .data$feature_ord)
    ) +
      ggplot2::geom_segment(
        ggplot2::aes(
          x = 0, xend = .data$val,
          y = .data$feature_ord, yend = .data$feature_ord
        ),
        color = .tremor_pal$sky, linewidth = 0.75
      )
    if (show_ci) {
      p <- p + ggplot2::geom_errorbar(
        ggplot2::aes(xmin = .data$ci_lower, xmax = .data$ci_upper),
        orientation = "y", width = 0.22, linewidth = 0.6,
        color = .tremor_pal$blue, na.rm = TRUE
      )
    }
    return(
      p +
        ggplot2::geom_point(
          color = .tremor_pal$blue, size = 3.0, na.rm = TRUE
        ) +
        ggplot2::labs(
          title = title_txt, subtitle = sub_txt, x = m_lab, y = NULL
        ) +
        .theme_tremor() +
        ggplot2::theme(panel.grid.major.y = ggplot2::element_blank())
    )
  }

  vals_rev <- rev(dt$val)
  labs_rev <- rev(dt$feature)
  y_pos <- seq_along(vals_rev)
  x_hi <- max(c(vals_rev, if (show_ci) dt$ci_upper else NULL), na.rm = TRUE)
  if (!is.finite(x_hi) || x_hi <= 0) x_hi <- 1

  # Scale left margin proportionally to longest feature name (clamped to 6..14)
  left_mar <- max(6, min(14, max(nchar(labs_rev)) * 0.6 + 2))
  old_par <- graphics::par(mar = c(4.2, left_mar, 2.8, 1.5))
  on.exit(graphics::par(old_par), add = TRUE)
  graphics::plot(
    vals_rev, y_pos,
    xlim = c(0, x_hi * 1.06), ylim = c(0.5, length(y_pos) + 0.5),
    yaxt = "n", pch = 19, col = .tremor_pal$blue, xlab = m_lab, ylab = "",
    main = sprintf("%s (sigma = %g)", title_txt, x$params$sigma)
  )
  graphics::axis(2, at = y_pos, labels = labs_rev, las = 1)
  graphics::segments(
    0, y_pos, vals_rev, y_pos, col = .tremor_pal$sky, lwd = 2.2
  )
  if (show_ci) {
    graphics::segments(
      rev(dt$ci_lower), y_pos, rev(dt$ci_upper), y_pos,
      col = .tremor_pal$blue, lwd = 1.6
    )
  }
  graphics::points(
    vals_rev, y_pos, pch = 19, col = .tremor_pal$blue, cex = 1.15
  )
  invisible(x)
}

#' Plot Observation-Level Local Fragility Diagnostics
#'
#' @param x A `"tremor_test"` object returned by [tremor_test()].
#' @param type Diagnostic view: `"auto"` (default; margin vs. flip rate for
#'   probability tasks, baseline prediction vs. `lip_q95` for regression, ranked
#'   flip rate for hard classes), `"fragility"`, or `"lipschitz"`.
#' @param engine Plotting backend: `"auto"` (default), `"ggplot2"`, or `"base"`.
#' @param ... Unused; included for S3 method compatibility.
#'
#' @return A `ggplot` object when using `"ggplot2"`, or `invisible(x)` when
#'   using `"base"`.
#'
#' @export
plot.tremor_test <- function(x, type = c("auto", "fragility", "lipschitz"),
                             engine = c("auto", "ggplot2", "base"), ...) {
  type <- match.arg(type)
  eng <- .resolve_plot_engine(match.arg(engine))
  subtask <- x$params$subtask
  if (type == "auto") type <- if (subtask == "reg") "lipschitz" else "fragility"
  if (type == "lipschitz" && subtask == "class") {
    stop(
      "type = 'lipschitz' is not available for hard-class tasks.",
      call. = FALSE
    )
  }

  obs <- data.table::copy(x$obs)
  sub_txt <- sprintf(
    "%s (sigma = %g, n = %d, B = %d)",
    .pretty_label(subtask), x$params$sigma, x$params$n_obs, x$params$n_rep
  )

  if (subtask %in% c("binary_prob", "multiclass_prob") && type == "fragility") {
    zones <- ifelse(
      obs$is_high_conf, "High-Confidence Zone", "Boundary Zone"
    )
    data.table::set(obs, j = "zone", value = zones)
    out <- .plot_scatter(
      obs, x_col = "margin", y_col = "flip_rate",
      x_lab = "Baseline Decision Margin", y_lab = "Empirical Flip Rate",
      title = "Decision margin vs. empirical flip rate", subtitle = sub_txt,
      eng = eng, group_col = "zone", vline = x$params$margin, ylim01 = TRUE
    )
    return(if (eng == "ggplot2") out else invisible(x))
  }

  if (type == "lipschitz") {
    use_pred <- is.numeric(obs$pred0)
    x_col <- if (use_pred) "pred0" else "row_id"
    x_lab <- if (use_pred) "Baseline Prediction" else "Observation Index"
    out <- .plot_scatter(
      obs, x_col = x_col, y_col = "lip_q95",
      x_lab = x_lab, y_lab = "95th-Percentile Local Lipschitz Slope",
      title = "Observation-level local Lipschitz steepness",
      subtitle = sub_txt, eng = eng
    )
    return(if (eng == "ggplot2") out else invisible(x))
  }

  if (subtask == "reg") {
    y_lab <- sprintf("Tolerance Exceedance Rate (tol = %g)", x$params$tol)
    out <- .plot_scatter(
      obs, x_col = "pred0", y_col = "exceed_rate",
      x_lab = "Baseline Prediction", y_lab = y_lab,
      title = "Observation-level relative drift exceedance",
      subtitle = sub_txt, eng = eng, ylim01 = TRUE
    )
  } else {
    out <- .plot_scatter(
      obs, x_col = "row_id", y_col = "flip_rate",
      x_lab = "Observation Index", y_lab = "Empirical Flip Rate",
      title = "Observation-level class flip rate",
      subtitle = sub_txt, eng = eng, ylim01 = TRUE
    )
  }
  if (eng == "ggplot2") out else invisible(x)
}

# ---- Publication Theme, Colorblind-Safe Palette, & Shared Renderers ---------

# Muted, colorblind-safe Okabe-Ito palette (SKILL_ggplot specification).
.tremor_pal <- list(
  blue      = "#0072B2",
  vermilion = "#D55E00",
  teal      = "#009E73",
  sky       = "#56B4E9",
  amber     = "#E69F00"
)

# Render the two-panel Stability + Local Lipschitz curve profile.
.plot_curve_profile <- function(x, crv, eng, sub_txt, x_lab) {
  .data <- NULL
  stab <- crv[crv$metric == "stability", ]
  lip95 <- crv[crv$metric == "lip_q95_mean", ]
  lipmax <- crv[crv$metric == "lip_max_mean", ]

  if (eng == "ggplot2") {
    panel_lvls <- c(
      "Prediction Stability (95% CI)", "Empirical Local Lipschitz Slope"
    )
    dt_stab <- data.table::data.table(
      sigma = stab$sigma, series = "Prediction Stability",
      estimate = stab$estimate, ci_lower = stab$ci_lower,
      ci_upper = stab$ci_upper,
      panel = factor(panel_lvls[1L], levels = panel_lvls)
    )
    dt_all <- data.table::rbindlist(list(
      dt_stab,
      data.table::data.table(
        sigma = lip95$sigma, series = "95th-Percentile Lipschitz",
        estimate = lip95$estimate, ci_lower = NA_real_, ci_upper = NA_real_,
        panel = factor(panel_lvls[2L], levels = panel_lvls)
      ),
      data.table::data.table(
        sigma = lipmax$sigma, series = "Max Lipschitz",
        estimate = lipmax$estimate, ci_lower = NA_real_, ci_upper = NA_real_,
        panel = factor(panel_lvls[2L], levels = panel_lvls)
      )
    ))

    pal <- c(
      "Prediction Stability" = .tremor_pal$blue,
      "95th-Percentile Lipschitz" = .tremor_pal$teal,
      "Max Lipschitz" = .tremor_pal$vermilion
    )
    return(
      ggplot2::ggplot(
        dt_all,
        ggplot2::aes(
          x = .data$sigma, y = .data$estimate,
          color = .data$series, group = .data$series
        )
      ) +
        ggplot2::geom_ribbon(
          data = dt_stab,
          ggplot2::aes(
            x = .data$sigma, ymin = .data$ci_lower, ymax = .data$ci_upper
          ),
          inherit.aes = FALSE, fill = .tremor_pal$sky, alpha = 0.22,
          na.rm = TRUE
        ) +
        ggplot2::geom_line(linewidth = 0.9, na.rm = TRUE) +
        ggplot2::geom_point(size = 2.8, na.rm = TRUE) +
        ggplot2::scale_color_manual(values = pal) +
        ggplot2::facet_wrap(~ panel, ncol = 1L, scales = "free_y") +
        ggplot2::labs(
          title = "Local robustness profile across perturbation intensities",
          subtitle = sub_txt, x = x_lab, y = NULL, color = NULL
        ) +
        .theme_tremor()
    )
  }

  old_par <- graphics::par(mfrow = c(2L, 1L), mar = c(4.1, 4.4, 2.6, 1.5))
  on.exit(graphics::par(old_par), add = TRUE)

  # Pad lower y-limit by 0.03 (clamped >= 0) so confidence ribbon stays visible
  y_lo <- max(0, min(c(stab$ci_lower, stab$estimate), na.rm = TRUE) - 0.03)
  .base_curve_panel(
    stab$sigma, stab$estimate, stab$ci_lower, stab$ci_upper,
    xlab = x_lab, ylab = "Prediction Stability",
    main = sprintf(
      "Prediction stability (%s)", .pretty_label(x$params$subtask)
    ),
    ylim = c(y_lo, 1)
  )

  # Compute finite Lipschitz range with +/- 0.5 padding when constant
  ylim_lip <- range(c(lip95$estimate, lipmax$estimate), finite = TRUE)
  if (!all(is.finite(ylim_lip))) ylim_lip <- c(0, 1)
  if (ylim_lip[1L] == ylim_lip[2L]) ylim_lip <- ylim_lip + c(-0.5, 0.5)

  graphics::plot(
    lipmax$sigma, lipmax$estimate, type = "b", pch = 17, lty = 2, lwd = 2,
    col = .tremor_pal$vermilion, ylim = ylim_lip, xlab = x_lab,
    ylab = "Local Lipschitz Slope", main = "Empirical local Lipschitz profile"
  )
  graphics::lines(
    lip95$sigma, lip95$estimate,
    type = "b", pch = 19, lty = 1, lwd = 2.2, col = .tremor_pal$blue
  )
  # Place legend away from the higher endpoint of the Max Lipschitz curve
  n_pts <- length(lipmax$estimate)
  leg_pos <- if (lipmax$estimate[1L] > lipmax$estimate[n_pts]) {
    "topright"
  } else {
    "topleft"
  }
  graphics::legend(
    leg_pos, legend = c("95th-Percentile Lipschitz", "Max Lipschitz"),
    col = c(.tremor_pal$blue, .tremor_pal$vermilion),
    lty = c(1, 2), pch = c(19, 17), bty = "n", cex = 0.9
  )
  invisible(x)
}

# Translate internal snake_case metric/subtask keys into publication labels.
.pretty_label <- function(key) {
  map <- c(
    stability       = "Prediction Stability",
    flip_rate       = "Flip Rate",
    hc_flip_rate    = "High-Confidence Flip Rate",
    mw_fragility    = "Margin-Weighted Fragility",
    prob_shift      = "Mean Probability Shift",
    exceed_rate     = "Tolerance Exceedance Rate",
    rel_drift       = "Mean Relative Drift",
    abs_drift       = "Mean Absolute Drift",
    lip_q95_mean    = "95th-Percentile Local Lipschitz",
    lip_max_mean    = "Max Local Lipschitz",
    binary_prob     = "Binary classification",
    multiclass_prob = "Multiclass classification",
    class           = "Hard-label classification",
    reg             = "Regression"
  )
  idx <- data.table::chmatch(key, names(map))
  if (!is.na(idx)) return(unname(map[idx]))
  words <- strsplit(gsub("[._]+", " ", key), " +")[[1L]]
  titled <- paste0(
    toupper(substr(words, 1L, 1L)),
    substr(words, 2L, nchar(words))
  )
  paste(titled, collapse = " ")
}

# Publication ggplot2 theme (14pt base, 3-tier font hierarchy, white canvas).
.theme_tremor <- function(base_size = 14) {
  ggplot2::theme_minimal(base_size = base_size) +
    ggplot2::theme(
      plot.title.position = "plot",
      plot.title = ggplot2::element_text(size = 16, face = "bold", hjust = 0),
      plot.subtitle = ggplot2::element_text(
        size = 12, color = "grey30", hjust = 0
      ),
      axis.title = ggplot2::element_text(size = 13),
      axis.text = ggplot2::element_text(size = 11, color = "grey20"),
      legend.title = ggplot2::element_text(size = 12),
      legend.text = ggplot2::element_text(size = 11),
      strip.text = ggplot2::element_text(size = 12, face = "bold"),
      panel.background = ggplot2::element_rect(fill = "white", color = NA),
      plot.background = ggplot2::element_rect(fill = "white", color = NA),
      panel.grid.major = ggplot2::element_line(
        color = "grey90", linewidth = 0.3
      ),
      panel.grid.minor = ggplot2::element_blank(),
      axis.line = ggplot2::element_line(color = "grey30", linewidth = 0.4),
      axis.ticks = ggplot2::element_line(color = "grey30", linewidth = 0.3),
      legend.position = "top",
      legend.background = ggplot2::element_rect(fill = "white", color = NA),
      legend.key = ggplot2::element_rect(fill = "white", color = NA),
      plot.margin = ggplot2::margin(10, 12, 10, 10)
    )
}

# Shared observation-level scatter renderer with density-adaptive point sizing.
.plot_scatter <- function(dt, x_col, y_col, x_lab, y_lab, title, subtitle, eng,
                          group_col = NULL, vline = NULL, ylim01 = FALSE) {
  .data <- NULL
  # Reduce point diameter and opacity above n = 250 to curb overplotting
  dense <- nrow(dt) > 250L
  pt_size <- if (dense) 1.8 else 2.7
  pt_alpha <- if (dense) 0.6 else 0.8

  if (eng == "ggplot2") {
    mapping <- if (is.null(group_col)) {
      ggplot2::aes(x = .data[[x_col]], y = .data[[y_col]])
    } else {
      ggplot2::aes(
        x = .data[[x_col]], y = .data[[y_col]], color = .data[[group_col]]
      )
    }
    p <- ggplot2::ggplot(dt, mapping)
    if (!is.null(vline)) {
      p <- p + ggplot2::geom_vline(
        xintercept = vline, linetype = "dashed",
        color = "grey45", linewidth = 0.6
      )
    }
    if (is.null(group_col)) {
      p <- p + ggplot2::geom_point(
        color = .tremor_pal$blue, size = pt_size, alpha = pt_alpha,
        na.rm = TRUE
      )
    } else {
      zone_pal <- c(
        "Boundary Zone" = .tremor_pal$blue,
        "High-Confidence Zone" = .tremor_pal$vermilion
      )
      p <- p +
        ggplot2::geom_point(size = pt_size, alpha = pt_alpha, na.rm = TRUE) +
        ggplot2::scale_color_manual(values = zone_pal)
    }
    if (ylim01) p <- p + ggplot2::coord_cartesian(ylim = c(0, 1))
    return(
      p +
        ggplot2::labs(
          title = title, subtitle = subtitle,
          x = x_lab, y = y_lab, color = NULL
        ) +
        .theme_tremor()
    )
  }

  cols <- if (is.null(group_col)) {
    grDevices::adjustcolor(.tremor_pal$blue, alpha.f = pt_alpha)
  } else {
    ifelse(
      dt[[group_col]] == "High-Confidence Zone",
      grDevices::adjustcolor(.tremor_pal$vermilion, alpha.f = pt_alpha),
      grDevices::adjustcolor(.tremor_pal$blue, alpha.f = pt_alpha)
    )
  }
  graphics::plot(
    dt[[x_col]], dt[[y_col]], pch = 19, col = cols,
    ylim = if (ylim01) c(0, 1) else NULL,
    xlab = x_lab, ylab = y_lab, main = title
  )
  if (!is.null(vline)) {
    graphics::abline(v = vline, lty = 2, lwd = 1.4, col = "grey45")
  }
  NULL
}

# Select ggplot2 or base graphics backend based on availability and preference.
.resolve_plot_engine <- function(engine) {
  has_gg <- requireNamespace("ggplot2", quietly = TRUE)
  has_base <- requireNamespace("graphics", quietly = TRUE) &&
    requireNamespace("grDevices", quietly = TRUE)
  if (engine == "ggplot2") {
    if (!has_gg) {
      stop(
        "Package 'ggplot2' is not installed; install it or use 'base'.",
        call. = FALSE
      )
    }
    return("ggplot2")
  }
  if (engine == "base") {
    if (!has_base) {
      stop("Base 'graphics' / 'grDevices' packages are unavailable.",
           call. = FALSE)
    }
    return("base")
  }
  if (has_gg) return("ggplot2")
  if (has_base) return("base")
  stop(
    "Neither 'ggplot2' nor base 'graphics' is available for plotting.",
    call. = FALSE
  )
}

# Draw a single base-R curve panel with an optional polygon confidence band.
.base_curve_panel <- function(sig, est, lo = NULL, hi = NULL, xlab, ylab, main,
                              ylim = NULL) {
  if (is.null(ylim)) {
    ylim <- range(c(est, lo, hi), finite = TRUE)
    if (!all(is.finite(ylim))) ylim <- c(0, 1)
    if (ylim[1L] == ylim[2L]) ylim <- ylim + c(-0.05, 0.05)
  }
  graphics::plot(
    sig, est, type = "n", ylim = ylim, xlab = xlab, ylab = ylab, main = main
  )
  has_band <- !is.null(lo) && !is.null(hi) &&
    all(is.finite(lo)) && all(is.finite(hi))
  if (has_band) {
    graphics::polygon(
      x = c(sig, rev(sig)), y = c(lo, rev(hi)),
      col = grDevices::adjustcolor(.tremor_pal$sky, alpha.f = 0.25),
      border = NA
    )
  }
  graphics::lines(
    sig, est, type = "b", pch = 19, lwd = 2.2, col = .tremor_pal$blue
  )
}
