#' @keywords internal
"_PACKAGE"

.datatable.aware <- TRUE # nolint: object_name_linter.

## usethis namespace: start
#' @importFrom Rcpp sourceCpp
#' @importFrom data.table data.table setDT is.data.table set setDF
#' @importFrom data.table setorderv setcolorder setnames rbindlist dcast
#' @importFrom data.table chmatch copy
#' @useDynLib tremor, .registration = TRUE
## usethis namespace: end
NULL
