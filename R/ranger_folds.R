# -------------------------------------------------------------------------------
#   This file is part of rangerfast, a fork of Ranger.
#
# Ranger is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# Ranger is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with Ranger. If not, see <http://www.gnu.org/licenses/>.
# -------------------------------------------------------------------------------

## Set while ranger_folds() asks ranger() for the arguments of its C++ call
folds_state <- new.env(parent = emptyenv())
folds_state$prepare <- FALSE

##' Held-out predictions of forests grown without each fold
##'
##' For each fold, grows the forest that \code{ranger(..., x = x[-fold, ], y = y[-fold], seed = seed)} grows and
##' predicts the fold's rows with it, as \code{predict()} does. The forests and the predictions are the same, to
##' the last bit, as those of the separate calls. The forests are grown and used in C++ and are not returned. One
##' call replaces a call of \code{ranger()} and one of \code{predict()} for each fold.
##'
##' The arguments of the C++ call are worked out once, by \code{ranger()} itself, and reused for every fold with
##' the fold's rows left out. That is only done where those arguments do not depend on which rows are left out:
##' regression and probability forests from a numeric matrix \code{x} without missing values and a numeric or
##' factor \code{y}, with no case weights, class weights, \code{inbag}, \code{holdout}, importance, quantile
##' regression, regularization or class-wise \code{sample.fraction}, and where every training set has every class.
##' In any other case, and when \code{ranger()} would warn or fail, the function returns \code{NULL} and the
##' caller makes the separate calls.
##'
##' @title Held-out predictions over folds
##' @param ... Arguments of \code{\link{ranger}} other than \code{formula}, \code{data}, \code{x}, \code{y}, \code{seed} and \code{num.threads}.
##' @param x Numeric matrix of predictors with column names.
##' @param y Response: a numeric vector (regression) or a factor (with \code{probability = TRUE}).
##' @param folds Integer vector, one entry per row of \code{x}: the fold a row is held out in. Rows with fold 0 are in every training set and are never held out.
##' @param seed Seed every forest is grown from.
##' @param num.threads Number of threads, as in \code{\link{ranger}}.
##' @param oob.error Compute the out-of-bag error of each forest, as in \code{\link{ranger}}. It is not returned.
##' @return For a regression forest a numeric vector with each row's held-out prediction; for a probability forest a matrix with a column per class, named by the levels of \code{y}. Rows with fold 0 are \code{NA}. \code{NULL} when the separate calls have to be made (see Details).
##' @examples
##' x <- as.matrix(iris[, 1:3])
##' folds <- rep(1:5, length.out = nrow(x))
##' p <- ranger_folds(num.trees = 50, x = x, y = iris$Petal.Width, folds = folds, seed = 1)
##' ## the same as
##' k <- folds == 1
##' rf <- ranger(num.trees = 50, x = x[!k, ], y = iris$Petal.Width[!k], seed = 1)
##' all.equal(p[k], predict(rf, x[k, ])$predictions)
##' @seealso \code{\link{ranger}}, \code{\link{predict.ranger}}
##' @export
ranger_folds <- function(..., x, y, folds, seed, num.threads = NULL, oob.error = FALSE) {
  if (!is.matrix(x) || !is.double(x) || is.null(colnames(x)) || anyNA(x)) return(NULL)
  n <- nrow(x)
  if (!(is.factor(y) || (is.numeric(y) && is.null(dim(y)))) || length(y) != n || anyNA(y)) return(NULL)
  if (!is.numeric(folds) || length(folds) != n || anyNA(folds)) return(NULL)
  if (missing(seed) || !is.numeric(seed) || length(seed) != 1L || is.na(seed)) return(NULL)
  dots <- list(...)
  if (length(dots) && (is.null(names(dots)) || any(names(dots) == ""))) return(NULL)
  if (any(c("formula", "data", "dependent.variable.name", "status.variable.name", "class.weights") %in% names(dots))) return(NULL)

  ## The arguments of the C++ call, from ranger() itself on all rows. A warning there would be given at every fold.
  folds_state$prepare <- TRUE
  on.exit(folds_state$prepare <- FALSE, add = TRUE)
  prep <- tryCatch(withCallingHandlers(ranger(..., x = x, y = y, seed = seed, num.threads = num.threads, oob.error = oob.error),
                                       warning = function(w) stop("warning")),
                   error = function(e) NULL)
  folds_state$prepare <- FALSE
  if (!inherits(prep, "rangerfast_prepared") || !prep$plain || !isTRUE(prep$write.forest)) return(NULL)
  treetype <- prep$treetype
  if (treetype != 3 && treetype != 9) return(NULL)
  lev <- prep$levels
  if (treetype == 9 && is.null(lev)) return(NULL)
  if (treetype == 3 && !is.null(lev)) return(NULL)

  ## a class missing from a training set: ranger() warns there, and that forest has fewer classes
  if (treetype == 9) {
    nlev <- length(lev)
    yi <- as.integer(y)
    tab <- tabulate(yi, nlev)
    for (k in unique(folds[folds > 0])) {
      if (any(tab - tabulate(yi[folds == k], nlev) == 0L)) return(NULL)
    }
  } else {
    nlev <- 0L
  }
  if (any(folds != as.integer(folds))) return(NULL)

  ## every fold's forest and its predictions of the fold's rows, in C++
  res <- do.call(rangerCppFolds, c(prep$args, list(as.integer(folds), nlev)))
  if (length(res) == 0) return(NULL)
  out <- res$predictions
  if (treetype == 9) colnames(out) <- lev
  out
}
