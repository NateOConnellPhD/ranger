library(rangerfast)
context("ranger_folds")

## The separate calls ranger_folds() replaces
fold_by_fold <- function(args, x, y, folds, seed) {
  out <- if (is.factor(y)) matrix(NA_real_, nrow(x), nlevels(y), dimnames = list(NULL, levels(y))) else rep(NA_real_, nrow(x))
  for (k in sort(unique(folds[folds > 0]))) {
    te <- which(folds == k)
    tr <- which(folds != k)
    rf <- do.call(ranger, c(args, list(x = x[tr, , drop = FALSE], y = y[tr], seed = seed, num.threads = 1, oob.error = FALSE)))
    p <- predict(rf, data = x[te, , drop = FALSE], num.threads = 1)$predictions
    if (is.factor(y)) out[te, colnames(p)] <- p else out[te] <- p
  }
  out
}

set.seed(42)
n <- 90
x <- matrix(rnorm(n * 6), n, 6, dimnames = list(NULL, paste0("x", 1:6)))
y_reg <- x[, 1] - x[, 2] + rnorm(n)
y_bin <- factor(ifelse(runif(n) < plogis(x[, 1]), "yes", "no"), levels = c("no", "yes"))
y_tri <- factor(c("a", "b", "c")[1 + (x[, 1] + rnorm(n) > -0.5) + (x[, 2] + rnorm(n) > 0.5)], levels = c("a", "b", "c"))
folds <- sample(rep(1:5, length.out = n))

test_that("regression predictions are those of the separate calls, bit for bit", {
  for (args in list(list(num.trees = 30), list(num.trees = 30, min.node.size = 5, mtry = 2), list(num.trees = 30, max.depth = 3),
                    list(num.trees = 30, replace = FALSE, sample.fraction = 0.7), list(num.trees = 30, splitrule = "extratrees"),
                    list(num.trees = 30, splitrule = "maxstat"))) {
    for (seed in c(1, 2026)) {
      expect_identical(do.call(ranger_folds, c(args, list(x = x, y = y_reg, folds = folds, seed = seed, num.threads = 1))),
                       fold_by_fold(args, x, y_reg, folds, seed))
    }
  }
})

test_that("probability predictions are those of the separate calls, bit for bit", {
  for (y in list(y_bin, y_tri)) {
    for (args in list(list(num.trees = 30, probability = TRUE), list(num.trees = 30, probability = TRUE, min.node.size = 5),
                      list(num.trees = 30, probability = TRUE, splitrule = "extratrees", num.random.splits = 2),
                      list(num.trees = 30, probability = TRUE, min.bucket = 3))) {
      expect_identical(do.call(ranger_folds, c(args, list(x = x, y = y, folds = folds, seed = 7, num.threads = 1))),
                       fold_by_fold(args, x, y, folds, 7))
    }
  }
})

test_that("the number of threads does not change the predictions", {
  expect_identical(ranger_folds(num.trees = 30, x = x, y = y_reg, folds = folds, seed = 3, num.threads = 2),
                   ranger_folds(num.trees = 30, x = x, y = y_reg, folds = folds, seed = 3, num.threads = 1))
})

test_that("rows with fold 0 are trained on and not predicted", {
  f0 <- folds
  f0[c(3, 17, 40)] <- 0L
  p <- ranger_folds(num.trees = 30, x = x, y = y_reg, folds = f0, seed = 5, num.threads = 1)
  expect_identical(p, fold_by_fold(list(num.trees = 30), x, y_reg, f0, 5))
  expect_true(all(is.na(p[c(3, 17, 40)])))
  expect_false(anyNA(p[-c(3, 17, 40)]))
})

test_that("NULL is returned where the separate calls have to be made", {
  expect_null(ranger_folds(num.trees = 10, x = x, y = y_bin, folds = folds, seed = 1))                                   # classification
  expect_null(ranger_folds(num.trees = 10, case.weights = runif(n), x = x, y = y_reg, folds = folds, seed = 1))
  expect_null(ranger_folds(num.trees = 10, probability = TRUE, class.weights = c(1, 2), x = x, y = y_bin, folds = folds, seed = 1))
  expect_null(ranger_folds(num.trees = 10, importance = "impurity", x = x, y = y_reg, folds = folds, seed = 1))
  expect_null(ranger_folds(num.trees = 10, x = as.data.frame(x), y = y_reg, folds = folds, seed = 1))
  x_na <- x
  x_na[1, 1] <- NA
  expect_null(ranger_folds(num.trees = 10, x = x_na, y = y_reg, folds = folds, seed = 1))
  expect_null(ranger_folds(num.trees = 10, num.random.splits = 3, x = x, y = y_reg, folds = folds, seed = 1))             # ranger() warns
  expect_null(ranger_folds(num.trees = 10, write.forest = FALSE, x = x, y = y_reg, folds = folds, seed = 1))
  expect_null(ranger_folds(num.trees = 10, x = x, y = y_reg, folds = folds))                                               # no seed
  y_one <- y_bin
  y_one[] <- "no"
  y_one[which(folds == 2)[1:2]] <- "yes"
  expect_null(ranger_folds(num.trees = 10, probability = TRUE, x = x, y = y_one, folds = folds, seed = 1))               # a training set without "yes"
})

test_that("ranger() is unchanged after ranger_folds()", {
  a <- ranger(num.trees = 10, x = x, y = y_reg, seed = 9, num.threads = 1)
  invisible(ranger_folds(num.trees = 10, x = x, y = y_reg, folds = folds, seed = 9))
  invisible(ranger_folds(num.trees = 10, importance = "impurity", x = x, y = y_reg, folds = folds, seed = 9))
  b <- ranger(num.trees = 10, x = x, y = y_reg, seed = 9, num.threads = 1)
  a$call <- b$call <- NULL
  expect_identical(a, b)
})
