## Tests for the random number engine of the trees and for growing in the calling thread

library(rangerfast)
context("ranger_engine")

test_that("the trees' engine returns the values of std::mt19937_64", {
  expect_true(rangerfast:::randomEngineMatchesStd(20000L))
})

test_that("forests grown in the calling thread equal forests grown in threads", {
  ## Importance is summed thread by thread, so it agrees across numbers of threads only up to rounding (in ranger too)
  same <- function(f1, f2) {
    expect_equal(f1$variable.importance, f2$variable.importance)
    f1$call <- f2$call <- NULL
    f1$num.threads <- f2$num.threads <- NULL
    f1$variable.importance <- f2$variable.importance <- NULL
    expect_identical(unclass(f1), unclass(f2))
  }
  set.seed(1)
  n <- 60
  x <- matrix(rnorm(n * 6), n, 6, dimnames = list(NULL, paste0("x", 1:6)))
  y <- x[, 1] + rnorm(n)
  yb <- factor(rbinom(n, 1, plogis(x[, 1])))
  for (seed in 1:3) {
    same(ranger(x = x, y = y, num.trees = 30, seed = seed, num.threads = 1),
         ranger(x = x, y = y, num.trees = 30, seed = seed, num.threads = 2))
    same(ranger(x = x, y = yb, probability = TRUE, num.trees = 30, seed = seed, num.threads = 1),
         ranger(x = x, y = yb, probability = TRUE, num.trees = 30, seed = seed, num.threads = 3))
    same(ranger(x = x, y = yb, num.trees = 30, seed = seed, importance = "impurity", num.threads = 1),
         ranger(x = x, y = yb, num.trees = 30, seed = seed, importance = "impurity", num.threads = 2))
    same(ranger(x = x, y = y, num.trees = 30, seed = seed, importance = "permutation", keep.inbag = TRUE, num.threads = 1),
         ranger(x = x, y = y, num.trees = 30, seed = seed, importance = "permutation", keep.inbag = TRUE, num.threads = 2))
  }
})

test_that("a tree with more nodes than the reserved room is grown as before", {
  set.seed(2)
  n <- 3000
  x <- matrix(rnorm(n * 3), n, 3, dimnames = list(NULL, paste0("x", 1:3)))
  y <- x[, 1] + rnorm(n)
  f <- ranger(x = x, y = y, num.trees = 3, min.node.size = 1, seed = 5, num.threads = 1)
  expect_gt(min(lengths(f$forest$split.varIDs)), 512)
  g <- ranger(x = x, y = y, num.trees = 3, min.node.size = 1, seed = 5, num.threads = 2)
  expect_identical(f$forest$split.values, g$forest$split.values)
  expect_identical(f$predictions, g$predictions)
})
