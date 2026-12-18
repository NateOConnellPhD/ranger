# rangerfast 0.18.0.9007
* Faster growing on small samples and for regression, results unchanged. (1) Trees draw their random numbers from `RandomEngine`, which returns the values of `std::mt19937_64` for the same seed but sets and transforms a word of its state only when a value needs it; `std::mt19937_64` set all 312 words twice (once by default, once for the tree's seed) and transformed all 312 before a tree's first draw, more work than the draws of a tree on a few dozen samples. (2) With `num.threads = 1` the trees are grown in the calling thread instead of in one new thread per forest; user interrupts are still checked every 100 ms and progress is still reported. (3) The node vectors of a tree have room for up to 512 nodes from the start instead of doubling as nodes are added. (4) The outcome column is looked up once per forest instead of on every split search, which asked R for the matrix's dimensions each time (about a fifth of the time of a regression forest). The forests are identical to those of the previous version and of ranger 0.18.0; the tests compare `RandomEngine` with `std::mt19937_64` on the machine they run on.

# rangerfast 0.18.0.9006
* New `ranger_folds()`: the held-out predictions of the forests grown without each fold, in one call. The forests and predictions are those of `ranger()` and `predict()` called fold by fold, to the last bit; the arguments of the C++ call are worked out once, and the forests are grown and used in C++ without being written to R. It returns `NULL` where the separate calls have to be made

# rangerfast 0.18.0.9005
* Forests are the same as ranger's on Apple Silicon too: the code rounds a*b + c in two steps there, as on x86, instead of the fused multiply-add clang uses by default (which changed some extratrees, hellinger, maxstat, poisson and class-weighted forests)

# rangerfast 0.18.0.9004
* The package is named rangerfast, so it installs beside ranger instead of over it. Its forests are still objects of class `ranger`. `Config/rangerfast/reproduces` in DESCRIPTION gives the ranger version whose forests it grows (0.18.0).

# ranger 0.18.0.9003
* Faster growing, results unchanged: classification and probability trees hold bootstrap duplicates as counts; nodes that stop by size or depth skip their candidate draw (the random stream is advanced past it); one sort per column when the data are sorted

# ranger 0.18.0.9002
* Faster predict() with identical results: response predictions of regression and probability forests on dense data without missing values and with ordered splits are computed straight from the forest object, without converting it to C++ trees first

# ranger 0.18.0.9001
* Faster tree growing with identical results: the same forests, predictions and variable importance as ranger 0.18.0 from the same seed
* Split search touches only the bins that hold the node's samples, and uses that search for small nodes too (except SNP data and very large data)
* Hot loops read the data columns directly; no per-node allocations in the split search and candidate draw
* The main thread is woken once per worker thread instead of once per tree (or per sample when aggregating predictions)
* The forest is written to R straight from the trees; the placeholder sparse matrix is built once per session


# ranger 0.18.0
* New CRAN version

# ranger 0.17.2
* Fix compilation with C++20

# ranger 0.17.1
* Fix bug where missing value handling lead to negative impurity importance values
* Slightly change the missing value algorithm (see docs)

# ranger 0.17.0
* New CRAN version

# ranger 0.16.4
* Add handling of missing values for classification and regression

# ranger 0.16.3
* Fix a bug for always.split.variables (for some settings)

# ranger 0.16.2
* Add Poisson splitting rule for regression trees

# ranger 0.16.1
* Set num.threads=2 as default; respect environment variables and options
* Add hierarchical shrinkage
* Allow vector min.node.size and min.bucket for class-specific limits

# ranger 0.16.0
* New CRAN version

# ranger 0.15.4
* Add node.stats option to save node statistics of all nodes
* Add time.interest option to restrict unique survival times (faster and saves memory)

# ranger 0.15.3
* Fix min bucket option in C++ version

# ranger 0.15.2
* Fix memory error for always.split.variables in certain settings

# ranger 0.15.1
* Fix quantile regression for factor variables in "order" mode

# ranger 0.15.0
* New CRAN version

# ranger 0.14.2
* Switch to C++14 standard
* Add min.bucket parameter to restrict terminal node size
* Fix a bug with always.split.variables selecting the wrong variables

# ranger 0.14.1
* URL fix for CRAN

# ranger 0.14.0
* New CRAN version

# ranger 0.13.5
* Fix weight calculation in case-specific RF (csrf())
* Add as.data.frame() method for predictions

# ranger 0.13.4
* Allow split.select.weights and always.split.variables together

# ranger 0.13.3
* Faster permutation variable importance for high dimensional data (thanks to Roman Hornung)

# ranger 0.13.2
* Add deforest() function to remove trees from ensemble
* Fix cross compiling for Windows

# ranger 0.13.1
* Fix https URLs

# ranger 0.13.0
* New CRAN version

# ranger 0.12.4
* Bug fixes

# ranger 0.12.3
* Add ... argument to ranger()
* Bug fixes

# ranger 0.12.2
* Bug fixes

# ranger 0.12.1
* Bug fixes

# ranger 0.12.0
* New CRAN version

# ranger 0.11.8
* Add regularization
* Faster computation (in some cases)

# ranger 0.11.7
* Add local variable importance 

# ranger 0.11.6
* Add "hellinger" splitrule for binary classification

# ranger 0.11.5
* Add x/y interface
* Internal changes (seed differences possible, prediction incompatible with older versions)

# ranger 0.11.4
* Add "beta" splitrule for bounded outcomes

# ranger 0.11.3
* Accept user-specified function in quantile prediction

# ranger 0.11.2
* Bug fixes

# ranger 0.11.1
* Bug fixes

# ranger 0.11.0
* New CRAN version

# ranger 0.10.6
* Internal changes (slightly improved computation speed)
* Warning: Possible seed differences compared to older versions
* Bug fixes

# ranger 0.10.5
* Add support of splitting weights for corrected impurity importance 
* Bug fixes

# ranger 0.10.4
* Add inbag argument for manual selection of observations in trees

# ranger 0.10.3
* Bug fixes

# ranger 0.10.2
* Add max.depth parameter to limit tree depth

# ranger 0.10.1
* Bug fixes

# ranger 0.10.0
* New CRAN version

# ranger 0.9.12
* Remove GenABEL from suggested packages (removed from CRAN). GenABEL data is still supported

# ranger 0.9.11
* Improve memory management (internal changes)

# ranger 0.9.10
* Add impurity importance for the maxstat splitting rule
* Bug fixes

# ranger 0.9.9
* Add 'order' mode for unordered factors for GenABEL SNP data (binary classification and regression)

# ranger 0.9.8
* Bug fixes

# ranger 0.9.7
* Change license of C++ core to MIT (R package is still GPL3)

# ranger 0.9.6
* Better 'order' mode for unordered factors for multiclass and survival

# ranger 0.9.5
* Bug fixes

# ranger 0.9.4
* Add class-weighted Gini splitting

# ranger 0.9.3
* Bug fixes

# ranger 0.9.2
* Add fixed proportion sampling

# ranger 0.9.1
* Bug fixes

# ranger 0.9.0
* New CRAN version

# ranger 0.8.5
* Faster aggregation of predictions
* Fix memory issues on Windows 7
* Add treeInfo() function to extract human readable tree structure

# ranger 0.8.4
* Add quantile prediction as in quantile regression forests

# ranger 0.8.3
* Add standard error estimation with the infinitesimal jackknife (now the default)

# ranger 0.8.2
* Add bias-corrected impurity importance (actual impurity reduction, AIR)
* Add impurity importance for survival forests

# ranger 0.8.1
* Bug fixes

# ranger 0.8.0
* New CRAN version

# ranger 0.7.2
* Handle sparse data of class Matrix::dgCMatrix
* Add prediction of standard errors to predict()

# ranger 0.7.1
* Allow devtools::install_github() without subdir and on Windows
* Bug fixes

# ranger 0.7.0
* New CRAN version

# ranger 0.6.7
* Improvements in holdoutRF and importance p-value estimation

# ranger 0.6.6
* Split at mid-point between candidate values

# ranger 0.6.5
* Better formula interface: Support interactions terms and faster computation

# ranger 0.6.4
* Add randomized splitting (extraTrees)

# ranger 0.6.3
* Bug fixes

# ranger 0.6.2
* Drop unused factor levels in outcome before growing
* Add predict.all for probability and survival prediction

# ranger 0.6.1
* Bug fixes

# ranger 0.6.0
* New CRAN version

# ranger 0.5.6
* Faster version of getTerminalNodeIDs(), included in predict()

# ranger 0.5.5
* Handle new factor levels in 'order' mode
* Bug fixes

# ranger 0.5.4
* Set write.forest=TRUE by default
* Add num.trees option to predict()
* Bug fixes

# ranger 0.5.3
* Bug fixes

# ranger 0.5.2
* Use unadjusted p-value for 2 categories in maxstat splitting

# ranger 0.5.1
* Bug fixes

# ranger 0.5.0
* New CRAN version

# ranger 0.4.7
* Add splitting by maximally selected rank statistics for regression forests

# ranger 0.4.6
* Bug fixes

# ranger 0.4.5
* Use faster method for unordered factor splitting

# ranger 0.4.4
* Add p-values for variable importance
* Bug fixes

# ranger 0.4.3
* Add splitting by maximally selected rank statistics for survival forests
* Bug fixes

# ranger 0.4.2
* Add Windows multithreading support for new toolchain

# ranger 0.4.1
* Runtime improvement for regression forests on classification data

# ranger 0.4.0
* New CRAN version. New CRAN versions will be 0.x.0, development versions 0.x.y

# ranger 0.3.9
* Reduce memory usage of savest forest objects (changed child.nodeIDs interface)

# ranger 0.3.8
* Remove tuning functions, please use mlr or caret

# ranger 0.3.7
* Fix bug with alternative interface and prediction
* Small fixes

# ranger 0.3.6
* Add keep.inbag option to track in-bag counts
* Add option sample.fraction for fraction of sampled observations

# ranger 0.3.5
* Add tree-wise split.select.weights

# ranger 0.3.4
* Add predict.all option in predict() to get individual predictions for each tree for classification and regression
* Small changes in documentation

# ranger 0.3.3
* Add case-specific random forests

# ranger 0.3.2
* Add case weights (weighted bootstrapping or subsampling)

# ranger 0.3.1
* Catch error of outdated gcc not supporting C++11 completely

# ranger 0.3.0
* Allow the user to interrupt computation from R
* Transpose classification.table and rename to confusion.matrix
* Respect R seed for prediction
* Memory improvements for variable importance computation
* Fix bug: Probability prediction for single observations
* Fix bug: Results not identical when using alternative interface

# ranger 0.2.7 
* Small fixes for Solaris compiler

# ranger 0.2.6 
* Add C-index splitting
* Fix NA SNP handling

# ranger 0.2.5 
* Fix matrix and gwaa alternative survival interface
* Version submitted to JSS

# ranger 0.2.4 
* Small changes in documentation

# ranger 0.2.3 
* Preallocate memory for splitting

# ranger 0.2.2 
* Remove recursive splitting

# ranger 0.2.1 
* Allow matrix as input data in R version

# ranger 0.2.0 
* Fix prediction of classification forests in R

# ranger 0.1.9 
* Speedup growing for continuous covariates
* Add memory save option to save memory for very large datasets (but slower)
* Remove memory mode option from R version since no performance gain

# ranger 0.1.8 
* Fix problems when using Rcpp <0.11.4

# ranger 0.1.7 
* Add option to split on unordered categorical covariates

# ranger 0.1.6 
* Optimize memory management for very large survival forests

# ranger  0.1.5 
* Set required Rcpp version to 0.11.2
* Fix large $call objects when using BatchJobs
* Add details and example on GenABEL usage to documentation
* Minor changes to documentation

# ranger 0.1.4 
* Speedup for survival forests with continuous covariates
* R version: Generate seed from R. It is no longer necessary to set the
  seed argument in ranger calls.

# ranger 0.1.3 
* Windows support for R version (without multithreading)

# ranger 0.1.2 
* Speedup growing of regression and probability prediction forests
* Prediction forests are now handled like regression forests: MSE used for
	prediction error and permutation importance
* Fixed name conflict with randomForest package for "importance"
* Fixed a bug: prediction function is now working for probability
	prediction forests
* Slot "predictions" for probability forests now contains class probabilities
* importance function is now working even if randomForest package is
	loaded after ranger
* Fixed a bug: Split selection weights are now working as expected
* Small changes in documentation
