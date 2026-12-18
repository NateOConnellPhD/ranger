/*-------------------------------------------------------------------------------
 This file is part of Ranger.

 Ranger is free software: you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation, either version 3 of the License, or
 (at your option) any later version.

 Ranger is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 GNU General Public License for more details.

 You should have received a copy of the GNU General Public License
 along with Ranger. If not, see <http://www.gnu.org/licenses/>.

 Written by:

 Marvin N. Wright
 Institut für Medizinische Biometrie und Statistik
 Universität zu Lübeck
 Ratzeburger Allee 160
 23562 Lübeck

 http://www.imbs-luebeck.de
 #-------------------------------------------------------------------------------*/

#include "no_fma.h"
#include <RcppEigen.h>
#include <vector>
#include <sstream>
#include <memory>
#include <utility>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <chrono>

#include "globals.h"
#include "Forest.h"
#include "ForestClassification.h"
#include "ForestRegression.h"
#include "ForestSurvival.h"
#include "ForestProbability.h"
#include "TreeProbability.h"
#include "Data.h"
#include "DataChar.h"
#include "DataRcpp.h"
#include "DataFloat.h"
#include "DataSparse.h"
#include "utility.h"

using namespace ranger;

// The forest's per-tree vectors written straight into R lists. These are the same R objects Rcpp::wrap makes from the
// nested copies the Forest getters return (lists of numeric vectors, size_t values cast to double), without building
// those copies first.
// Response predictions of a regression or probability forest computed straight from the R forest object: the same
// traversal and the same sums in the same order as Forest::predict (each sample's tree values added in tree order, then
// divided by the number of trees), without converting the forest into C++ trees first. Taken for dense data without
// missing values when every variable is ordered and the forest object is well formed; otherwise this returns false and
// the usual path runs. Fills result as the usual path does, except that probability predictions come back as a
// samples x classes matrix rather than a list of rows (predict.ranger.forest turns the list into that same matrix).
static bool predictDirect(uint treetype, Rcpp::NumericMatrix& input_x, const std::vector<std::string>& variable_names,
    uint num_trees, uint num_threads, bool prediction_mode, Rcpp::List& loaded_forest, Rcpp::RawMatrix& snp_data,
    bool predict_all, uint prediction_type_r, bool use_sparse_data, bool any_na, Rcpp::List& result) {

  if (!prediction_mode || predict_all || prediction_type_r != RESPONSE || use_sparse_data || any_na
      || (treetype != TREE_REGRESSION && treetype != TREE_PROBABILITY)) {
    return false;
  }
  size_t num_samples = input_x.nrow();
  size_t num_cols = input_x.ncol();
  if (num_samples == 0 || num_trees == 0 || variable_names.size() != num_cols || snp_data.nrow() > 1
      || snp_data.ncol() > 1) {
    return false;
  }
  if (!loaded_forest.containsElementNamed("child.nodeIDs") || !loaded_forest.containsElementNamed("split.varIDs")
      || !loaded_forest.containsElementNamed("split.values") || !loaded_forest.containsElementNamed("is.ordered")) {
    return false;
  }
  SEXP is_ordered = loaded_forest["is.ordered"];
  if (TYPEOF(is_ordered) != LGLSXP || (size_t) XLENGTH(is_ordered) != num_cols) {
    return false;
  }
  for (size_t j = 0; j < num_cols; ++j) {
    if (LOGICAL(is_ordered)[j] != TRUE) {
      return false;
    }
  }
  SEXP child_nodeIDs = loaded_forest["child.nodeIDs"];
  SEXP split_varIDs = loaded_forest["split.varIDs"];
  SEXP split_values = loaded_forest["split.values"];
  if (TYPEOF(child_nodeIDs) != VECSXP || TYPEOF(split_varIDs) != VECSXP || TYPEOF(split_values) != VECSXP
      || (size_t) XLENGTH(child_nodeIDs) < num_trees || (size_t) XLENGTH(split_varIDs) < num_trees
      || (size_t) XLENGTH(split_values) < num_trees) {
    return false;
  }

  size_t num_classes = 0;
  SEXP terminal_class_counts = R_NilValue;
  if (treetype == TREE_PROBABILITY) {
    if (!loaded_forest.containsElementNamed("class.values")
        || !loaded_forest.containsElementNamed("terminal.class.counts")) {
      return false;
    }
    num_classes = XLENGTH((SEXP) loaded_forest["class.values"]);
    terminal_class_counts = loaded_forest["terminal.class.counts"];
    if (num_classes == 0 || TYPEOF(terminal_class_counts) != VECSXP
        || (size_t) XLENGTH(terminal_class_counts) < num_trees) {
      return false;
    }
  }

  // Each tree as raw pointers (read without the R API, so worker threads may use them); every node must point inside
  // the tree and split on a column of the data
  struct TreeView {
    const double* left;
    const double* right;
    const double* varID;
    const double* value;
    size_t counts_offset;
  };
  std::vector<TreeView> trees(num_trees);
  std::vector<const double*> count_values;
  std::vector<size_t> count_lengths;
  for (size_t t = 0; t < num_trees; ++t) {
    SEXP children = VECTOR_ELT(child_nodeIDs, t);
    SEXP vars = VECTOR_ELT(split_varIDs, t);
    SEXP values = VECTOR_ELT(split_values, t);
    if (TYPEOF(children) != VECSXP || XLENGTH(children) < 2 || TYPEOF(vars) != REALSXP || TYPEOF(values) != REALSXP) {
      return false;
    }
    SEXP left = VECTOR_ELT(children, 0);
    SEXP right = VECTOR_ELT(children, 1);
    size_t num_nodes = XLENGTH(values);
    if (TYPEOF(left) != REALSXP || TYPEOF(right) != REALSXP || num_nodes == 0 || (size_t) XLENGTH(left) != num_nodes
        || (size_t) XLENGTH(right) != num_nodes || (size_t) XLENGTH(vars) != num_nodes) {
      return false;
    }
    const double* l = REAL(left);
    const double* r = REAL(right);
    const double* v = REAL(vars);
    for (size_t node = 0; node < num_nodes; ++node) {
      if (!(l[node] >= 0 && l[node] < num_nodes && r[node] >= 0 && r[node] < num_nodes)) {
        return false;
      }
      if ((l[node] != 0 || r[node] != 0) && !(v[node] >= 0 && v[node] < num_cols)) {
        return false;
      }
    }
    size_t counts_offset = count_values.size();
    if (treetype == TREE_PROBABILITY) {
      SEXP counts = VECTOR_ELT(terminal_class_counts, t);
      if (TYPEOF(counts) != VECSXP || (size_t) XLENGTH(counts) != num_nodes) {
        return false;
      }
      for (size_t node = 0; node < num_nodes; ++node) {
        const double* c_values = nullptr;
        size_t c_length = 0;
        if (l[node] == 0 && r[node] == 0) {
          SEXP c = VECTOR_ELT(counts, node);
          if (TYPEOF(c) != REALSXP || (size_t) XLENGTH(c) > num_classes) {
            return false;
          }
          c_values = REAL(c);
          c_length = XLENGTH(c);
        }
        count_values.push_back(c_values);
        count_lengths.push_back(c_length);
      }
    }
    trees[t] = {l, r, v, REAL(values), counts_offset};
  }

  // Predict, tree by tree over a range of samples. A sample's sum receives its trees' values in tree order whatever
  // the range or thread. Probability sums are samples x classes, column-major.
  const double* x = REAL(input_x);
  std::vector<double> sums(treetype == TREE_PROBABILITY ? num_samples * num_classes : num_samples, 0);
  std::atomic<bool> aborted(false);
  auto predict_range = [&](size_t begin, size_t end, bool check_interrupts) {
    auto last_check = std::chrono::steady_clock::now();
    for (size_t t = 0; t < num_trees; ++t) {
      if (aborted) {
        return;
      }
      const TreeView& tree = trees[t];
      for (size_t s = begin; s < end; ++s) {
        size_t nodeID = 0;
        while (tree.left[nodeID] != 0 || tree.right[nodeID] != 0) {
          size_t varID = (size_t) tree.varID[nodeID];
          if (x[varID * num_samples + s] <= tree.value[nodeID]) {
            nodeID = (size_t) tree.left[nodeID];
          } else {
            nodeID = (size_t) tree.right[nodeID];
          }
        }
        if (treetype == TREE_REGRESSION) {
          sums[s] += tree.value[nodeID];
        } else {
          const double* counts = count_values[tree.counts_offset + nodeID];
          size_t num_counts = count_lengths[tree.counts_offset + nodeID];
          for (size_t k = 0; k < num_counts; ++k) {
            sums[k * num_samples + s] += counts[k];
          }
        }
      }
      if (check_interrupts) {
        auto now = std::chrono::steady_clock::now();
        if (now - last_check >= std::chrono::milliseconds(PROGRESS_POLL_MS)) {
          last_check = now;
          if (checkInterrupt()) {
            aborted = true;
          }
        }
      }
    }
  };

  size_t threads = (num_threads == DEFAULT_NUM_THREADS) ? std::thread::hardware_concurrency() : num_threads;
  threads = std::max<size_t>(1, std::min<size_t>(threads, num_samples / 256));
  if (threads == 1) {
    predict_range(0, num_samples, true);
  } else {
    // Worker threads; this thread waits and checks for a user interrupt every PROGRESS_POLL_MS
    std::mutex mutex;
    std::condition_variable done_signal;
    size_t done = 0;
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (size_t i = 0; i < threads; ++i) {
      size_t begin = num_samples * i / threads;
      size_t end = num_samples * (i + 1) / threads;
      workers.emplace_back([&, begin, end]() {
        predict_range(begin, end, false);
        std::unique_lock<std::mutex> lock(mutex);
        ++done;
        done_signal.notify_one();
      });
    }
    {
      std::unique_lock<std::mutex> lock(mutex);
      while (done < threads) {
        done_signal.wait_for(lock, std::chrono::milliseconds(PROGRESS_POLL_MS));
        if (done < threads && !aborted && checkInterrupt()) {
          aborted = true;
        }
      }
    }
    for (auto& worker : workers) {
      worker.join();
    }
  }
  if (aborted) {
    throw std::runtime_error("User interrupt.");
  }

  // Divide by the number of trees, as Forest::predict does
  size_t num_trees_used = num_trees;
  for (auto& sum : sums) {
    sum /= num_trees_used;
  }
  if (treetype == TREE_REGRESSION) {
    result.push_back(sums, "predictions");
  } else {
    Rcpp::NumericMatrix predictions(num_samples, num_classes);
    std::copy(sums.begin(), sums.end(), predictions.begin());
    result.push_back(predictions, "predictions");
  }
  result.push_back(num_trees_used, "num.trees");
  result.push_back(num_cols, "num.independent.variables");
  return true;
}

template<typename T>
static SEXP numericToR(const std::vector<T>& v) {
  SEXP result = Rf_allocVector(REALSXP, v.size());
  double* out = REAL(result);
  for (size_t i = 0; i < v.size(); ++i) {
    out[i] = static_cast<double>(v[i]);
  }
  return result;
}

template<typename Get>
static SEXP perTreeToR(const Forest& forest, Get get) {
  const auto& trees = forest.getTrees();
  SEXP result = PROTECT(Rf_allocVector(VECSXP, trees.size()));
  for (size_t t = 0; t < trees.size(); ++t) {
    SET_VECTOR_ELT(result, t, get(*trees[t]));
  }
  UNPROTECT(1);
  return result;
}

template<typename T>
static SEXP listOfNumericToR(const std::vector<std::vector<T>>& v) {
  SEXP result = PROTECT(Rf_allocVector(VECSXP, v.size()));
  for (size_t i = 0; i < v.size(); ++i) {
    SET_VECTOR_ELT(result, i, numericToR(v[i]));
  }
  UNPROTECT(1);
  return result;
}

// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::export]]
Rcpp::List rangerCpp(uint treetype, Rcpp::NumericMatrix& input_x, Rcpp::NumericMatrix& input_y,
    std::vector<std::string> variable_names, uint mtry, uint num_trees, bool verbose, uint seed, uint num_threads,
    bool write_forest, uint importance_mode_r, std::vector<uint>& min_node_size, std::vector<uint>& min_bucket,
    std::vector<std::vector<double>>& split_select_weights, bool use_split_select_weights,
    std::vector<std::string>& always_split_variable_names, bool use_always_split_variable_names,
    bool prediction_mode, Rcpp::List loaded_forest, Rcpp::RawMatrix snp_data,
    bool sample_with_replacement, bool probability, std::vector<std::string>& unordered_variable_names,
    bool use_unordered_variable_names, bool save_memory, uint splitrule_r, std::vector<double>& case_weights,
    bool use_case_weights, std::vector<double>& class_weights, bool predict_all, bool keep_inbag,
    std::vector<double>& sample_fraction, double alpha, double minprop, double poisson_tau,
    bool holdout, uint prediction_type_r, uint num_random_splits, Eigen::SparseMatrix<double>& sparse_x, 
    bool use_sparse_data, bool order_snps, bool oob_error, uint max_depth, 
    std::vector<std::vector<size_t>>& inbag, bool use_inbag,
    std::vector<double>& regularization_factor, bool use_regularization_factor, bool regularization_usedepth,
    bool node_stats, std::vector<double>& time_interest, bool use_time_interest, bool any_na) {
  
  Rcpp::List result;

  try {
    // Response predictions straight from the forest object when possible
    if (predictDirect(treetype, input_x, variable_names, num_trees, num_threads, prediction_mode, loaded_forest,
        snp_data, predict_all, prediction_type_r, use_sparse_data, any_na, result)) {
      return result;
    }

    std::unique_ptr<Forest> forest { };
    std::unique_ptr<Data> data { };

    // Empty split select weights and always split variables if not used
    if (!use_split_select_weights) {
      split_select_weights.clear();
    }
    if (!use_always_split_variable_names) {
      always_split_variable_names.clear();
    }
    if (!use_unordered_variable_names) {
      unordered_variable_names.clear();
    }
    if (!use_case_weights) {
      case_weights.clear();
    }
    if (!use_inbag) {
      inbag.clear();
    }
    if (!use_regularization_factor) {
      regularization_factor.clear();
    }
    if (!use_time_interest) {
      time_interest.clear();
    }

    std::ostream* verbose_out;
    if (verbose) {
      verbose_out = &Rcpp::Rcout;
    } else {
      verbose_out = new std::stringstream;
    }

    size_t num_rows;
    size_t num_cols;
    if (use_sparse_data) {
      num_rows = sparse_x.rows();
      num_cols = sparse_x.cols();
    } else {
      num_rows = input_x.nrow();
      num_cols = input_x.ncol();
    }

    // Initialize data 
    if (use_sparse_data) {
      data = std::make_unique<DataSparse>(sparse_x, input_y, variable_names, num_rows, num_cols, any_na);
    } else {
      data = std::make_unique<DataRcpp>(input_x, input_y, variable_names, num_rows, num_cols, any_na);
    }

    // If there is snp data, add it
    if (snp_data.nrow() > 1) {
      data->addSnpData(snp_data.begin(), snp_data.ncol());

      // Load SNP order if available
      if (prediction_mode && loaded_forest.containsElementNamed("snp.order")) {
        std::vector<std::vector<size_t>> snp_order = loaded_forest["snp.order"];
        data->setSnpOrder(snp_order);
      }
    }

    switch (treetype) {
    case TREE_CLASSIFICATION:
      if (probability) {
        forest = std::make_unique<ForestProbability>();
      } else {
        forest = std::make_unique<ForestClassification>();
      }
      break;
    case TREE_REGRESSION:
      forest = std::make_unique<ForestRegression>();
      break;
    case TREE_SURVIVAL:
      forest = std::make_unique<ForestSurvival>();
      break;
    case TREE_PROBABILITY:
      forest = std::make_unique<ForestProbability>();
      break;
    }

    ImportanceMode importance_mode = (ImportanceMode) importance_mode_r;
    SplitRule splitrule = (SplitRule) splitrule_r;
    PredictionType prediction_type = (PredictionType) prediction_type_r;

    // Init Ranger
    forest->initR(std::move(data), mtry, num_trees, verbose_out, seed, num_threads,
        importance_mode, min_node_size, min_bucket, split_select_weights, always_split_variable_names,
        prediction_mode, sample_with_replacement, unordered_variable_names, save_memory, splitrule, case_weights,
        inbag, predict_all, keep_inbag, sample_fraction, alpha, minprop, poisson_tau, holdout, prediction_type, num_random_splits, 
        order_snps, max_depth, regularization_factor, regularization_usedepth, node_stats);

    // Load forest object if in prediction mode
    if (prediction_mode) {
      std::vector<std::vector<std::vector<size_t>> > child_nodeIDs = loaded_forest["child.nodeIDs"];
      std::vector<std::vector<size_t>> split_varIDs = loaded_forest["split.varIDs"];
      std::vector<std::vector<double>> split_values = loaded_forest["split.values"];
      std::vector<bool> is_ordered = loaded_forest["is.ordered"];

      if (treetype == TREE_CLASSIFICATION) {
        std::vector<double> class_values = loaded_forest["class.values"];
        auto& temp = dynamic_cast<ForestClassification&>(*forest);
        temp.loadForest(num_trees, child_nodeIDs, split_varIDs, split_values, class_values,
            is_ordered);
      } else if (treetype == TREE_REGRESSION) {
        auto& temp = dynamic_cast<ForestRegression&>(*forest);
        temp.loadForest(num_trees, child_nodeIDs, split_varIDs, split_values, is_ordered);
      } else if (treetype == TREE_SURVIVAL) {
        std::vector<std::vector<std::vector<double>> > chf = loaded_forest["chf"];
        std::vector<double> unique_timepoints = loaded_forest["unique.death.times"];
        auto& temp = dynamic_cast<ForestSurvival&>(*forest);
        temp.loadForest(num_trees, child_nodeIDs, split_varIDs, split_values, chf,
            unique_timepoints, is_ordered);
      } else if (treetype == TREE_PROBABILITY) {
        std::vector<double> class_values = loaded_forest["class.values"];
        std::vector<std::vector<std::vector<double>>> terminal_class_counts = loaded_forest["terminal.class.counts"];
        auto& temp = dynamic_cast<ForestProbability&>(*forest);
        temp.loadForest(num_trees, child_nodeIDs, split_varIDs, split_values, class_values,
            terminal_class_counts, is_ordered);
      }
    } else {
      // Set class weights
      if (treetype == TREE_CLASSIFICATION && !class_weights.empty()) {
        auto& temp = dynamic_cast<ForestClassification&>(*forest);
        temp.setClassWeights(class_weights);
      } else if (treetype == TREE_PROBABILITY && !class_weights.empty()) {
        auto& temp = dynamic_cast<ForestProbability&>(*forest);
        temp.setClassWeights(class_weights);
      }
      
      // Set time points of interest
      if (treetype == TREE_SURVIVAL && !time_interest.empty()) {
        auto& temp = dynamic_cast<ForestSurvival&>(*forest);
        temp.setUniqueTimepoints(time_interest);
      }
    }

    // Run Ranger
    forest->run(false, oob_error);

    if (use_split_select_weights && importance_mode != IMP_NONE) {
      if (verbose_out) {
        *verbose_out
            << "Warning: Split select weights used. Variable importance measures are only comparable for variables with equal weights."
            << std::endl;
      }
    }

    // Use first non-empty dimension of predictions
    const std::vector<std::vector<std::vector<double>>>& predictions = forest->getPredictions();
    if (predictions.size() == 1) {
      if (predictions[0].size() == 1) {
        result.push_back(forest->getPredictions()[0][0], "predictions");
      } else {
        result.push_back(forest->getPredictions()[0], "predictions");
      }
    } else {
      result.push_back(forest->getPredictions(), "predictions");
    }

    // Return output
    result.push_back(forest->getNumTrees(), "num.trees");
    result.push_back(forest->getNumIndependentVariables(), "num.independent.variables");
    if (treetype == TREE_SURVIVAL) {
      auto& temp = dynamic_cast<ForestSurvival&>(*forest);
      result.push_back(temp.getUniqueTimepoints(), "unique.death.times");
    }
    if (!prediction_mode) {
      result.push_back(forest->getMtry(), "mtry");
      result.push_back(forest->getMinNodeSize(), "min.node.size");
      if (importance_mode != IMP_NONE) {
        result.push_back(forest->getVariableImportance(), "variable.importance");
        if (importance_mode == IMP_PERM_CASEWISE) {
          result.push_back(forest->getVariableImportanceCasewise(), "variable.importance.local");
        }
      }
      result.push_back(forest->getOverallPredictionError(), "prediction.error");
    }

    if (keep_inbag) {
      result.push_back(forest->getInbagCounts(), "inbag.counts");
    }

    // Save forest if needed
    if (write_forest) {
      Rcpp::List forest_object;
      forest_object.push_back(forest->getNumTrees(), "num.trees");
      Rcpp::RObject child_nodeIDs_r = perTreeToR(*forest, [](const Tree& tree) {return listOfNumericToR(tree.getChildNodeIDs());});
      forest_object.push_back(child_nodeIDs_r, "child.nodeIDs");
      Rcpp::RObject split_varIDs_r = perTreeToR(*forest, [](const Tree& tree) {return numericToR(tree.getSplitVarIDs());});
      forest_object.push_back(split_varIDs_r, "split.varIDs");
      Rcpp::RObject split_values_r = perTreeToR(*forest, [](const Tree& tree) {return numericToR(tree.getSplitValues());});
      forest_object.push_back(split_values_r, "split.values");
      forest_object.push_back(forest->getIsOrderedVariable(), "is.ordered");
      
      if (node_stats) {
        forest_object.push_back(forest->getNumSamplesNodes(), "num.samples.nodes");
        forest_object.push_back(forest->getSplitStats(), "split.stats");
      }

      if (snp_data.nrow() > 1 && order_snps) {
        // Exclude permuted SNPs (if any)
        std::vector<std::vector<size_t>> snp_order = forest->getSnpOrder();
        forest_object.push_back(std::vector<std::vector<size_t>>(snp_order.begin(), snp_order.begin() + snp_data.ncol()), "snp.order");
      }
      
      if (treetype == TREE_CLASSIFICATION) {
        auto& temp = dynamic_cast<ForestClassification&>(*forest);
        forest_object.push_back(temp.getClassValues(), "class.values");
        if (node_stats) {
          forest_object.push_back(forest->getNodePredictions(), "node.predictions");
        }
      } else if (treetype == TREE_REGRESSION) {
        if (node_stats) {
          forest_object.push_back(forest->getNodePredictions(), "node.predictions");
        }
      } else if (treetype == TREE_PROBABILITY) {
        auto& temp = dynamic_cast<ForestProbability&>(*forest);
        forest_object.push_back(temp.getClassValues(), "class.values");
        Rcpp::RObject terminal_class_counts_r = perTreeToR(temp, [](const Tree& tree) {
          return listOfNumericToR(static_cast<const TreeProbability&>(tree).getTerminalClassCounts());});
        forest_object.push_back(terminal_class_counts_r, "terminal.class.counts");
      } else if (treetype == TREE_SURVIVAL) {
        auto& temp = dynamic_cast<ForestSurvival&>(*forest);
        forest_object.push_back(temp.getChf(), "chf");
        forest_object.push_back(temp.getUniqueTimepoints(), "unique.death.times");
      }
      result.push_back(forest_object, "forest");
    }
    
    if (!verbose) {
      delete verbose_out;
    }
  } catch (std::exception& e) {
    if (strcmp(e.what(), "User interrupt.") != 0) {
      Rcpp::Rcerr << "Error: " << e.what() << " Ranger will EXIT now." << std::endl;
    }
    return result;
  }

  return result;
}

// Held-out predictions of the forests grown without each fold. For every fold k > 0 this grows the forest rangerCpp
// grows from the rows of the other folds (the same data object, the same initR and run calls) and predicts the rows
// of fold k from its trees as predictDirect does from the forest object written to R: the same traversal, each row's
// tree values added in tree order, the sum then divided by the number of trees. The forest is not written to R and
// not read back. Regression and probability forests on dense data without missing values in which every variable
// is ordered; an empty list is returned for anything else and when a forest cannot be grown, and the caller then
// makes the two calls per fold. Rows with fold 0 are in every training set and are not predicted (NA).
// Probability predictions are returned with one column per level of the response, in the order of the levels
// (num_levels columns): a forest's class values are the level codes present in its training rows.
// [[Rcpp::depends(RcppEigen)]]
// [[Rcpp::export]]
Rcpp::List rangerCppFolds(uint treetype, Rcpp::NumericMatrix& input_x, Rcpp::NumericMatrix& input_y,
    std::vector<std::string> variable_names, uint mtry, uint num_trees, bool verbose, uint seed, uint num_threads,
    bool write_forest, uint importance_mode_r, std::vector<uint>& min_node_size, std::vector<uint>& min_bucket,
    std::vector<std::vector<double>>& split_select_weights, bool use_split_select_weights,
    std::vector<std::string>& always_split_variable_names, bool use_always_split_variable_names,
    bool prediction_mode, Rcpp::List loaded_forest, Rcpp::RawMatrix snp_data,
    bool sample_with_replacement, bool probability, std::vector<std::string>& unordered_variable_names,
    bool use_unordered_variable_names, bool save_memory, uint splitrule_r, std::vector<double>& case_weights,
    bool use_case_weights, std::vector<double>& class_weights, bool predict_all, bool keep_inbag,
    std::vector<double>& sample_fraction, double alpha, double minprop, double poisson_tau,
    bool holdout, uint prediction_type_r, uint num_random_splits, Eigen::SparseMatrix<double>& sparse_x,
    bool use_sparse_data, bool order_snps, bool oob_error, uint max_depth,
    std::vector<std::vector<size_t>>& inbag, bool use_inbag,
    std::vector<double>& regularization_factor, bool use_regularization_factor, bool regularization_usedepth,
    bool node_stats, std::vector<double>& time_interest, bool use_time_interest, bool any_na,
    Rcpp::IntegerVector folds, uint num_levels) {

  Rcpp::List result;
  std::ostream* verbose_out = nullptr;
  bool own_verbose_out = false;

  try {
    const bool prob = (treetype == TREE_PROBABILITY);
    if (prediction_mode || use_sparse_data || any_na || snp_data.nrow() > 1 || snp_data.ncol() > 1
        || (treetype != TREE_REGRESSION && !prob) || (prob && num_levels == 0)) {
      return result;
    }
    const size_t n = input_x.nrow();
    const size_t num_cols = input_x.ncol();
    const size_t y_cols = input_y.ncol();
    if (n == 0 || (size_t) folds.size() != n || (size_t) input_y.nrow() != n || variable_names.size() != num_cols) {
      return result;
    }

    // Empty split select weights and always split variables if not used (as rangerCpp)
    if (!use_split_select_weights) {
      split_select_weights.clear();
    }
    if (!use_always_split_variable_names) {
      always_split_variable_names.clear();
    }
    if (!use_unordered_variable_names) {
      unordered_variable_names.clear();
    }
    if (!use_case_weights) {
      case_weights.clear();
    }
    if (!use_inbag) {
      inbag.clear();
    }
    if (!use_regularization_factor) {
      regularization_factor.clear();
    }
    if (!use_time_interest) {
      time_interest.clear();
    }

    if (verbose) {
      verbose_out = &Rcpp::Rcout;
    } else {
      verbose_out = new std::stringstream;
      own_verbose_out = true;
    }

    ImportanceMode importance_mode = (ImportanceMode) importance_mode_r;
    SplitRule splitrule = (SplitRule) splitrule_r;
    PredictionType prediction_type = (PredictionType) prediction_type_r;

    // The folds held out, in increasing order
    int max_fold = 0;
    for (size_t i = 0; i < n; ++i) {
      if (folds[i] == NA_INTEGER || folds[i] < 0) {
        if (own_verbose_out) {
          delete verbose_out;
        }
        return result;
      }
      max_fold = std::max(max_fold, folds[i]);
    }
    std::vector<char> fold_used(max_fold + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      fold_used[folds[i]] = 1;
    }

    const double* x = REAL(input_x);
    const double* y = REAL(input_y);

    Rcpp::NumericVector predictions_regression;
    Rcpp::NumericMatrix predictions_probability;
    if (prob) {
      predictions_probability = Rcpp::NumericMatrix(n, num_levels);
      std::fill(predictions_probability.begin(), predictions_probability.end(), NA_REAL);
    } else {
      predictions_regression = Rcpp::NumericVector(n, NA_REAL);
    }

    bool failed = false;
    std::vector<size_t> train_rows;
    std::vector<size_t> test_rows;
    for (int k = 1; k <= max_fold && !failed; ++k) {
      if (!fold_used[k]) {
        continue;
      }
      train_rows.clear();
      test_rows.clear();
      for (size_t i = 0; i < n; ++i) {
        if (folds[i] == k) {
          test_rows.push_back(i);
        } else {
          train_rows.push_back(i);
        }
      }
      const size_t num_train = train_rows.size();
      const size_t num_test = test_rows.size();
      if (num_train == 0) {
        failed = true;
        break;
      }

      // The training rows, as x[-fold, ] and the response's rows
      Rcpp::NumericMatrix x_train(num_train, num_cols);
      double* xt = REAL(x_train);
      for (size_t j = 0; j < num_cols; ++j) {
        const double* col = x + j * n;
        double* out = xt + j * num_train;
        for (size_t i = 0; i < num_train; ++i) {
          out[i] = col[train_rows[i]];
        }
      }
      Rcpp::NumericMatrix y_train(num_train, y_cols);
      double* yt = REAL(y_train);
      for (size_t j = 0; j < y_cols; ++j) {
        for (size_t i = 0; i < num_train; ++i) {
          yt[j * num_train + i] = y[j * n + train_rows[i]];
        }
      }

      // Grow the forest (as rangerCpp, not in prediction mode); initR gets its own copies of the vectors it takes
      std::unique_ptr<Data> data = std::make_unique<DataRcpp>(x_train, y_train, variable_names, num_train, num_cols,
          any_na);
      std::unique_ptr<Forest> forest { };
      if (prob) {
        forest = std::make_unique<ForestProbability>();
      } else {
        forest = std::make_unique<ForestRegression>();
      }
      std::vector<uint> fold_min_node_size = min_node_size;
      std::vector<uint> fold_min_bucket = min_bucket;
      std::vector<std::vector<double>> fold_split_select_weights = split_select_weights;
      std::vector<double> fold_case_weights = case_weights;
      std::vector<std::vector<size_t>> fold_inbag = inbag;
      std::vector<double> fold_sample_fraction = sample_fraction;
      forest->initR(std::move(data), mtry, num_trees, verbose_out, seed, num_threads,
          importance_mode, fold_min_node_size, fold_min_bucket, fold_split_select_weights,
          always_split_variable_names, prediction_mode, sample_with_replacement, unordered_variable_names,
          save_memory, splitrule, fold_case_weights, fold_inbag, predict_all, keep_inbag, fold_sample_fraction,
          alpha, minprop, poisson_tau, holdout, prediction_type, num_random_splits, order_snps, max_depth,
          regularization_factor, regularization_usedepth, node_stats);
      if (prob && !class_weights.empty()) {
        auto& temp = dynamic_cast<ForestProbability&>(*forest);
        temp.setClassWeights(class_weights);
      }
      forest->run(false, oob_error);

      // Every variable ordered, as predictDirect requires
      const std::vector<bool>& is_ordered = forest->getIsOrderedVariable();
      if (is_ordered.size() != num_cols) {
        failed = true;
        break;
      }
      for (size_t j = 0; j < num_cols; ++j) {
        if (!is_ordered[j]) {
          failed = true;
        }
      }
      if (failed) {
        break;
      }

      // Predict the fold's rows: tree by tree, each row's sum receiving its trees' values in tree order
      const auto& trees = forest->getTrees();
      const size_t num_trees_used = trees.size();
      if (num_trees_used == 0) {
        failed = true;
        break;
      }
      if (prob) {
        const std::vector<double>& class_values = dynamic_cast<ForestProbability&>(*forest).getClassValues();
        const size_t num_classes = class_values.size();
        if (num_classes == 0) {
          failed = true;
          break;
        }
        for (size_t c = 0; c < num_classes; ++c) {
          if (!(class_values[c] >= 1 && class_values[c] <= num_levels) || class_values[c] != std::floor(class_values[c])) {
            failed = true;
          }
        }
        if (failed) {
          break;
        }
        std::vector<double> sums(num_test * num_classes, 0);
        for (size_t t = 0; t < num_trees_used && !failed; ++t) {
          const Tree& tree = *trees[t];
          const std::vector<size_t>& left = tree.getChildNodeIDs()[0];
          const std::vector<size_t>& right = tree.getChildNodeIDs()[1];
          const std::vector<size_t>& varIDs = tree.getSplitVarIDs();
          const std::vector<double>& values = tree.getSplitValues();
          const std::vector<std::vector<double>>& counts =
              static_cast<const TreeProbability&>(tree).getTerminalClassCounts();
          for (size_t s = 0; s < num_test; ++s) {
            const size_t row = test_rows[s];
            size_t nodeID = 0;
            while (left[nodeID] != 0 || right[nodeID] != 0) {
              const size_t varID = varIDs[nodeID];
              if (x[varID * n + row] <= values[nodeID]) {
                nodeID = left[nodeID];
              } else {
                nodeID = right[nodeID];
              }
            }
            const std::vector<double>& node_counts = counts[nodeID];
            const size_t num_counts = node_counts.size();
            if (num_counts > num_classes) {
              failed = true;
              break;
            }
            for (size_t c = 0; c < num_counts; ++c) {
              sums[c * num_test + s] += node_counts[c];
            }
          }
        }
        if (failed) {
          break;
        }
        // Divide by the number of trees, as Forest::predict does
        for (auto& sum : sums) {
          sum /= num_trees_used;
        }
        double* out = REAL(predictions_probability);
        for (size_t c = 0; c < num_classes; ++c) {
          const size_t level = (size_t) class_values[c] - 1;
          for (size_t s = 0; s < num_test; ++s) {
            out[level * n + test_rows[s]] = sums[c * num_test + s];
          }
        }
      } else {
        std::vector<double> sums(num_test, 0);
        for (size_t t = 0; t < num_trees_used; ++t) {
          const Tree& tree = *trees[t];
          const std::vector<size_t>& left = tree.getChildNodeIDs()[0];
          const std::vector<size_t>& right = tree.getChildNodeIDs()[1];
          const std::vector<size_t>& varIDs = tree.getSplitVarIDs();
          const std::vector<double>& values = tree.getSplitValues();
          for (size_t s = 0; s < num_test; ++s) {
            const size_t row = test_rows[s];
            size_t nodeID = 0;
            while (left[nodeID] != 0 || right[nodeID] != 0) {
              const size_t varID = varIDs[nodeID];
              if (x[varID * n + row] <= values[nodeID]) {
                nodeID = left[nodeID];
              } else {
                nodeID = right[nodeID];
              }
            }
            sums[s] += values[nodeID];
          }
        }
        for (auto& sum : sums) {
          sum /= num_trees_used;
        }
        for (size_t s = 0; s < num_test; ++s) {
          predictions_regression[test_rows[s]] = sums[s];
        }
      }
    }

    if (own_verbose_out) {
      delete verbose_out;
      own_verbose_out = false;
    }
    if (failed) {
      return result;
    }
    if (prob) {
      result.push_back(predictions_probability, "predictions");
    } else {
      result.push_back(predictions_regression, "predictions");
    }
  } catch (std::exception& e) {
    if (own_verbose_out) {
      delete verbose_out;
    }
    if (strcmp(e.what(), "User interrupt.") != 0) {
      Rcpp::Rcerr << "Error: " << e.what() << " Ranger will EXIT now." << std::endl;
    }
    return Rcpp::List();
  }

  return result;
}
