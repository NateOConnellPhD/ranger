/*-------------------------------------------------------------------------------
 This file is part of ranger.

 Copyright (c) [2014-2018] [Marvin N. Wright]

 This software may be modified and distributed under the terms of the MIT license.

 Please note that the C++ core of ranger is distributed under MIT license and the
 R package "ranger" under GPL3 license.
 #-------------------------------------------------------------------------------*/

#ifndef TREE_H_
#define TREE_H_

#include <vector>
#include <random>
#include <iostream>
#include <stdexcept>

#include "globals.h"
#include "RandomEngine.h"
#include "Data.h"

namespace ranger {

class Tree {
public:
  Tree();

  // Create from loaded forest
  Tree(std::vector<std::vector<size_t>>& child_nodeIDs, std::vector<size_t>& split_varIDs,
      std::vector<double>& split_values);

  virtual ~Tree() = default;

  Tree(const Tree&) = delete;
  Tree& operator=(const Tree&) = delete;

  void init(const Data* data, uint mtry, size_t num_samples, uint seed, std::vector<size_t>* deterministic_varIDs,
      std::vector<double>* split_select_weights, ImportanceMode importance_mode, std::vector<uint>* min_node_size, std::vector<uint>* min_bucket,
      bool sample_with_replacement, bool memory_saving_splitting, SplitRule splitrule,
      std::vector<double>* case_weights, std::vector<size_t>* manual_inbag, bool keep_inbag,
      std::vector<double>* sample_fraction, double alpha, double minprop, double poisson_tau, bool holdout, uint num_random_splits,
      uint max_depth, std::vector<double>* regularization_factor, bool regularization_usedepth,
      std::vector<bool>* split_varIDs_used, bool save_node_stats);

  virtual void allocateMemory() = 0;

  void grow(std::vector<double>* variable_importance);

  void predict(const Data* prediction_data, bool oob_prediction);

  void computePermutationImportance(std::vector<double>& forest_importance, std::vector<double>& forest_variance,
      std::vector<double>& forest_importance_casewise);

  void appendToFile(std::ofstream& file);
  virtual void appendToFileInternal(std::ofstream& file) = 0;

  const std::vector<std::vector<size_t>>& getChildNodeIDs() const {
    return child_nodeIDs;
  }
  const std::vector<double>& getSplitValues() const {
    return split_values;
  }
  const std::vector<size_t>& getSplitVarIDs() const {
    return split_varIDs;
  }

  const std::vector<size_t>& getOobSampleIDs() const {
    return oob_sampleIDs;
  }
  size_t getNumSamplesOob() const {
    return num_samples_oob;
  }

  const std::vector<size_t>& getInbagCounts() const {
    return inbag_counts;
  }
  
  const std::vector<size_t>& getNumSamplesNodes() const {
    return num_samples_nodes;
  }
  const std::vector<double>& getNodePredictions() const {
    return node_predictions;
  }
  const std::vector<double>& getSplitStats() const {
    return split_stats;
  }

protected:
  void createPossibleSplitVarSubset(std::vector<size_t>& result);

  bool splitNode(size_t nodeID);
  virtual bool splitNodeInternal(size_t nodeID, std::vector<size_t>& possible_split_varIDs) = 0;

  void createEmptyNode();
  virtual void createEmptyNodeInternal() = 0;
  void reserveNodes(size_t num_nodes);
  virtual void reserveNodesInternal(size_t num_nodes) {
  }

  size_t dropDownSamplePermuted(size_t permuted_varID, size_t sampleID, size_t permuted_sampleID);
  void permuteAndPredictOobSamples(size_t permuted_varID, std::vector<size_t>& permutations);

  virtual double computePredictionAccuracyInternal(std::vector<double>* prediction_error_casewise) = 0;
  
  void bootstrap();
  void bootstrapWithoutReplacement();

  void bootstrapWeighted();
  void bootstrapWithoutReplacementWeighted();

  virtual void bootstrapClassWise();
  virtual void bootstrapWithoutReplacementClassWise();

  void setManualInbag();

  virtual void cleanUpInternal() = 0;

  void regularize(double& decrease, size_t varID) {
    if (regularization) {
      if (importance_mode == IMP_GINI_CORRECTED) {
        varID = data->getUnpermutedVarID(varID);
      }
      if ((*regularization_factor)[varID] != 1) {
        if (!(*split_varIDs_used)[varID]) {
          if (regularization_usedepth) {
            decrease *= std::pow((*regularization_factor)[varID], depth + 1);
          } else {
            decrease *= (*regularization_factor)[varID];
          }
        }
      }
    }
  }

  void regularizeNegative(double& decrease, size_t varID) {
      if (regularization) {
        if (importance_mode == IMP_GINI_CORRECTED) {
          varID = data->getUnpermutedVarID(varID);
        }
        if ((*regularization_factor)[varID] != 1) {
          if (!(*split_varIDs_used)[varID]) {
            if (regularization_usedepth) {
              decrease /= std::pow((*regularization_factor)[varID], depth + 1);
            } else {
              decrease /= (*regularization_factor)[varID];
            }
          }
        }
      }
    }

  void saveSplitVarID(size_t varID) {
    if (regularization) {
      if (importance_mode == IMP_GINI_CORRECTED) {
        (*split_varIDs_used)[data->getUnpermutedVarID(varID)] = true;
      } else {
        (*split_varIDs_used)[varID] = true;
      }
    }
  }

  uint mtry;

  // Number of samples (all samples, not only inbag for this tree)
  size_t num_samples;

  // Number of OOB samples
  size_t num_samples_oob;

  // Minimum node size to split, nodes of smaller size can be produced
  std::vector<uint>* min_node_size;
  
  // Minimum bucket size, minimum number of samples in each node
  std::vector<uint>* min_bucket;

  // Weight vector for selecting possible split variables, one weight between 0 (never select) and 1 (always select) for each variable
  // Deterministic variables are always selected
  const std::vector<size_t>* deterministic_varIDs;
  const std::vector<double>* split_select_weights;

  // Bootstrap weights
  const std::vector<double>* case_weights;

  // Pre-selected bootstrap samples
  const std::vector<size_t>* manual_inbag;

  // Splitting variable for each node
  std::vector<size_t> split_varIDs;

  // Value to split at for each node, for now only binary split
  // For terminal nodes the prediction value is saved here
  std::vector<double> split_values;

  // Vector of left and right child node IDs, 0 for no child, third value for default child
  std::vector<std::vector<size_t>> child_nodeIDs;

  // All sampleIDs in the tree, will be re-ordered while splitting
  std::vector<size_t> sampleIDs;

  // ---- Candidate draws at nodes that stop at once ----
  // True if the node stops by size or depth before its candidate variables are looked at (the first stop rule of
  // splitNodeInternal); trees without such a rule return false
  virtual bool stopsBySizeOrDepth(size_t nodeID) const {
    return false;
  }
  // Whether skipping the candidate draw by advancing the random stream past it leaves the stream exactly where the draw
  // would: only on the Fisher-Yates path (no weights, no always-split variables, mtry at least a tenth of the
  // variables), which makes exactly mtry uniform draws, and only when one uniform double uses one engine value
  bool candidateDrawSkippable() const;

  // ---- Bootstrap duplicates held as counts ----
  // Classification and probability trees hold each in-bag sample once in sampleIDs, with its number of draws in
  // multiplicity (indexed by sampleID). Every quantity those trees compute from a node's samples is a count, which
  // does not depend on the order of the samples, so adding a sample's draws at once gives the same counts as visiting
  // each draw. A node's size then counts draws and is kept in node_sizes. Other trees leave multiplicity empty.
  virtual bool usesMultiplicity() const {
    return false;
  }
  std::vector<uint32_t> multiplicity;
  std::vector<size_t> node_sizes;
  size_t nodeSize(size_t nodeID) const {
    return multiplicity.empty() ? end_pos[nodeID] - start_pos[nodeID] : node_sizes[nodeID];
  }
  void collapseDuplicates();

  // ---- Bitmap split search (findBestSplitValueLargeQ) ----
  // Bins of a variable's unique values that hold samples of the current node, one bit per bin
  std::vector<uint64_t> touched_bins;
  // Per-bin counters of the bitmap search. They are 0 between searches: each search sets the bins it used back to 0.
  // (They are separate from the counters of the other split searches, which are zeroed before each use.)
  std::vector<size_t> bin_count;
  std::vector<size_t> bin_count_class;
  std::vector<double> bin_sum;
  // The marked bins in increasing order
  std::vector<size_t> bin_list;
  // Left-child class counts (more than two classes) and candidate split variables, reused across nodes (one tree grows
  // on one thread)
  std::vector<size_t> class_counts_left_buffer;
  // The class counts of the node being split, reused across nodes
  std::vector<size_t> class_counts_node_buffer;
  std::vector<size_t> possible_split_varIDs_buffer;

  // Clear the bitmap for num_unique bins; returns the number of 64-bit words in use
  size_t clearTouched(size_t num_unique) {
    size_t nwords = (num_unique + 63) / 64;
    if (touched_bins.size() < nwords) {
      touched_bins.resize(nwords);
    }
    std::fill_n(touched_bins.begin(), nwords, 0);
    return nwords;
  }
  // List the marked bins in increasing order (one pass over the bitmap words); returns the number of bins
  size_t listTouched(size_t nwords, size_t num_unique) {
    if (bin_list.size() < num_unique) {
      bin_list.resize(num_unique);
    }
    size_t* bins = bin_list.data();
    size_t m = 0;
    for (size_t wi = 0; wi < nwords; ++wi) {
      uint64_t w = touched_bins[wi];
      while (w) {
        bins[m++] = (wi << 6) + __builtin_ctzll(w);
        w &= w - 1;
      }
    }
    return m;
  }
  size_t* zeroedClassCounts(size_t num_classes) {
    if (class_counts_left_buffer.size() < num_classes) {
      class_counts_left_buffer.resize(num_classes);
    }
    std::fill_n(class_counts_left_buffer.begin(), num_classes, 0);
    return class_counts_left_buffer.data();
  }
  // Whether a node too small for the dense split search (q < Q_THRESHOLD) is cheaper through the bitmap search than
  // through sorting its values. Both give the same split (same candidates, same arithmetic, same order); the bitmap
  // search costs one 64-bit word per 64 unique values on top of the node's samples. SNP variables keep the sorting
  // search, whose candidate split values differ for them.
  bool smallNodeUsesBitmap(size_t varID, size_t num_unique, size_t num_samples_node) const {
    return data->isStoredColumn(data->getUnpermutedVarID(varID)) && (num_unique + 63) / 64 <= 8 * num_samples_node;
  }
  // The same double as (double) value for every count below 2^63; the signed conversion is one instruction on x86-64,
  // the unsigned one is a branch and several instructions
  static double asDouble(size_t value) {
    return (double) (int64_t) value;
  }
  void allocateBins(size_t per_bin_classes, bool sums) {
    size_t max_unique = data->getMaxNumUniqueValues();
    bin_count.assign(max_unique, 0);
    if (per_bin_classes > 0) {
      bin_count_class.assign(max_unique * per_bin_classes, 0);
    }
    if (sums) {
      bin_sum.assign(max_unique, 0);
    }
  }
  void freeBins() {
    std::vector<size_t>().swap(bin_count);
    std::vector<size_t>().swap(bin_count_class);
    std::vector<double>().swap(bin_sum);
    std::vector<size_t>().swap(bin_list);
    std::vector<uint64_t>().swap(touched_bins);
  }

  // For each node a vector with start and end positions
  std::vector<size_t> start_pos;
  std::vector<size_t> end_pos;

  // IDs of OOB individuals, sorted
  std::vector<size_t> oob_sampleIDs;
  
  // Node statistics
  bool save_node_stats;
  std::vector<size_t> num_samples_nodes;
  std::vector<double> node_predictions;
  std::vector<double> split_stats;

  // Holdout mode
  bool holdout;

  // Inbag counts
  bool keep_inbag;
  std::vector<size_t> inbag_counts;

  // Random number generator
  RandomEngine random_number_generator;

  // Pointer to original data
  const Data* data;

  // Regularization
  bool regularization;
  std::vector<double>* regularization_factor;
  bool regularization_usedepth;
  std::vector<bool>* split_varIDs_used;
  
  // Variable importance for all variables
  std::vector<double>* variable_importance;
  ImportanceMode importance_mode;

  // When growing here the OOB set is used
  // Terminal nodeIDs for prediction samples
  std::vector<size_t> prediction_terminal_nodeIDs;

  bool sample_with_replacement;
  const std::vector<double>* sample_fraction;

  bool memory_saving_splitting;
  SplitRule splitrule;
  double alpha;
  double minprop;
  double poisson_tau;
  uint num_random_splits;
  uint max_depth;
  uint depth;
  size_t last_left_nodeID;
  
  // Should NaNs go to right child for the current split?
  bool nan_go_right;
};

} // namespace ranger

#endif /* TREE_H_ */
