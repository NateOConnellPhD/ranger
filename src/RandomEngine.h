/*-------------------------------------------------------------------------------
 This file is part of ranger.

 Copyright (c) [2014-2018] [Marvin N. Wright]

 This software may be modified and distributed under the terms of the MIT license.

 Please note that the C++ core of ranger is distributed under MIT license and the
 R package "ranger" under GPL3 license.
 #-------------------------------------------------------------------------------*/

#ifndef RANDOMENGINE_H_
#define RANDOMENGINE_H_

#include <cstddef>
#include <cstdint>
#include <random>

namespace ranger {

// The 64-bit Mersenne Twister of std::mt19937_64, value for value, with its work done when a value needs it.
//
// std::mt19937_64 sets all 312 words of its state when it is seeded and transforms all 312 before it returns its
// first value. Every tree has its own engine, and a tree on a few dozen samples draws a few dozen values, so most of
// that work is never used, and it is more than the tree's own draws. This engine sets a state word when a value first
// depends on it and transforms a word when its value is drawn. The words are transformed in the same order with the
// same arithmetic, so the values are those of std::mt19937_64 for the same seed, and the standard distributions,
// which use an engine through result_type, min(), max() and operator() only, draw the same numbers from it.
class RandomEngine {
public:
  typedef std::mt19937_64::result_type result_type;

  static constexpr result_type default_seed = std::mt19937_64::default_seed;

  static constexpr result_type min() {
    return std::mt19937_64::min();
  }
  static constexpr result_type max() {
    return std::mt19937_64::max();
  }

  explicit RandomEngine(result_type value = default_seed) {
    seed(value);
  }

  void seed(result_type value = default_seed) {
    state[0] = (uint64_t) value;
    num_seeded = 1;
    next = 0;
  }

  result_type operator()() {
    uint64_t z = step();
    z ^= (z >> 29) & 0x5555555555555555ULL;
    z ^= (z << 17) & 0x71D67FFFEDA60000ULL;
    z ^= (z << 37) & 0xFFF7EEE000000000ULL;
    z ^= (z >> 43);
    return (result_type) z;
  }

  void discard(unsigned long long num_values) {
    for (; num_values > 0; --num_values) {
      step();
    }
  }

private:
  static constexpr size_t num_words = 312;
  static constexpr size_t shift_words = 156;

  // Transform the next word of the state and return it. Words before `next` belong to the current pass over the
  // state, words from `next` on to the pass before (or to the seed). Word k is made from words k and k + 1 of the
  // pass before and from word k + 156: of the pass before for k < 156, of the current pass (index k - 156) after.
  uint64_t step() {
    const size_t k = next;
    if (num_seeded < num_words) {
      seedUpTo(k + shift_words + 1);
    }
    const size_t k_one = (k + 1 == num_words) ? 0 : k + 1;
    const size_t k_shift = (k + shift_words >= num_words) ? k + shift_words - num_words : k + shift_words;
    const uint64_t y = (state[k] & 0xFFFFFFFF80000000ULL) | (state[k_one] & 0x000000007FFFFFFFULL);
    const uint64_t z = state[k_shift] ^ (y >> 1) ^ ((y & 1ULL) ? 0xB5026F5AA96619E9ULL : 0ULL);
    state[k] = z;
    next = k_one;
    return z;
  }

  // Seed words up to (not including) index `end`, at most all of them. Word i is made from word i - 1 of the seed,
  // which no step has replaced yet: a step replaces word k only once the words up to k + 156 are seeded.
  void seedUpTo(size_t end) {
    if (end > num_words) {
      end = num_words;
    }
    for (size_t i = num_seeded; i < end; ++i) {
      uint64_t x = state[i - 1];
      x ^= x >> 62;
      x *= 6364136223846793005ULL;
      x += i;
      state[i] = x;
    }
    if (end > num_seeded) {
      num_seeded = end;
    }
  }

  uint64_t state[num_words] = { };
  size_t num_seeded = 0;
  size_t next = 0;
};

} // namespace ranger

#endif /* RANDOMENGINE_H_ */
