#pragma once

#include "wbc/mimic_lite.hpp"

namespace wbc {

struct SparseReferenceWindow {
  ReferenceWindow frames{};
  ReferenceFrame previous;  // t - 20 ms, sampled on the same timeline.
  std::uint64_t generation = 0;
  bool holding = false;  // Deliberate end/stream-loss hold, not real lookahead.
};

class SparseReferenceSource {
public:
  virtual ~SparseReferenceSource() = default;
  virtual std::optional<SparseReferenceWindow> sample_sparse() = 0;
};

}  // namespace wbc
