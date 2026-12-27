#pragma once

#include "wbc/sparse_reference.hpp"

#include <memory>

namespace wbc {

enum class SparseRootMode { global, relocate };

// Shared A/B adapter. Feedback gating and normalization belong to the ONNX graph.
class SparsePolicy final : public Policy {
public:
  SparsePolicy(const std::string& policy_yaml, SparseReferenceSource& reference,
               SparseRootMode root_mode = SparseRootMode::relocate);
  ~SparsePolicy();
  const Joints& default_position() const override;
  const Joints& kp() const override;
  const Joints& kd() const override;
  bool can_enter() override;
  void enter(const RobotState& state) override;
  std::optional<Command> step(const RobotState& state, const Axes&) override;
  std::optional<RootOrientation> safety_orientation() const override;
  bool paused() const override;
  const std::vector<float>& command_observation() const;
  const std::vector<float>& policy_observation() const;
  const std::vector<float>& feedback_observation() const;
  const std::vector<float>& action() const;
  double inference_ms() const;
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace wbc
