#pragma once

#include "wbc/core.hpp"
#include "wbc/onnx.hpp"

#include <array>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace wbc {

// A ROS RobotReference window sampled at policy steps {-8,-4,-2,0,1,2,3,4}.
// Joint positions use the canonical G1 order; the policy maps them to the
// model's simulation order during observation assembly.
struct ReferenceFrame {
  Joints joint_pos{};
  std::array<float, 3> root_pos_w{};
  std::array<float, 4> root_quat_wxyz{1, 0, 0, 0};
};
using ReferenceWindow = std::array<ReferenceFrame, 8>;

class ReferenceSource {
public:
  virtual ~ReferenceSource() = default;
  virtual std::optional<ReferenceWindow> sample() = 0;
};

class MimicLitePolicy final : public Policy {
public:
  MimicLitePolicy(const std::string& policy_yaml, const std::string& model_path,
                  ReferenceSource& reference);
  const Joints& default_position() const override { return defaults_; }
  const Joints& kp() const override { return kp_; }
  const Joints& kd() const override { return kd_; }
  void enter(const RobotState& state) override;
  std::optional<Command> step(const RobotState& state, const Axes&) override;
  std::optional<RootOrientation> safety_orientation() const override { return safety_orientation_; }
  const std::vector<float>& last_command_observation() const { return command_obs_; }
  const std::vector<float>& last_policy_observation() const { return policy_obs_; }

private:
  void update_history(const RobotState& state);
  void build_observations(const RobotState& state, const ReferenceWindow& reference);
  ReferenceSource& reference_;
  std::optional<RootOrientation> safety_orientation_;
  bool include_root_position_;
  OnnxModel model_;
  Joints defaults_{}, kp_{}, kd_{};
  std::array<std::size_t, kG1Joints> policy_to_robot_{};
  Joints scale_{};
  std::array<std::array<float, 3>, 17> angular_{};
  std::array<std::array<float, 3>, 17> gravity_{};
  std::array<Joints, 17> joint_pos_{};
  std::array<Joints, 17> joint_vel_{};
  std::array<Joints, 3> action_history_{};
  Joints last_action_{};
  std::array<float, 4> yaw_offset_{1, 0, 0, 0};
  std::vector<float> command_obs_, policy_obs_;
};

}  // namespace wbc
