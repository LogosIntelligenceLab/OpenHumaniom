#pragma once

#include "wbc/mimic_lite.hpp"

#include <cstdint>

namespace wbc {

struct SuperMimicFrame : ReferenceFrame {
  Joints joint_vel{};
  std::array<float,3> root_lin_vel_w{}, root_ang_vel_w{};
};
struct SuperMimicWindow {
  std::array<SuperMimicFrame,10> frames{};
  std::uint64_t generation = 0;
  std::optional<ReferenceFrame> current;
  std::optional<ReferenceFrame> after_future;
  bool holding = false;
};
class SuperMimicReferenceSource {
public:
  virtual ~SuperMimicReferenceSource() = default;
  virtual std::optional<SuperMimicWindow> sample_supermimic() = 0;
  virtual void reset() {}
  virtual void advance() {}
};

// Portable 50 Hz motion file, produced by src/wbc/scripts/convert/supermimic_motion.py.
class SuperMimicMotion final : public SuperMimicReferenceSource {
public:
  explicit SuperMimicMotion(const std::string& path, int future_stride = 1, int future_offset = 0);
  std::optional<SuperMimicWindow> sample_supermimic() override;
  void reset() override { frame_ = 0; ++generation_; }
  void advance() override { if(frame_ < frames_.size()-(future_offset_?1:0)) ++frame_; }
  const std::vector<SuperMimicFrame>& frames() const { return frames_; }
private:
  std::vector<SuperMimicFrame> frames_;
  std::size_t frame_ = 0;
  std::uint64_t generation_ = 0;
  int future_stride_ = 1, future_offset_ = 0;
};

class SuperMimicPolicy final : public Policy {
public:
  SuperMimicPolicy(const std::string& manifest, const std::string& model,
                  SuperMimicReferenceSource& reference);
  const Joints& default_position() const override { return defaults_; }
  const Joints& kp() const override { return kp_; }
  const Joints& kd() const override { return kd_; }
  void enter(const RobotState& state) override;
  std::optional<Command> step(const RobotState& state, const Axes&) override;
  bool paused() const override { return paused_; }
  bool can_enter() override { return !deploy_core_runtime_ || reference_.sample_supermimic().has_value(); }
  std::string abort_reason() const override { return abort_reason_; }
  std::optional<RootOrientation> safety_orientation() const override { return safety_orientation_; }
  const std::vector<float>& last_policy_observation() const { return observation_; }
  const std::vector<float>& last_goal_observation() const { return goal_; }
private:
  void reset_history(const RobotState& state);
  std::array<float,93> observe(const RobotState& state) const;
  SuperMimicReferenceSource& reference_;
  std::optional<RootOrientation> safety_orientation_;
  std::string input_name_;
  OnnxModel model_;
  Joints defaults_{}, kp_{}, kd_{}, scale_{}, effort_limits_{}, last_action_{}, hold_{};
  bool deploy_core_runtime_ = false;
  std::string abort_reason_;
  std::optional<SuperMimicWindow> last_window_;
  Joints velocity_limits_{};
  float max_tilt_error_ = .35f, max_vel_frac_ = .8f, max_abs_action_ = 50.f;
  bool clamp_torque_ = true;
  float torque_clamp_factor_ = 1.5f;
  std::array<std::array<float,93>,10> history_{};
  std::vector<float> observation_, goal_;
  bool paused_ = true;
  std::uint64_t generation_ = 0;
};

std::string supermimic_input_name(const std::string& manifest);
int supermimic_future_offset(const std::string& manifest);
const std::array<const char*,29>& supermimic_joint_names();
}  // namespace wbc
