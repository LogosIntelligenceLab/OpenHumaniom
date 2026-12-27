// SDK-free binding to the released LogosDeploy Sparse Relocate policy.
#include "wbc/sparse.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;

struct Reference final : wbc::SparseReferenceSource {
  wbc::SparseReferenceWindow window;
  std::optional<wbc::SparseReferenceWindow> sample_sparse() override { return window; }
};

struct Sparse {
  Reference reference;
  wbc::SparsePolicy policy;
  bool entered = false;
  explicit Sparse(const char* config)
      : policy(config, reference, wbc::SparseRootMode::relocate) {}
};

void read_frame(wbc::ReferenceFrame& frame, const float* values) {
  std::copy_n(values, 3, frame.root_pos_w.begin());
  std::copy_n(values + 3, 4, frame.root_quat_wxyz.begin());
  std::copy_n(values + 7, 29, frame.joint_pos.begin());
}

template<class F> int invoke(F function) {
  try {
    function();
    error.clear();
    return 0;
  } catch (const std::exception& e) {
    error = e.what();
  } catch (...) {
    error = "Unknown Sparse policy exception";
  }
  return -1;
}
}

extern "C" {
const char* logos_sparse_error() { return error.c_str(); }
const char* logos_sparse_revision() { return LOGOS_PINNED_REV; }

void* logos_sparse_create(const char* config) {
  Sparse* result = nullptr;
  invoke([&] { result = new Sparse(config); });
  return result;
}

void logos_sparse_destroy(void* p) { delete static_cast<Sparse*>(p); }
void logos_sparse_reset(void* p) { static_cast<Sparse*>(p)->entered = false; }

void logos_sparse_parameters(void* p, float* values) {
  const auto& policy = static_cast<Sparse*>(p)->policy;
  std::copy_n(policy.default_position().begin(), 29, values);
  std::copy_n(policy.kp().begin(), 29, values + 29);
  std::copy_n(policy.kd().begin(), 29, values + 58);
}

int logos_sparse_step(void* p, const float* targets, const float* feedback, float* output) {
  return invoke([&] {
    auto& sparse = *static_cast<Sparse*>(p);
    for (std::size_t i = 0; i < 8; ++i) {
      read_frame(sparse.reference.window.frames[i], targets + 36 * i);
    }
    read_frame(sparse.reference.window.previous, targets + 36 * 8);

    wbc::RobotState state;
    std::copy_n(feedback, 29, state.joint_pos.begin());
    std::copy_n(feedback + 29, 29, state.joint_vel.begin());
    std::copy_n(feedback + 58, 4, state.root_quat_wxyz.begin());
    std::copy_n(feedback + 62, 3, state.base_ang_vel_b.begin());
    if (!sparse.entered) {
      sparse.policy.enter(state);
      sparse.entered = true;
    }
    const auto command = sparse.policy.step(state, {});
    if (!command) throw std::runtime_error("Sparse policy returned no control target");
    std::copy_n(command->q_target.begin(), 29, output);
  });
}
}
