// Narrow C ABI for the upstream velocity policy.
#include "wbc/velocity.hpp"
#include "wbc/onnx.hpp"
#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;
struct Velocity {
  wbc::VelocityOnnx inference;
  wbc::VelocityPolicy policy;
  Velocity(const char* config, const char* model)
      : inference(model, wbc::velocity_observation_size(config)), policy(config,inference) {
    if (wbc::velocity_observation_size(config) != 98)
      throw std::invalid_argument("The deployed Velocity policy requires exactly 98 observation values");
    // Warm ONNX before motor ownership, without advancing policy action/phase history.
    inference.run(wbc::VelocityObservation(98, 0.f));
  }
};
wbc::RobotState measured(const float* v) {
  wbc::RobotState s;
  std::copy_n(v,29,s.joint_pos.begin()); std::copy_n(v+29,29,s.joint_vel.begin());
  std::copy_n(v+58,4,s.root_quat_wxyz.begin()); std::copy_n(v+62,3,s.base_ang_vel_b.begin());
  return s;
}
template<class F> int checked(F f) {
  try { f(); error.clear(); return 0; }
  catch(const std::exception& e) { error=e.what(); return -1; }
  catch(...) { error="Unknown native exception"; return -1; }
}
}
extern "C" {
const char* logos_error() { return error.c_str(); }
const char* logos_revision() { return LOGOS_PINNED_REV; }
void* logos_velocity_create(const char* config, const char* model) {
  Velocity* result=nullptr; checked([&]{ result=new Velocity(config,model); }); return result;
}
void logos_velocity_destroy(void* p) { delete static_cast<Velocity*>(p); }
void logos_velocity_enter(void* p, const float* feedback) {
  static_cast<Velocity*>(p)->policy.enter(measured(feedback));
}
int logos_velocity_step(void* p, const float* feedback, const float* axes, float* output) {
  return checked([&]{
    auto& v=*static_cast<Velocity*>(p);
    wbc::Axes input{{{axes[0],axes[1]},{axes[2],axes[3]}}};
    const auto command=v.policy.step(measured(feedback),input);
    if(!command) throw std::runtime_error("Velocity returned no command");
    std::copy(command->q_target.begin(),command->q_target.end(),output);
    std::copy(command->kp.begin(),command->kp.end(),output+29);
    std::copy(command->kd.begin(),command->kd.end(),output+58);
    const auto& obs=v.policy.last_observation();
    if(obs.size()!=98) throw std::runtime_error("Velocity ABI changed");
    std::copy(obs.begin(),obs.end(),output+87);
  });
}
}
