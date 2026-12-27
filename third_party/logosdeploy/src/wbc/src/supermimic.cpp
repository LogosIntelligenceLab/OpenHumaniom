#include "wbc/supermimic.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace wbc {
namespace {
using Quat = std::array<float,4>;
Quat normalize(Quat q) {
  float n=0;
  for(float v:q) n+=v*v;
  if(!std::isfinite(n)||n<1e-12f)throw std::invalid_argument("Invalid SuperMimic quaternion");
  for(float& v:q)v/=std::sqrt(n);
  return q;
}
std::array<float,3> inverse_rotate(Quat q,std::array<float,3> v) {
  q=normalize(q);
  const std::array<float,3> u{-q[1],-q[2],-q[3]};
  const auto cross=[](auto a,auto b){return std::array<float,3>{
    a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]};};
  const auto t=cross(u,v),s=cross(u,t);
  for(int i=0;i<3;++i)v[i]+=2*(q[0]*t[i]+s[i]);
  return v;
}
template<class T> void append(std::vector<float>& out,const T& values) {
  out.insert(out.end(),values.begin(),values.end());
}
void finite(float value) {
  if(!std::isfinite(value))throw std::invalid_argument("Nonfinite SuperMimic value");
}
}  // namespace

const std::array<const char*,29>& supermimic_joint_names() {
  static const std::array<const char*,29> names{
    "left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint",
    "left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint",
    "right_hip_pitch_joint","right_hip_roll_joint","right_hip_yaw_joint",
    "right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint",
    "waist_yaw_joint","waist_roll_joint","waist_pitch_joint",
    "left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint",
    "left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint",
    "left_wrist_yaw_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint",
    "right_shoulder_yaw_joint","right_elbow_joint","right_wrist_roll_joint",
    "right_wrist_pitch_joint","right_wrist_yaw_joint"};
  return names;
}

std::string supermimic_input_name(const std::string& manifest) {
  const auto name=YAML::LoadFile(manifest)["observation_input"].as<std::string>("policy");
  if(name!="policy"&&name!="obs")throw std::invalid_argument("Unknown SuperMimic observation input");
  return name;
}
int supermimic_future_offset(const std::string& manifest) {
  const auto offset=YAML::LoadFile(manifest)["future_offset"].as<int>(0);
  if(offset!=0&&offset!=1)throw std::invalid_argument("Invalid SuperMimic future offset");
  return offset;
}

SuperMimicMotion::SuperMimicMotion(const std::string& path,int future_stride,int future_offset)
    :future_stride_(future_stride),future_offset_(future_offset) {
  if(future_offset!=0&&future_offset!=1)throw std::invalid_argument("Invalid motion future offset");
  if(future_stride!=1&&future_stride!=5)throw std::invalid_argument("Invalid motion future stride");
  std::ifstream in(path);
  std::string magic;int rate=0;std::size_t count=0;
  if(!(in>>magic>>rate>>count)||magic!="supermimic_motion_v1"||rate!=50||count<2||count>10'000'000)
    throw std::invalid_argument("Invalid SuperMimic motion header");
  for(const auto* expected:supermimic_joint_names()) {
    std::string name;
    if(!(in>>name)||name!=expected)throw std::invalid_argument("SuperMimic motion joint order changed");
  }
  frames_.resize(count);
  for(auto& frame:frames_) {
    auto read=[&](auto& values){for(float& v:values){
      if(!(in>>v))throw std::invalid_argument("Truncated SuperMimic motion");
      finite(v);}};
    read(frame.root_pos_w);read(frame.root_quat_wxyz);read(frame.joint_pos);
    read(frame.root_lin_vel_w);read(frame.root_ang_vel_w);read(frame.joint_vel);
    frame.root_quat_wxyz=normalize(frame.root_quat_wxyz);
  }
  std::string trailing;
  if(in>>trailing)throw std::invalid_argument("Trailing SuperMimic motion data");
}

std::optional<SuperMimicWindow> SuperMimicMotion::sample_supermimic() {
  if(frame_>=frames_.size())return std::nullopt;
  SuperMimicWindow window;
  window.generation=generation_;
  window.current=frames_[frame_];
  window.after_future=frames_[std::min(frame_+future_offset_+10*future_stride_,frames_.size()-1)];
  window.holding=future_offset_&&frame_==frames_.size()-1;
  for(std::size_t i=0;i<10;++i)window.frames[i]=frames_[std::min(frame_+future_offset_+i*future_stride_,frames_.size()-1)];
  // Match the standalone runner's terminal static_clip, retaining observation history.
  if(window.holding)for(auto& frame:window.frames) {
    frame.joint_vel.fill(0);frame.root_lin_vel_w.fill(0);frame.root_ang_vel_w.fill(0);
  }
  return window;
}

SuperMimicPolicy::SuperMimicPolicy(const std::string& path,const std::string& model,
                                 SuperMimicReferenceSource& reference)
    :reference_(reference),input_name_(supermimic_input_name(path)),
     model_(model,{{input_name_,930},{"goal",680}},{{"action",29}}) {
  const auto cfg=YAML::LoadFile(path);
  if(cfg["anchor_obs"].as<bool>()||cfg["control_hz"].as<int>()!=50||
     cfg["input_shapes"][input_name_].as<std::vector<int>>()!=std::vector<int>{1,930}||
     cfg["input_shapes"]["goal"].as<std::vector<int>>()!=std::vector<int>{1,680}||
     cfg["output_shape"].as<std::vector<int>>()!=std::vector<int>{1,29}||
     !cfg["network_includes_normalization"].as<bool>())
    throw std::invalid_argument("SuperMimic observation contract changed");
  deploy_core_runtime_=cfg["deploy_core_runtime"].as<bool>(false);
  if(deploy_core_runtime_) {
    max_tilt_error_=cfg["max_tilt_error_rad"].as<float>(.35f);
    max_vel_frac_=cfg["max_vel_frac"].as<float>(.8f);
    max_abs_action_=cfg["max_abs_action"].as<float>(50.f);
    for(float value:{max_tilt_error_,max_vel_frac_,max_abs_action_})
      if(!std::isfinite(value)||value<=0)throw std::invalid_argument("Invalid SuperMimic safety threshold");
  }
  clamp_torque_=cfg["clamp_torque"].as<bool>(true);
  torque_clamp_factor_=cfg["torque_clamp_factor"].as<float>(1.5f);
  if(!std::isfinite(torque_clamp_factor_)||torque_clamp_factor_<=0)
    throw std::invalid_argument("Invalid SuperMimic torque clamp factor");
  if(cfg["joint_names"].size()!=29)throw std::invalid_argument("SuperMimic joint count changed");
  for(std::size_t i=0;i<29;++i) {
    const std::string name=supermimic_joint_names()[i];
    if(cfg["joint_names"][i].as<std::string>()!=name)
      throw std::invalid_argument("SuperMimic joint order changed");
    const auto joint=cfg["joints"][name];
    defaults_[i]=joint["default_pos"].as<float>();kp_[i]=joint["kp"].as<float>();
    kd_[i]=joint["kd"].as<float>();scale_[i]=joint["action_scale"].as<float>();
    for(float v:{defaults_[i],kp_[i],kd_[i],scale_[i]})finite(v);
    if(kp_[i]<=0||kd_[i]<=0||scale_[i]<=0)
      throw std::invalid_argument("Invalid SuperMimic gains/scales");
    if(deploy_core_runtime_) {
      velocity_limits_[i]=joint["velocity_limit"].as<float>();
      if(!std::isfinite(velocity_limits_[i])||velocity_limits_[i]<=0)
        throw std::invalid_argument("Invalid SuperMimic velocity limit");
    }
    if(clamp_torque_) {
      effort_limits_[i]=joint["effort_limit"].as<float>();
      if(!std::isfinite(effort_limits_[i])||effort_limits_[i]<=0||
         !std::isfinite(torque_clamp_factor_*effort_limits_[i]))
        throw std::invalid_argument("Invalid SuperMimic effort limit");
    }
  }
  observation_.reserve(930);goal_.reserve(680);
}

std::array<float,93> SuperMimicPolicy::observe(const RobotState& state) const {
  std::array<float,93> out{};
  for(std::size_t i=0;i<29;++i){out[i]=state.joint_pos[i]-defaults_[i];out[29+i]=state.joint_vel[i];}
  const auto g=inverse_rotate(state.root_quat_wxyz,{0,0,-1});
  std::copy(state.base_ang_vel_b.begin(),state.base_ang_vel_b.end(),out.begin()+58);
  std::copy(g.begin(),g.end(),out.begin()+61);
  std::copy(last_action_.begin(),last_action_.end(),out.begin()+64);
  for(float v:out)finite(v);
  return out;
}
void SuperMimicPolicy::reset_history(const RobotState& state) {
  last_action_.fill(0);
  history_.fill(observe(state));
}
void SuperMimicPolicy::enter(const RobotState& state) {
  safety_orientation_.reset();abort_reason_.clear();last_window_.reset();
  reference_.reset();
  // Validate the new runtime state in step before constructing its history.
  if(!deploy_core_runtime_)reset_history(state);
  hold_=state.joint_pos;paused_=true;
}
std::optional<Command> SuperMimicPolicy::step(const RobotState& state,const Axes&) {
  if(!abort_reason_.empty())return std::nullopt;
  auto window=reference_.sample_supermimic();
  const bool missing=!window;
  if(missing&&deploy_core_runtime_&&last_window_)window=last_window_;
  Command command;command.kp=kp_;command.kd=kd_;
  if(!window) {
    if(!paused_)hold_=state.joint_pos;
    paused_=true;command.q_target=hold_;return command;
  }
  safety_orientation_ = window->current?window->current->root_quat_wxyz:window->frames[0].root_quat_wxyz;
  if(deploy_core_runtime_) {
    auto abort=[&](const std::string& reason)->std::optional<Command>{abort_reason_=reason;return std::nullopt;};
    double norm=0;
    for(float value:state.root_quat_wxyz){if(!std::isfinite(value))return abort("supermimic_nonfinite_imu");norm+=double(value)*value;}
    for(float value:state.base_ang_vel_b)if(!std::isfinite(value))return abort("supermimic_nonfinite_imu");
    if(std::abs(std::sqrt(norm)-1.)>.05)return abort("supermimic_imu_norm");
    const auto tilt=gravity_orientation_error(state.root_quat_wxyz,*safety_orientation_);
    if(!tilt||*tilt>max_tilt_error_)return abort("supermimic_tilt_error");
    for(std::size_t i=0;i<29;++i) {
      if(!std::isfinite(state.joint_pos[i])||!std::isfinite(state.joint_vel[i]))return abort("supermimic_nonfinite_state");
      if(std::abs(state.joint_vel[i])>max_vel_frac_*velocity_limits_[i])return abort("supermimic_joint_velocity");
    }
  }
  if((deploy_core_runtime_?!last_window_:paused_)||generation_!=window->generation)reset_history(state);
  generation_=window->generation;paused_=deploy_core_runtime_&&(missing||window->holding);
  last_window_=window;
  std::move(history_.begin()+1,history_.end(),history_.begin());
  history_.back()=observe(state);
  observation_.clear();
  std::size_t start=0;
  for(const std::size_t size:{29u,29u,3u,3u,29u}) {
    for(const auto& h:history_)observation_.insert(observation_.end(),h.begin()+start,h.begin()+start+size);
    start+=size;
  }
  goal_.clear();
  for(const auto& frame:window->frames) {
    for(std::size_t j=0;j<29;++j)goal_.push_back(frame.joint_pos[j]-defaults_[j]);
    append(goal_,frame.joint_vel);
    const auto q=normalize(frame.root_quat_wxyz);
    append(goal_,inverse_rotate(q,{0,0,-1}));
    append(goal_,inverse_rotate(q,frame.root_ang_vel_w));
    const float yaw=std::atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]*q[2]+q[3]*q[3]));
    append(goal_,inverse_rotate({std::cos(yaw*.5f),0,0,std::sin(yaw*.5f)},frame.root_lin_vel_w));
    goal_.push_back(frame.root_pos_w[2]);
  }
  for(float v:goal_)finite(v);
  const auto output=model_.run({{input_name_,observation_},{"goal",goal_}})[0].values;
  if(deploy_core_runtime_)for(float value:output) {
    if(!std::isfinite(value)||std::abs(value)>max_abs_action_) {
      abort_reason_="supermimic_action_magnitude";return std::nullopt;
    }
  }
  for(std::size_t i=0;i<29;++i) {
    finite(output[i]);last_action_[i]=output[i]; // History keeps the raw network action.
    command.q_target[i]=defaults_[i]+scale_[i]*output[i];finite(command.q_target[i]);
    if(clamp_torque_) {
      // Match DeployCore.targets: dq_des=0, tau_ff=0; clamp targets using measured q/dq.
      const float tau=torque_clamp_factor_*effort_limits_[i];
      const float lo=state.joint_pos[i]+(-tau+kd_[i]*state.joint_vel[i])/kp_[i];
      const float hi=state.joint_pos[i]+( tau+kd_[i]*state.joint_vel[i])/kp_[i];
      finite(lo);finite(hi);
      command.q_target[i]=std::clamp(command.q_target[i],lo,hi);
    }
  }
  hold_=command.q_target;
  if(!missing)reference_.advance();
  return command;
}
}  // namespace wbc
