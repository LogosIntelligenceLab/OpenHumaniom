#include "wbc/sparse.hpp"
#include "wbc/onnx.hpp"
#include "wbc/supermimic.hpp"

#include <Eigen/Geometry>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>

namespace wbc {
namespace {
using V3=Eigen::Vector3d;
using M3=Eigen::Matrix3d;
using Q4=Eigen::Quaterniond;
using Specs=std::vector<std::pair<std::string,std::size_t>>;
Q4 quat(const RootOrientation& values) {
  Q4 q(values[0],values[1],values[2],values[3]);
  if(!q.coeffs().allFinite()||q.norm()<1e-8)throw std::invalid_argument("Invalid Sparse root orientation");
  return q.normalized();
}
V3 vec(const std::array<float,3>& value) { return V3(value[0],value[1],value[2]); }
V3 vector(const YAML::Node& node) {
  const auto v=node.as<std::vector<double>>();
  if(v.size()!=3)throw std::invalid_argument("Sparse FK vector must have three components");
  V3 result(v[0],v[1],v[2]);
  if(!result.allFinite())throw std::invalid_argument("Nonfinite Sparse FK vector");
  return result;
}
Q4 quaternion(const YAML::Node& node) {
  const auto v=node.as<std::vector<float>>();
  if(v.size()!=4)throw std::invalid_argument("Sparse FK quaternion must have four components");
  return quat({v[0],v[1],v[2],v[3]});
}
std::size_t joint_index(const std::string& name) {
  const auto& names=supermimic_joint_names();
  const auto item=std::find_if(names.begin(),names.end(),[&](const char* n){return name==n;});
  if(item==names.end())throw std::invalid_argument("Unknown Sparse joint: "+name);
  return item-names.begin();
}
Specs specs(const YAML::Node& cfg,const char* group) {
  Specs result;
  for(const auto& term:cfg["deployment"][group])result.emplace_back(term["name"].as<std::string>(),term["size"].as<std::size_t>());
  if(result.empty())throw std::invalid_argument("Missing Sparse ONNX metadata");
  return result;
}
template <class T,std::size_t N> void push(std::array<T,N>& history,const T& value) {
  for(std::size_t i=N-1;i>0;--i)history[i]=history[i-1];
  history[0]=value;
}
template <class T> void append(std::vector<float>& out,const T& values) {
  out.insert(out.end(),values.begin(),values.end());
}
double heading(const Q4& q) {
  const auto r=q.toRotationMatrix();
  return std::atan2(r(1,0),r(0,0));
}
struct Pose { V3 p=V3::Zero(); M3 r=M3::Identity(); };
struct Link {
  std::string name;
  std::size_t parent=0;
  int joint=-1;
  V3 position=V3::Zero(),axis=V3::UnitX(),anchor=V3::Zero();
  M3 rotation=M3::Identity();
  double reference=0;
};
void pose_values(std::vector<float>& out,const V3& position,const M3& rotation) {
  for(int i=0;i<3;++i)out.push_back(position[i]);
  for(int row=0;row<2;++row)for(int col=0;col<3;++col)out.push_back(rotation(row,col));
}
}  // namespace

struct SparsePolicy::Impl {
  SparseReferenceSource& source;
  SparseRootMode mode;
  YAML::Node cfg;
  Specs inputs,outputs;
  std::string command_input;
  OnnxModel model;
  std::vector<Link> links;
  std::vector<std::size_t> targets,ends;
  std::array<std::size_t,kG1Joints> mapping{};
  Joints defaults{},kp{},kd{},scale{},last{},hold{};
  std::array<std::array<float,3>,17> angular{},gravity{};
  std::array<Joints,17> positions{},velocities{};
  std::array<Joints,3> actions{};
  std::vector<float> command_obs,policy_obs,feedback_obs,raw_action;
  Q4 alignment=Q4::Identity();
  std::uint64_t generation=0;
  bool paused=true,entered=false,first_step=true;
  double inference_ms=0;
  std::optional<RootOrientation> safety;

  Impl(const std::string& yaml,SparseReferenceSource& reference,SparseRootMode root_mode)
      :source(reference),mode(root_mode),cfg(YAML::LoadFile(yaml)),inputs(specs(cfg,"inputs")),
       outputs(specs(cfg,"outputs")),
       model((std::filesystem::path(yaml).parent_path()/cfg["model_path"].as<std::string>()).string(),inputs,outputs) {
    command_input=cfg["observation"]["sparse_command"]?"sparse_command":"command";
    const Specs expected{{command_input,360},{"policy",535},{"feedback",288}};
    auto ordered=inputs,wanted=expected;std::sort(ordered.begin(),ordered.end());std::sort(wanted.begin(),wanted.end());
    if(ordered!=wanted)throw std::invalid_argument("Unsupported Sparse input contract");
    const auto names=cfg["policy_joint_names"].as<std::vector<std::string>>();
    const auto scales=cfg["action_scale"].as<std::vector<float>>();
    if(names.size()!=kG1Joints||scales.size()!=kG1Joints)throw std::invalid_argument("Sparse action size changed");
    if(cfg["joint_names_simulation"].as<std::vector<std::string>>()!=names)
      throw std::invalid_argument("Sparse proprioception and action joint orders differ");
    std::array<bool,kG1Joints> seen{};
    for(std::size_t i=0;i<kG1Joints;++i) {
      const auto j=joint_index(names[i]);
      if(seen[j])throw std::invalid_argument("Duplicate Sparse policy joint");
      seen[j]=true;mapping[i]=j;scale[i]=scales[i];
      defaults[j]=cfg["default_joint_pos"][names[i]].as<float>();
      auto gain=[&](const char* key) {
        float value=0;int count=0;
        for(auto item:cfg[key])if(std::regex_match(names[i],std::regex(item.first.as<std::string>()))) {
          value=item.second.as<float>();++count;
        }
        if(count!=1||!std::isfinite(value)||value<0)throw std::invalid_argument("Ambiguous Sparse gain");
        return value;
      };
      kp[j]=gain("joint_kp");kd[j]=gain("joint_kd");
      if(!std::isfinite(defaults[j])||!std::isfinite(scale[i]))throw std::invalid_argument("Invalid Sparse action parameter");
    }
    if(std::find(outputs.begin(),outputs.end(),std::make_pair(std::string("action"),std::size_t(29)))==outputs.end())
      throw std::invalid_argument("Sparse action output missing");
    const auto fk=YAML::LoadFile((std::filesystem::path(yaml).parent_path()/cfg["deployment"]["kinematics"].as<std::string>()).string());
    if(fk["root"].as<std::string>()!="pelvis")throw std::invalid_argument("Sparse FK root must be pelvis");
    links.push_back(Link{});links[0].name="pelvis";
    std::map<std::string,std::size_t> ids{{"pelvis",0}};
    for(const auto& node:fk["links"]) {
      Link link;link.name=node["name"].as<std::string>();
      const auto parent=ids.find(node["parent"].as<std::string>());
      if(parent==ids.end()||ids.count(link.name))throw std::invalid_argument("Invalid Sparse FK topology");
      link.parent=parent->second;link.position=vector(node["position"]);link.rotation=quaternion(node["quaternion"]).toRotationMatrix();
      if(node["joint"]) {
        link.joint=static_cast<int>(joint_index(node["joint"].as<std::string>()));
        link.axis=vector(node["axis"]);link.anchor=vector(node["anchor"]);link.reference=node["reference"].as<double>();
        if(std::abs(link.axis.norm()-1)>1e-5||!std::isfinite(link.reference))throw std::invalid_argument("Invalid Sparse FK hinge");
      }
      ids[link.name]=links.size();links.push_back(link);
    }
    const std::vector<int> future{-8,-4,-2,0,1,2,3,4};
    auto bodies=[&](const char* group,const char* name,const char* target,std::size_t count) {
      const auto terms=cfg["observation"][group];const auto term=terms[name];
      if(terms.size()!=1||!term||term["_target_"].as<std::string>()!=target||
         term["body_order"].as<std::string>()!="given"||term["future_steps"].as<std::vector<int>>()!=future)
        throw std::invalid_argument("Sparse body observation contract changed");
      std::vector<std::size_t> result;
      for(const auto& body:term["body_names"].as<std::vector<std::string>>())result.push_back(ids.at(body));
      if(result.size()!=count||std::set<std::size_t>(result.begin(),result.end()).size()!=count)
        throw std::invalid_argument("Sparse body count changed");
      return result;
    };
    targets=bodies(command_input.c_str(),"sparse_pose","mimic_lite.sparse_body_pose",5);
    ends=bodies("feedback","sparse_error","mimic_lite.sparse_body_error",4);
    const std::vector<std::string> terms{"root_ang_vel_history","projected_gravity_history","joint_pos_history","joint_vel_history","prev_actions"};
    const auto policy=cfg["observation"]["policy"];
    if(policy.size()!=terms.size())throw std::invalid_argument("Sparse proprioception contract changed");
    std::size_t i=0;
    for(auto term:policy) {
      const auto& name=terms[i++];
      if(term.first.as<std::string>()!=name||term.second["_target_"].as<std::string>()!="mimic_lite."+name)
        throw std::invalid_argument("Sparse proprioception order changed");
      if(name=="prev_actions") {
        if(term.second["steps"].as<int>()!=3)throw std::invalid_argument("Sparse action history changed");
      }else if(term.second["history_steps"].as<std::vector<int>>()!=std::vector<int>{0,1,2,3,4,8,16})
        throw std::invalid_argument("Sparse history steps changed");
    }
  }

  std::vector<Pose> fk(const Joints& q) const {
    std::vector<Pose> poses(links.size());
    for(std::size_t i=1;i<links.size();++i) {
      const auto& link=links[i];M3 r=link.rotation;V3 p=link.position;
      if(link.joint>=0) {
        if(!std::isfinite(q[link.joint]))throw std::invalid_argument("Nonfinite Sparse FK joint");
        r=link.rotation*Eigen::AngleAxisd(q[link.joint]-link.reference,link.axis).toRotationMatrix();
        p+=(link.rotation-r)*link.anchor;
      }
      poses[i].p=poses[link.parent].p+poses[link.parent].r*p;
      poses[i].r=poses[link.parent].r*r;
    }
    return poses;
  }

  void history(const RobotState& state,bool reset) {
    const V3 g=quat(state.root_quat_wxyz).conjugate()*V3(0,0,-1);
    std::array<float,3> grav{float(g.x()),float(g.y()),float(g.z())};
    Joints p{},v{};
    for(std::size_t i=0;i<kG1Joints;++i) {p[i]=state.joint_pos[mapping[i]];v[i]=state.joint_vel[mapping[i]];}
    if(reset) {
      angular.fill(state.base_ang_vel_b);gravity.fill(grav);positions.fill(p);velocities.fill(v);
      for(auto& frame:actions)frame.fill(0);
      last.fill(0);
    }else {
      push(angular,state.base_ang_vel_b);push(gravity,grav);push(positions,p);push(velocities,v);push(actions,last);
    }
  }

  void start(const RobotState& state,const SparseReferenceWindow& window) {
    if(mode==SparseRootMode::global&&!state.root_pos_w)throw std::invalid_argument("Sparse Global requires measured root world position");
    alignment=mode==SparseRootMode::relocate?
      Q4(Eigen::AngleAxisd(heading(quat(state.root_quat_wxyz))-heading(quat(window.frames[3].root_quat_wxyz)),V3::UnitZ())):Q4::Identity();
    generation=window.generation;hold=state.joint_pos;history(state,true);entered=true;first_step=true;
  }

  void observe(const RobotState& state,const SparseReferenceWindow& window) {
    if(mode==SparseRootMode::global&&(!state.root_pos_w||!vec(*state.root_pos_w).allFinite()))
      throw std::invalid_argument("Sparse Global requires finite measured root position");
    const M3 inverse=quat(state.root_quat_wxyz).toRotationMatrix().transpose();
    // Training starts each new sequence at its current root, then uses t-1.
    // enter() also builds observations, so consume this flag only after inference.
    const auto& anchor_frame=first_step?window.frames[3]:window.previous;
    const V3 anchor=mode==SparseRootMode::global?vec(*state.root_pos_w):alignment*vec(anchor_frame.root_pos_w);
    const auto actual=fk(state.joint_pos);
    command_obs.clear();feedback_obs.clear();policy_obs.clear();
    for(const auto& frame:window.frames) {
      const auto reference=fk(frame.joint_pos);
      const Q4 root=alignment*quat(frame.root_quat_wxyz);
      const V3 position=alignment*vec(frame.root_pos_w);
      auto target=[&](std::size_t body) {
        Pose result;result.p=inverse*(position+root*reference[body].p-anchor);
        result.r=inverse*root.toRotationMatrix()*reference[body].r;return result;
      };
      for(auto body:targets) {const auto pose=target(body);pose_values(command_obs,pose.p,pose.r);}
      for(auto body:ends) {
        const auto pose=target(body);
        pose_values(feedback_obs,pose.p-actual[body].p,pose.r*actual[body].r.transpose());
      }
    }
    constexpr std::array<std::size_t,7> steps{0,1,2,3,4,8,16};
    for(auto i:steps)append(policy_obs,angular[i]);
    for(auto i:steps)append(policy_obs,gravity[i]);
    for(auto i:steps)append(policy_obs,positions[i]);
    for(auto i:steps)append(policy_obs,velocities[i]);
    for(const auto& frame:actions)append(policy_obs,frame);
    const Q4 q=alignment*quat(window.frames[3].root_quat_wxyz);
    safety=RootOrientation{float(q.w()),float(q.x()),float(q.y()),float(q.z())};
  }
};

SparsePolicy::SparsePolicy(const std::string& yaml,SparseReferenceSource& reference,SparseRootMode mode)
    :impl_(std::make_unique<Impl>(yaml,reference,mode)) {}
SparsePolicy::~SparsePolicy()=default;
const Joints& SparsePolicy::default_position() const {return impl_->defaults;}
const Joints& SparsePolicy::kp() const {return impl_->kp;}
const Joints& SparsePolicy::kd() const {return impl_->kd;}
bool SparsePolicy::can_enter() {
  const auto window=impl_->source.sample_sparse();
  return window&&!window->holding;
}
void SparsePolicy::enter(const RobotState& state) {
  const auto window=impl_->source.sample_sparse();
  // Core checks freshness via can_enter. A fresh lookahead can become a hold
  // between those two clock reads; retain that window instead of aborting WBC.
  if(!window)throw std::runtime_error("Sparse reference unavailable on entry");
  impl_->start(state,*window);impl_->paused=false;impl_->observe(state,*window);
}
std::optional<Command> SparsePolicy::step(const RobotState& state,const Axes&) {
  auto& p=*impl_;const auto window=p.source.sample_sparse();
  Command command;command.kp=p.kp;command.kd=p.kd;
  if(!window) {p.paused=true;command.q_target=p.hold;return command;}
  if(!p.entered||p.generation!=window->generation)p.start(state,*window);
  p.paused=false;p.history(state,false);p.observe(state,*window);
  std::vector<Tensor> inputs;
  for(const auto& [name,size]:p.inputs) {
    const auto& values=name==p.command_input?p.command_obs:name=="policy"?p.policy_obs:p.feedback_obs;
    if(values.size()!=size||!std::all_of(values.begin(),values.end(),[](float v){return std::isfinite(v);}))
      throw std::runtime_error("Invalid Sparse observation");
    inputs.push_back({name,values});
  }
  const auto inference_start=std::chrono::steady_clock::now();
  const auto outputs=p.model.run(inputs);
  p.inference_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-inference_start).count();
  for(const auto& output:outputs)if(output.name=="action")p.raw_action=output.values;
  for(std::size_t i=0;i<kG1Joints;++i) {
    const float a=p.raw_action[i];
    if(!std::isfinite(a))throw std::runtime_error("Nonfinite Sparse action");
    p.last[i]=a;command.q_target[p.mapping[i]]=p.defaults[p.mapping[i]]+p.scale[i]*a;
  }
  p.first_step=false;p.hold=command.q_target;return command;
}
std::optional<RootOrientation> SparsePolicy::safety_orientation() const {return impl_->safety;}
bool SparsePolicy::paused() const {return impl_->paused;}
const std::vector<float>& SparsePolicy::command_observation() const {return impl_->command_obs;}
const std::vector<float>& SparsePolicy::policy_observation() const {return impl_->policy_obs;}
const std::vector<float>& SparsePolicy::feedback_observation() const {return impl_->feedback_obs;}
const std::vector<float>& SparsePolicy::action() const {return impl_->raw_action;}
double SparsePolicy::inference_ms() const {return impl_->inference_ms;}

}  // namespace wbc
