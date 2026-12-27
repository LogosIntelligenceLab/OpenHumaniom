#pragma once
#include <memory>
#include <string>
#include <utility>
#include <vector>
namespace robot::common {
struct Tensor {
  std::string name;
  std::vector<float> values;
};

// Runs the pinned ONNX artifacts directly through the native ONNX Runtime
// C++ API. Model names, sizes, and float32 types are verified at startup.
class OnnxModel {
 public:
  OnnxModel(const std::string& path,
            const std::vector<std::pair<std::string, std::size_t>>& inputs,
            const std::vector<std::pair<std::string, std::size_t>>& outputs,
            int default_threads = 1);
  ~OnnxModel();
  OnnxModel(const OnnxModel&) = delete;
  OnnxModel& operator=(const OnnxModel&) = delete;
  std::vector<Tensor> run(const std::vector<Tensor>& inputs);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace robot::common
