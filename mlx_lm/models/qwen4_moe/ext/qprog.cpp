// An MLX primitive that runs a fixed sequence of Metal kernels in one op.
// At decode, MLX spends more time to issue each small kernel than the GPU
// spends to run it; this issues a whole token with one graph node.

#include <array>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mlx/allocator.h"
#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"

namespace nb = nanobind;
namespace mx = mlx::core;

namespace {

struct Step {
  std::string kernel;
  // Buffers 0..n-1: the first n_inputs are read, the others are written.
  std::vector<int> slots;
  int n_inputs;
  // Indices of int scalars, bound after the buffers.
  std::vector<int> scalars;
  std::array<int, 3> grid;
  std::array<int, 3> group;
  // A slot the step must run after (-1: none); the kernel does not read it.
  int after{-1};
  MTL::ComputePipelineState* pipeline{nullptr};
};

struct Spec {
  mx::Shape shape;
  mx::Dtype dtype;
  // An output can take the buffer of this input (-1: none). Its shape is the
  // shape of that input.
  int donor;
};

// Slots: constants, then inputs, then outputs, then temporaries.
struct Program {
  std::string name;
  std::string source;
  std::vector<mx::array> constants;
  int n_inputs;
  std::vector<Spec> outputs;
  std::vector<Spec> temps;
  std::vector<Step> steps;
  std::string copy_kernel;
  MTL::ComputePipelineState* copy_pipeline{nullptr};
  bool ready{false};
};

class KernelProgram : public mx::Primitive {
 public:
  KernelProgram(
      mx::Stream stream, std::shared_ptr<Program> program, std::vector<int> scalars)
      : mx::Primitive(stream),
        program_(std::move(program)),
        scalars_(std::move(scalars)) {}

  void eval_cpu(const std::vector<mx::array>&, std::vector<mx::array>&) override {
    throw std::runtime_error("[KernelProgram] Only the GPU is supported.");
  }

  void eval_gpu(
      const std::vector<mx::array>& inputs, std::vector<mx::array>& outputs) override {
    auto& s = stream();
    auto& d = mx::metal::device(s.device);
    auto& enc = mx::metal::get_command_encoder(s);
    Program& p = *program_;

    if (!p.ready) {
      auto lib = d.get_library(p.name, [&p]() { return p.source; });
      for (auto& st : p.steps) {
        st.pipeline = d.get_kernel(st.kernel, lib);
      }
      p.copy_pipeline = d.get_kernel(p.copy_kernel, lib);
      p.ready = true;
    }

    for (size_t i = 0; i < outputs.size(); i++) {
      auto& out = outputs[i];
      int donor = p.outputs[i].donor;
      if (donor >= 0 && inputs[donor].is_donatable()) {
        out.copy_shared_buffer(inputs[donor]);
        continue;
      }
      out.set_data(mx::allocator::malloc(out.nbytes()));
      if (donor >= 0) {
        // Another array holds the buffer: write to a copy.
        enc.set_compute_pipeline_state(p.copy_pipeline);
        enc.set_input_array(inputs[donor], 0);
        enc.set_output_array(out, 1);
        size_t words = (out.nbytes() + 3) / 4;
        enc.dispatch_threads(MTL::Size(words, 1, 1), MTL::Size(256, 1, 1));
      }
    }

    std::vector<mx::array> temps;
    temps.reserve(p.temps.size());
    for (auto& t : p.temps) {
      mx::array a(t.shape, t.dtype, nullptr, {});
      a.set_data(mx::allocator::malloc(a.nbytes()));
      temps.push_back(std::move(a));
    }

    int nc = p.constants.size();
    int ni = nc + p.n_inputs;
    int no = ni + outputs.size();
    for (auto& st : p.steps) {
      enc.set_compute_pipeline_state(st.pipeline);
      int n = st.slots.size();
      auto get = [&](int slot) -> const mx::array& {
        return slot < nc ? p.constants[slot]
            : slot < ni ? inputs[slot - nc]
            : slot < no ? outputs[slot - ni]
                        : temps[slot - no];
      };
      if (st.after >= 0) {
        enc.set_input_array(get(st.after), 30);
      }
      for (int i = 0; i < n; i++) {
        int slot = st.slots[i];
        if (i < st.n_inputs) {
          enc.set_input_array(get(slot), i);
        } else {
          if (slot < ni) {
            throw std::runtime_error("[KernelProgram] A step writes to an input.");
          }
          mx::array& a = slot < no ? outputs[slot - ni] : temps[slot - no];
          enc.set_output_array(a, i);
        }
      }
      for (size_t j = 0; j < st.scalars.size(); j++) {
        int v = scalars_[st.scalars[j]];
        enc.set_bytes(v, n + j);
      }
      enc.dispatch_threads(
          MTL::Size(st.grid[0], st.grid[1], st.grid[2]),
          MTL::Size(st.group[0], st.group[1], st.group[2]));
    }
    enc.add_temporaries(std::move(temps));
  }

  DEFINE_NAME(KernelProgram)

 private:
  std::shared_ptr<Program> program_;
  std::vector<int> scalars_;
};

using SpecT = std::tuple<std::vector<int>, mx::Dtype, int>;
using StepT = std::tuple<
    std::string,
    std::vector<int>,
    int,
    std::vector<int>,
    std::tuple<int, int, int>,
    std::tuple<int, int, int>,
    int>;

std::vector<Spec> to_specs(const std::vector<SpecT>& specs) {
  std::vector<Spec> out;
  for (auto& [shape, dtype, donor] : specs) {
    out.push_back({mx::Shape(shape.begin(), shape.end()), dtype, donor});
  }
  return out;
}

} // namespace

NB_MODULE(_qprog, m) {
  nb::class_<Program>(m, "Program");

  m.def(
      "make_program",
      [](std::string name,
         std::string source,
         std::vector<mx::array> constants,
         int n_inputs,
         std::vector<SpecT> outputs,
         std::vector<SpecT> temps,
         std::vector<StepT> steps,
         std::string copy_kernel) {
        auto p = std::make_shared<Program>();
        p->name = std::move(name);
        p->source = std::move(source);
        p->constants = std::move(constants);
        // A step binds the buffers of the constants: they must have data.
        mx::eval(p->constants);
        p->n_inputs = n_inputs;
        p->outputs = to_specs(outputs);
        p->temps = to_specs(temps);
        p->copy_kernel = std::move(copy_kernel);
        for (auto& [kernel, slots, n_in, scalars, grid, group, after] : steps) {
          Step st;
          st.kernel = kernel;
          st.slots = slots;
          st.n_inputs = n_in;
          st.scalars = scalars;
          st.grid = {std::get<0>(grid), std::get<1>(grid), std::get<2>(grid)};
          st.group = {std::get<0>(group), std::get<1>(group), std::get<2>(group)};
          st.after = after;
          p->steps.push_back(std::move(st));
        }
        return p;
      });

  m.def(
      "run",
      [](std::shared_ptr<Program> p,
         std::vector<mx::array> inputs,
         std::vector<int> scalars) {
        if ((int)inputs.size() != p->n_inputs) {
          throw std::invalid_argument("[KernelProgram] Wrong number of inputs.");
        }
        std::vector<mx::Shape> shapes;
        std::vector<mx::Dtype> dtypes;
        for (auto& o : p->outputs) {
          shapes.push_back(o.donor >= 0 ? inputs[o.donor].shape() : o.shape);
          dtypes.push_back(o.donor >= 0 ? inputs[o.donor].dtype() : o.dtype);
        }
        auto stream = mx::default_stream(mx::default_device());
        return mx::array::make_arrays(
            std::move(shapes),
            dtypes,
            std::make_shared<KernelProgram>(stream, p, std::move(scalars)),
            inputs);
      });
}
