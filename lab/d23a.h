// D23A uses the same padded input, weights and scratch for both pipelines.
class CompactSlopeDiagnostic : public BodyDiagnostic {
 public:
  CompactSlopeDiagnostic(const std::vector<at::Tensor>& weights,
                         const std::vector<at::Tensor>& biases,
                         const std::vector<at::Tensor>& slopes, const std::string& shader,
                         const py::array_t<uint16_t, py::array::c_style>& levels)
      : BodyDiagnostic(weights, biases, slopes, shader, levels, true) {
    @autoreleasepool {
      auto device = queue_.device;
      auto pipeline = CompileKernel(device, library_, @"tensor_compact_slope");
      TORCH_CHECK(pipeline.threadExecutionWidth == 32 &&
                      pipeline.maxTotalThreadsPerThreadgroup >= kTensorGroupThreads,
                  "D23A requires four 32-lane SIMD groups per threadgroup");
      tensor_ = std::make_unique<TensorBody>(
          device, queue_, library_, kPaddedBytes, weights, biases, slopes,
          @"tensor_convolution", kLayers);
      compact_pipeline_ = [pipeline retain];
    }
  }

  ~CompactSlopeDiagnostic() { [compact_pipeline_ release]; }

  py::dict BufferBytes() const {
    py::list layers;
    for (int layer = 0; layer < kLayers; ++layer) {
      py::dict lengths;
      lengths["conv"] = layer + 2;
      lengths["weights"] = tensor_->WeightBytes(layer);
      lengths["TP_affine"] = tensor_->AffineBytes(layer, false);
      lengths["TC_affine"] = tensor_->AffineBytes(layer, true);
      layers.append(lengths);
    }
    py::dict sizes;
    sizes["layers"] = layers;
    sizes["stored_x_per_frame"] = kDenseBytes;
    sizes["working"] = kPaddedBytes;
    sizes["scratch"] = tensor_->Scratch().length;
    return sizes;
  }

  py::tuple Run(const std::string& mode, int frame, bool read, bool audit) const {
    TORCH_CHECK((mode == "TP" || mode == "TC") &&
                    frame >= 0 && static_cast<NSUInteger>(frame) < sources_.count,
                "Invalid D23A condition");
    const bool compact = mode == "TC";
    @autoreleasepool {
      auto x = sources_[frame];
      auto working = buffers_[4];
      Restore(x, working, true);
      if (audit) {
        auto input = Read(working, true, true);
        TORCH_CHECK(std::memcmp(input.data(), x.contents, kDenseBytes) == 0,
                    "D23A working input differs from stored X");
      }

      using Clock = std::chrono::steady_clock;
      const auto begin = Clock::now();
      auto command = [MPSCommandBuffer commandBufferFromCommandQueue:queue_];
      TORCH_CHECK(command, "D23A could not create a command buffer");
      auto root = command.rootCommandBuffer;
      TORCH_CHECK(root, "D23A missing Metal root command buffer");
      auto encoder = [command computeCommandEncoder];
      auto output = tensor_->EncodePrefix(encoder, working, kLayers,
                                          compact ? compact_pipeline_ : nil, compact);
      [encoder endEncoding];
      TORCH_CHECK(command.rootCommandBuffer == root, "D23A Metal root changed");
      [command commit];
      const auto submitted = Clock::now();
      [command waitUntilCompleted];
      const auto completed = Clock::now();
      Check(root);
      const auto gpu_start = root.GPUStartTime;
      const auto gpu_end = root.GPUEndTime;
      TORCH_CHECK(gpu_start > 0 && gpu_end > gpu_start, "D23A invalid GPU span for ", mode);
      auto ms = [](auto duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
      };
      py::dict times;
      times["gpu_span"] = (gpu_end - gpu_start) * 1000;
      times["cpu_total"] = ms(completed - begin);
      times["encode_submit"] = ms(submitted - begin);
      times["wait"] = ms(completed - submitted);
      py::dict stamp;
      stamp["start_s"] = gpu_start;
      stamp["end_s"] = gpu_end;
      stamp["start_ms"] = 0.0;
      stamp["end_ms"] = times["gpu_span"];
      py::list roots;
      roots.append(stamp);

      py::object result = py::none();
      if (read) result = Read(output, true, audit);
      if (audit) {
        if (!read || output != working) Read(working, true, true, false);
        if (!read || output != tensor_->Scratch()) Read(tensor_->Scratch(), true, true, false);
      }
      return py::make_tuple(result, times, roots);
    }
  }

 private:
  static constexpr NSUInteger kLayers = 8;
  std::unique_ptr<TensorBody> tensor_;
  id<MTLComputePipelineState> compact_pipeline_;
};
