// The D22A bridge reuses the D21A input, buffer geometry and border audits.
class SlopeDiagnostic : public BodyDiagnostic {
 public:
  SlopeDiagnostic(const std::vector<at::Tensor>& weights, const std::vector<at::Tensor>& biases,
                  const std::vector<at::Tensor>& slopes, const std::string& shader,
                  const py::array_t<uint16_t, py::array::c_style>& levels)
      : BodyDiagnostic(weights, biases, slopes, shader, levels, true), slopes_(slopes) {
    @autoreleasepool {
      auto device = queue_.device;
      auto bias = CompileKernel(device, library_, @"tensor_conv_bias");
      auto scalar = CompileKernel(device, library_, @"tensor_scalar_slope");
      for (id<MTLComputePipelineState> pipeline : @[bias, scalar]) {
        TORCH_CHECK(pipeline.threadExecutionWidth == 32 &&
                        pipeline.maxTotalThreadsPerThreadgroup >= kTensorGroupThreads,
                    "D22A requires four 32-lane SIMD groups per threadgroup");
      }
      tensor_pipelines_ = [@[bias, scalar] retain];
      tensor_ = std::make_unique<TensorBody>(
          device, queue_, library_, kPaddedBytes, weights, biases, slopes);

      auto dense = buffers_[3];
      auto output = buffers_[5];
      Graph runtime(weights, biases, slopes, true, false, GraphSegment::kFull, 1, 1 + kLayers,
                    Composition::kPReLU, true);
      auto executable = runtime.Compile(device);
      TORCH_CHECK(executable, "D22A slope-input graph compilation failed");
      auto slope_buffers = [NSMutableArray array];
      auto slope_data = [NSMutableArray array];
      for (int layer = 0; layer < kLayers; ++layer) {
        auto buffer = Allocate(device, kPixelBytes, MTLResourceStorageModeShared);
        [slope_buffers addObject:buffer];
        [slope_data addObject:Wrap(buffer, @[@1, @1, @1, @64])];
      }
      graph_slope_buffers_ = [slope_buffers copy];
      auto feeds = runtime.OrderFeeds(executable, Wrap(dense, Shape()), slope_data);
      runtime_graph_ = [@[executable, feeds, @[Wrap(output, Shape())]] retain];
      bias_graph_ = [Part(Build(device, weights, biases, slopes, 1, 1 + kLayers,
                                Composition::kBias), dense, output) retain];
      constant_graph_ = [Part(Build(device, weights, biases, slopes, 1, 1 + kLayers,
                                    Composition::kPReLU), dense, output) retain];
    }
  }

  ~SlopeDiagnostic() {
    [constant_graph_ release];
    [bias_graph_ release];
    [runtime_graph_ release];
    [graph_slope_buffers_ release];
    [tensor_pipelines_ release];
  }

  py::tuple Run(const std::string& mode, int frame, bool read, bool audit, float scalar) const {
    const bool tensor = mode == "TB" || mode == "TS" || mode == "TU" || mode == "TP";
    TORCH_CHECK((tensor || mode == "GB" || mode == "GU" || mode == "GR" || mode == "GP") &&
                    frame >= 0 && static_cast<NSUInteger>(frame) < sources_.count &&
                    (scalar == 1.0f || (mode == "TS" && scalar == 0.5f)),
                "Invalid D22A condition");
    @autoreleasepool {
      SetSlopes(mode, scalar);
      auto x = sources_[frame];
      auto working = buffers_[tensor ? 4 : 3];
      auto output = buffers_[5];
      Restore(x, working, tensor);
      if (audit) {
        auto input = Read(working, tensor, tensor);
        TORCH_CHECK(std::memcmp(input.data(), x.contents, kDenseBytes) == 0,
                    "D22A working input differs from stored X");
      }

      auto roots = [NSMutableArray array];
      using Clock = std::chrono::steady_clock;
      auto begin = Clock::now();
      auto command = [MPSCommandBuffer commandBufferFromCommandQueue:queue_];
      TORCH_CHECK(command, "D22A could not create a command buffer");
      auto remember = [&]() {
        auto root = command.rootCommandBuffer;
        TORCH_CHECK(root, "D22A missing Metal root command buffer");
        if (roots.lastObject != root) [roots addObject:root];
      };
      remember();
      if (tensor) {
        id<MTLComputePipelineState> pipeline = nil;
        if (mode == "TB") pipeline = tensor_pipelines_[0];
        if (mode == "TS") pipeline = tensor_pipelines_[1];
        auto encoder = [command computeCommandEncoder];
        output = tensor_->EncodePrefix(encoder, working, kLayers, pipeline);
        [encoder endEncoding];
      } else {
        Encode(command, mode == "GB" ? bias_graph_ :
                        mode == "GP" ? constant_graph_ : runtime_graph_);
      }
      remember();
      [command commit];
      auto submitted = Clock::now();
      [command waitUntilCompleted];
      auto completed = Clock::now();

      id<MTLCommandBuffer> first = roots.firstObject;
      id<MTLCommandBuffer> last = roots.lastObject;
      const auto base = first.GPUStartTime;
      TORCH_CHECK(base > 0 && last.GPUEndTime > base, "D22A invalid GPU span for ", mode);
      py::list timestamps;
      for (id<MTLCommandBuffer> root in roots) {
        Check(root);
        TORCH_CHECK(root.GPUStartTime >= base && root.GPUEndTime >= root.GPUStartTime,
                    "D22A invalid Metal root timestamp for ", mode);
        py::dict stamp;
        stamp["start_ms"] = (root.GPUStartTime - base) * 1000;
        stamp["end_ms"] = (root.GPUEndTime - base) * 1000;
        timestamps.append(stamp);
      }
      auto ms = [](auto duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
      };
      py::dict times;
      times["gpu_span"] = (last.GPUEndTime - base) * 1000;
      times["cpu_total"] = ms(completed - begin);
      times["encode_submit"] = ms(submitted - begin);
      times["wait"] = ms(completed - submitted);
      py::object result = py::none();
      if (read) result = Read(output, tensor, audit && tensor);
      if (audit && tensor) {
        if (!read || output != working) Read(working, true, true, false);
        if (!read || output != tensor_->Scratch()) Read(tensor_->Scratch(), true, true, false);
      }
      return py::make_tuple(result, times, timestamps);
    }
  }

 private:
  static constexpr int kLayers = 8;

  void SetSlopes(const std::string& mode, float scalar) const {
    at::Half uniform[kFeatureChannels];
    std::fill(std::begin(uniform), std::end(uniform), at::Half(scalar));
    for (int layer = 0; layer < kLayers; ++layer) {
      const auto* original = slopes_[layer + 1].const_data_ptr<at::Half>();
      if (mode == "TS" || mode == "TU" || mode == "TP") {
        tensor_->SetSlope(layer, mode == "TP" ? original : uniform);
      } else if (mode == "GU" || mode == "GR") {
        std::memcpy(graph_slope_buffers_[layer].contents, mode == "GR" ? original : uniform,
                    kPixelBytes);
      }
    }
  }

  std::vector<at::Tensor> slopes_;
  std::unique_ptr<TensorBody> tensor_;
  NSArray<id<MTLComputePipelineState>>* tensor_pipelines_;
  NSArray<id<MTLBuffer>>* graph_slope_buffers_;
  NSArray* bias_graph_;
  NSArray* constant_graph_;
  NSArray* runtime_graph_;
};
