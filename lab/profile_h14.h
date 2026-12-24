// Included by h12.mm. Reuse H14's kernels, buffers and compiled full graph.
// Only the diagnostic path introduces command boundaries between stages.
class StageProfile {
 public:
  StageProfile(Frame& frame, std::vector<at::Tensor> weights, std::vector<at::Tensor> biases,
               std::vector<at::Tensor> slopes) : frame_(frame) {
    TORCH_CHECK(!frame.fused_horizontal_ && !frame.tensor_body_ && !frame.split_parts_ &&
                    frame.normalize_threads_ == kInputBytes, "Expected H14");
    @autoreleasepool {
      auto device = frame.queue_.device;
      auto parts = [NSMutableArray array];
      auto buffers = [NSMutableArray array];
      id<MTLBuffer> input = frame.buffers_[1];
      int begin = 0;
      for (int end : {1, 17, 18}) {
        Graph part(weights, biases, slopes, true, false, GraphSegment::kFull, begin, end);
        auto output = end == 18 ? frame.buffers_[2] :
            Allocate(device, ElementCount(part.OutputShape()) * sizeof(at::Half),
                     MTLResourceStorageModePrivate);
        auto executable = part.Compile(device);
        TORCH_CHECK(executable, "Could not compile graph segment");
        [buffers addObject:output];
        [parts addObject:@[executable, Wrap(input, part.InputShape()),
                            Wrap(output, part.OutputShape())]];
        input = output;
        begin = end;
      }
      parts_ = [parts copy];
      buffers_ = [buffers copy];
    }
  }

  ~StageProfile() {
    [parts_ release];
    [buffers_ release];
  }

  py::tuple Run(const py::array_t<uint8_t, py::array::c_style>& rgb, bool split) const {
    TORCH_CHECK(rgb.ndim() == 3 && rgb.shape(0) == kInputHeight &&
                    rgb.shape(1) == kInputWidth && rgb.shape(2) == 3, "Expected 640x480 RGB8");
    auto output = py::array_t<uint8_t>({kOutputHeight, kOutputWidth, 3});
    py::dict times;
    @autoreleasepool {
      auto input = frame_.buffers_[0];
      auto normalized = frame_.buffers_[1];
      auto residual = frame_.buffers_[2];
      auto partial = frame_.buffers_[3];
      auto result = frame_.buffers_[4];
      auto pixels = frame_.buffers_[5];
      auto starts = [NSMutableArray array];
      auto ends = [NSMutableArray array];
      auto begin = [&]() {
        auto* command = [MPSCommandBuffer commandBufferFromCommandQueue:frame_.queue_];
        [starts addObject:command.rootCommandBuffer];
        return command;
      };
      auto submit = [&](MPSCommandBuffer* command) {
        [ends addObject:command.rootCommandBuffer];
        [command commit];
      };
      using Clock = std::chrono::steady_clock;
      auto t0 = Clock::now();
      std::memcpy(input.contents, rgb.data(), kInputBytes);
      auto t1 = Clock::now();
      auto* command = begin();
      auto encoder = [command computeCommandEncoder];
      Dispatch(encoder, frame_.pipelines_[0], {input, frame_.tables_[0], normalized}, kInputBytes);
      [encoder endEncoding];
      submit(command);
      if (split) {
        for (NSArray* part in parts_) {
          command = begin();
          MPSGraphExecutable* executable = part[0];
          [executable encodeToCommandBuffer:command inputsArray:@[part[1]]
                              resultsArray:@[part[2]] executionDescriptor:nil];
          submit(command);
        }
      } else {
        command = begin();
        [frame_.executable_ encodeToCommandBuffer:command inputsArray:frame_.feeds_
                                   resultsArray:frame_.results_ executionDescriptor:nil];
        submit(command);
      }
      command = begin();
      encoder = [command computeCommandEncoder];
      Dispatch(encoder, frame_.pipelines_[2], {residual, normalized, pixels}, kInputPixels * 16);
      [encoder endEncoding];
      submit(command);
      command = begin();
      encoder = [command computeCommandEncoder];
      Dispatch(encoder, frame_.pipelines_[3], {pixels, frame_.tables_[1], partial}, partial.length);
      [encoder endEncoding];
      submit(command);
      command = begin();
      encoder = [command computeCommandEncoder];
      Dispatch(encoder, frame_.pipelines_[1], {partial, frame_.tables_[2], result}, kOutputBytes);
      [encoder endEncoding];
      submit(command);
      auto t2 = Clock::now();
      [command waitUntilCompleted];
      auto t3 = Clock::now();
      std::memcpy(output.mutable_data(), result.contents, kOutputBytes);
      auto t4 = Clock::now();
      auto ms = [](auto duration) { return std::chrono::duration<double, std::milli>(duration).count(); };
      times["copy_in"] = ms(t1 - t0);
      times["encode_submit"] = ms(t2 - t1);
      times["wait"] = ms(t3 - t2);
      times["copy_out"] = ms(t4 - t3);
      NSArray* names = split ? @[@"normalize", @"conv1", @"conv2_17", @"conv18",
                                  @"finish", @"horizontal", @"vertical"] :
                               @[@"normalize", @"graph", @"finish", @"horizontal", @"vertical"];
      double origin = 0;
      double total = 0;
      for (NSUInteger i = 0; i < names.count; ++i) {
        id<MTLCommandBuffer> first = starts[i];
        id<MTLCommandBuffer> last = ends[i];
        TORCH_CHECK(first.status == MTLCommandBufferStatusCompleted &&
                        last.status == MTLCommandBufferStatusCompleted &&
                        first.GPUStartTime > 0 && last.GPUEndTime > first.GPUStartTime,
                    "Missing Metal timestamps or failed command");
        if (i == 0) origin = first.GPUStartTime;
        double elapsed = (last.GPUEndTime - first.GPUStartTime) * 1000;
        times[py::str([names[i] UTF8String])] = elapsed;
        total += elapsed;
        if (i + 1 == names.count) {
          double span = (last.GPUEndTime - origin) * 1000;
          times["gpu_span"] = span;
          times["gap_minus_overlap"] = span - total;
        }
      }
    }
    return py::make_tuple(output, times);
  }

 private:
  static MPSGraphTensorData* Wrap(id<MTLBuffer> buffer, MPSShape* shape) {
    return [[[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape
                                                dataType:MPSDataTypeFloat16] autorelease];
  }
  Frame& frame_;
  NSArray* parts_;
  NSArray* buffers_;
};
