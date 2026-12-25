// Included by h12.mm. Diagnostic conditions share one device queue.
class BodyDiagnostic {
 public:
  BodyDiagnostic(const std::vector<at::Tensor>& weights, const std::vector<at::Tensor>& biases,
                 const std::vector<at::Tensor>& slopes, const std::string& shader,
                 const py::array_t<uint16_t, py::array::c_style>& levels, bool frame_setup_only = false) {
    @autoreleasepool {
      auto device = at::mps::getCurrentMPSStream()->device();
      auto queue = [[device newCommandQueue] autorelease];
      TORCH_CHECK(queue, "D21A could not allocate a command queue");
      auto options = [[[MTLCompileOptions alloc] init] autorelease];
      options.languageVersion = MTLLanguageVersion4_0;
      NSError* error = nil;
      auto library = [[device newLibraryWithSource:[NSString stringWithUTF8String:shader.c_str()]
                                          options:options error:&error] autorelease];
      TORCH_CHECK(library, "D21A Metal source: ", error.localizedDescription.UTF8String);
      NSString* names[] = {@"normalize", @"insert_border", @"remove_border"};
      auto pipelines = [NSMutableArray array];
      for (auto name : names) [pipelines addObject:CompileKernel(device, library, name)];

      auto rgb = Allocate(device, kInputBytes, MTLResourceStorageModeShared);
      auto levels_buffer = Upload(device, levels, 256);
      auto normalized = Private(device, kInputBytes * sizeof(at::Half));
      auto dense = Private(device, kDenseBytes);
      auto padded = Private(device, kPaddedBytes);
      auto result = Private(device, kDenseBytes);
      auto readback = Allocate(device, kPaddedBytes, MTLResourceStorageModeShared);
      buffers_ = [@[rgb, levels_buffer, normalized, dense, padded, result, readback] retain];
      pipelines_ = [pipelines copy];
      queue_ = [queue retain];
      sources_ = [[NSMutableArray alloc] init];

      first_ = [Build(device, weights, biases, slopes, 0, 1, Composition::kPReLU) retain];
      library_ = frame_setup_only ? [library retain] : nil;
      if (frame_setup_only) {
        graphs_ = nil;
        split_ = nil;
        return;
      }
      auto graphs = [NSMutableArray array];
      for (int layers : {1, 2, 4, 8, 16}) {
        for (auto composition : {Composition::kConv, Composition::kBias, Composition::kPReLU}) {
          auto executable = Build(device, weights, biases, slopes, 1, 1 + layers, composition);
          [graphs addObject:Part(executable, dense, result)];
        }
      }
      graphs_ = [graphs copy];

      auto split = [NSMutableArray array];
      auto source = dense;
      for (int layer = 1; layer < kConvolutions - 1; ++layer) {
        auto destination = layer == kConvolutions - 2 ? result : Private(device, kDenseBytes);
        auto executable = Build(device, weights, biases, slopes, layer, layer + 1,
                                Composition::kPReLU);
        [split addObject:Part(executable, source, destination)];
        source = destination;
      }
      split_ = [split copy];

      for (auto name : {@"tensor_conv_only", @"tensor_conv_bias", @"tensor_convolution"}) {
        bodies_.push_back(std::make_unique<TensorBody>(
            device, queue, library, kPaddedBytes, weights, biases, slopes, name));
      }
    }
  }

  ~BodyDiagnostic() {
    [library_ release];
    [sources_ release];
    [split_ release];
    [graphs_ release];
    [first_ release];
    [buffers_ release];
    [pipelines_ release];
    [queue_ release];
  }

  std::string Device() const { return queue_.device.name.UTF8String; }

  py::array_t<uint16_t> Input(const py::array_t<uint8_t, py::array::c_style>& rgb) const {
    TORCH_CHECK(rgb.ndim() == 3 && rgb.shape(0) == kInputHeight &&
                    rgb.shape(1) == kInputWidth && rgb.shape(2) == 3, "Expected 640x480 RGB8");
    @autoreleasepool {
      auto rgb_buffer = buffers_[0];
      auto normalized = buffers_[2];
      auto x = Allocate(queue_.device, kDenseBytes, MTLResourceStorageModeShared);
      std::memcpy(rgb_buffer.contents, rgb.data(), kInputBytes);
      auto command = [MPSCommandBuffer commandBufferFromCommandQueue:queue_];
      auto first = [[command.rootCommandBuffer retain] autorelease];
      auto encoder = [command computeCommandEncoder];
      Dispatch(encoder, pipelines_[0], {rgb_buffer, buffers_[1], normalized}, kInputBytes);
      [encoder endEncoding];
      [first_ encodeToCommandBuffer:command inputsArray:@[Wrap(normalized, @[@1, @480, @640, @3])]
                      resultsArray:@[Wrap(x, Shape())] executionDescriptor:nil];
      auto last = command.rootCommandBuffer;
      [command commit];
      [command waitUntilCompleted];
      Check(first);
      Check(last);
      [sources_ addObject:x];
      return DenseArray(x.contents, false);
    }
  }

  py::array_t<uint16_t> StoredInput(int frame) const {
    id<MTLBuffer> x = sources_[frame];
    return DenseArray(x.contents, false);
  }

  py::tuple Run(int mode, int layers, int composition, int frame, bool read, bool audit) const {
    TORCH_CHECK((layers == 1 || layers == 2 || layers == 4 || layers == 8 || layers == 16) &&
                    mode >= 0 && mode <= 3 && composition >= 0 && composition <= 2 &&
                    frame >= 0 && static_cast<NSUInteger>(frame) < sources_.count &&
                    (mode < 2 || (layers == 16 && composition == 2)),
                "Invalid D21A condition");
    @autoreleasepool {
      auto x = sources_[frame];
      auto dense = buffers_[3];
      auto padded = buffers_[4];
      auto result = buffers_[5];
      bool tensor = mode == 1 || mode == 3;
      auto* body = bodies_[composition].get();
      Restore(x, mode == 1 ? padded : dense, mode == 1);
      if (audit) {
        auto input = Read(mode == 1 ? padded : dense, mode == 1, mode == 1);
        TORCH_CHECK(std::memcmp(input.data(), x.contents, kDenseBytes) == 0,
                    "D21A working input differs from stored X");
      }

      auto roots = [NSMutableArray array];
      using Clock = std::chrono::steady_clock;
      auto begin = Clock::now();
      auto command = [MPSCommandBuffer commandBufferFromCommandQueue:queue_];
      TORCH_CHECK(command, "D21A could not create a command buffer");
      auto remember = [&]() {
        auto root = command.rootCommandBuffer;
        TORCH_CHECK(root, "D21A missing Metal root command buffer");
        if (roots.lastObject != root) [roots addObject:root];
      };
      remember();
      if (tensor) {
        auto encoder = [command computeCommandEncoder];
        if (mode == 3) {
          Dispatch(encoder, pipelines_[1], {dense, padded}, kPaddedBytes / kVectorBytes);
          [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        auto tensor_output = body->EncodePrefix(encoder, padded, layers);
        if (mode == 3) {
          Dispatch(encoder, pipelines_[2], {tensor_output, result}, kDenseBytes / kVectorBytes);
        } else {
          result = tensor_output;
        }
        [encoder endEncoding];
        remember();
      } else if (mode == 2) {
        for (NSArray* part in split_) {
          Encode(command, part);
          remember();
        }
      } else {
        int index = (std::bit_width(static_cast<unsigned>(layers)) - 1) * 3 + composition;
        Encode(command, graphs_[index]);
        remember();
      }
      [command commit];
      auto submitted = Clock::now();
      [command waitUntilCompleted];
      auto completed = Clock::now();
      id<MTLCommandBuffer> first = roots.firstObject;
      id<MTLCommandBuffer> last = roots.lastObject;
      NSUInteger zero_duration_roots = 0;
      for (id<MTLCommandBuffer> root in roots) {
        Check(root);
        // MPSGraph can commit and rotate to an empty root with equal timestamps.
        TORCH_CHECK(root.GPUStartTime > 0 && root.GPUEndTime >= root.GPUStartTime,
                    "D21A missing or invalid Metal timestamp (mode=", mode, ", N=", layers,
                    ", composition=", composition, ", roots=", roots.count,
                    ", root=", [roots indexOfObjectIdenticalTo:root],
                    ", start=", root.GPUStartTime, ", end=", root.GPUEndTime, ")");
        if (root.GPUEndTime == root.GPUStartTime) ++zero_duration_roots;
      }
      TORCH_CHECK(last.GPUEndTime > first.GPUStartTime, "D21A invalid GPU span");
      auto ms = [](auto duration) {
        return std::chrono::duration<double, std::milli>(duration).count();
      };
      py::dict times;
      times["gpu_span"] = (last.GPUEndTime - first.GPUStartTime) * 1000;
      times["cpu_total"] = ms(completed - begin);
      times["encode_submit"] = ms(submitted - begin);
      times["wait"] = ms(completed - submitted);
      py::object output = py::none();
      if (read) output = Read(result, mode == 1, audit && mode == 1);
      if (audit && tensor) {
        // The output above already checked its border for the bare Tensor conditions.
        if (mode == 3 || result != padded) Read(padded, true, true, false);
        if (mode == 3 || result != body->Scratch()) Read(body->Scratch(), true, true, false);
      }
      return py::make_tuple(output, times, roots.count, zero_duration_roots);
    }
  }

 private:
  friend class SlopeDiagnostic;
  friend class CompactSlopeDiagnostic;

  static constexpr NSUInteger kVectorBytes = 4 * sizeof(at::Half);
  static constexpr NSUInteger kRowBytes = kInputWidth * kFeatureChannels * sizeof(at::Half);
  static constexpr NSUInteger kPixelBytes = kFeatureChannels * sizeof(at::Half);
  static constexpr NSUInteger kPaddedRowBytes = kRowBytes + 2 * kPixelBytes;
  static constexpr NSUInteger kDenseBytes = kInputHeight * kRowBytes;
  static constexpr NSUInteger kPaddedBytes = (kInputHeight + 2) * kPaddedRowBytes;

  static MPSShape* Shape() { return @[@1, @480, @640, @64]; }

  static id<MTLBuffer> Private(id<MTLDevice> device, NSUInteger bytes) {
    return Allocate(device, bytes, MTLResourceStorageModePrivate);
  }

  static MPSGraphExecutable* Build(id<MTLDevice> device, const std::vector<at::Tensor>& weights,
                                  const std::vector<at::Tensor>& biases,
                                  const std::vector<at::Tensor>& slopes, int begin, int end,
                                  Composition composition) {
    Graph graph(weights, biases, slopes, true, false, GraphSegment::kFull, begin, end, composition);
    auto executable = graph.Compile(device);
    TORCH_CHECK(executable, "D21A graph compilation failed");
    return executable;
  }

  static MPSGraphTensorData* Wrap(id<MTLBuffer> buffer, MPSShape* shape) {
    return [[[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape
                                                dataType:MPSDataTypeFloat16] autorelease];
  }

  static NSArray* Part(MPSGraphExecutable* executable, id<MTLBuffer> input, id<MTLBuffer> output) {
    return @[executable, @[Wrap(input, Shape())], @[Wrap(output, Shape())]];
  }

  static void Encode(MPSCommandBuffer* command, NSArray* part) {
    MPSGraphExecutable* executable = part[0];
    [executable encodeToCommandBuffer:command inputsArray:part[1] resultsArray:part[2]
                  executionDescriptor:nil];
  }

  static void Check(id<MTLCommandBuffer> command) {
    TORCH_CHECK(command.status == MTLCommandBufferStatusCompleted, "D21A Metal command failed: ",
                command.error.localizedDescription.UTF8String);
  }

  static void Submit(id<MTLCommandBuffer> command) {
    [command commit];
    [command waitUntilCompleted];
    Check(command);
  }

  void Restore(id<MTLBuffer> source, id<MTLBuffer> target, bool add_border) const {
    auto command = [queue_ commandBuffer];
    if (add_border) {
      auto encoder = [command computeCommandEncoder];
      Dispatch(encoder, pipelines_[1], {source, target}, kPaddedBytes / kVectorBytes);
      [encoder endEncoding];
    } else {
      auto blit = [command blitCommandEncoder];
      [blit copyFromBuffer:source sourceOffset:0 toBuffer:target destinationOffset:0 size:kDenseBytes];
      [blit endEncoding];
    }
    Submit(command);
  }

  static py::array_t<uint16_t> DenseArray(const void* bytes, bool padded) {
    py::array_t<uint16_t> output({1, kInputHeight, kInputWidth, kFeatureChannels});
    if (!padded) {
      std::memcpy(output.mutable_data(), bytes, kDenseBytes);
    } else {
      auto source = static_cast<const char*>(bytes) + kPaddedRowBytes + kPixelBytes;
      auto destination = reinterpret_cast<char*>(output.mutable_data());
      for (int row = 0; row < kInputHeight; ++row) {
        std::memcpy(destination + row * kRowBytes, source + row * kPaddedRowBytes, kRowBytes);
      }
    }
    return output;
  }

  static void CheckBorder(const void* bytes) {
    auto zero = [](const uint16_t* first, NSUInteger length) {
      return std::all_of(first, first + length, [](auto value) { return value == 0; });
    };
    auto row = static_cast<const uint16_t*>(bytes);
    constexpr auto stride = kPaddedRowBytes / sizeof(uint16_t);
    TORCH_CHECK(zero(row, stride), "D21A changed upper border");
    for (int y = 0; y < kInputHeight; ++y) {
      row += stride;
      TORCH_CHECK(zero(row, kFeatureChannels) &&
                      zero(row + stride - kFeatureChannels, kFeatureChannels),
                  "D21A changed side border");
    }
    TORCH_CHECK(zero(row + stride, stride), "D21A changed lower border");
  }

  py::array_t<uint16_t> Read(id<MTLBuffer> source, bool padded, bool check_border,
                            bool copy = true) const {
    auto command = [queue_ commandBuffer];
    auto blit = [command blitCommandEncoder];
    auto readback = buffers_[6];
    [blit copyFromBuffer:source sourceOffset:0 toBuffer:readback destinationOffset:0 size:source.length];
    [blit endEncoding];
    Submit(command);
    if (check_border) CheckBorder(readback.contents);
    return copy ? DenseArray(readback.contents, padded) : py::array_t<uint16_t>();
  }

  id<MTLLibrary> library_;
  id<MTLCommandQueue> queue_;
  NSArray<id<MTLComputePipelineState>>* pipelines_;
  NSArray<id<MTLBuffer>>* buffers_;
  NSMutableArray<id<MTLBuffer>>* sources_;
  MPSGraphExecutable* first_;
  NSArray* graphs_;
  NSArray* split_;
  std::vector<std::unique_ptr<TensorBody>> bodies_;
};
