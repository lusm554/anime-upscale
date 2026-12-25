#include <ATen/native/mps/OperationUtils.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr int kConvolutions = 18;
constexpr int kInputWidth = 640;
constexpr int kInputHeight = 480;
constexpr int kOutputWidth = 960;
constexpr int kOutputHeight = 720;
constexpr int kInputPixels = kInputWidth * kInputHeight;
constexpr int kInputBytes = kInputPixels * 3;
constexpr int kOutputBytes = kOutputWidth * kOutputHeight * 3;
constexpr int kFusedGroupThreads = 320;
constexpr int kTensorGroupThreads = 128;
constexpr int kFeatureChannels = 64;
constexpr int kTensorTile = 32;

namespace py = pybind11;

enum class GraphSegment { kFull, kFirst, kLast };
enum class Composition { kConv, kBias, kPReLU };

int64_t ElementCount(MPSShape* shape) {
  int64_t elements = 1;
  for (NSNumber* size in shape) {
    elements *= size.longLongValue;
  }
  return elements;
}

MPSGraphTensorData* TensorData(const at::Tensor& tensor, MPSShape* shape,
                              c10::MemoryFormat layout = c10::MemoryFormat::Contiguous) {
  TORCH_CHECK(tensor.is_mps() && tensor.scalar_type() == at::kHalf &&
                  tensor.is_contiguous(layout) && tensor.storage_offset() == 0 &&
                  tensor.numel() == ElementCount(shape),
              "H12 requires packed FP16 MPS tensors with zero storage offset");
  return [[[MPSGraphTensorData alloc]
      initWithMTLBuffer:at::native::mps::getMTLBufferStorage(tensor)
                  shape:shape
               dataType:MPSDataTypeFloat16] autorelease];
}

MPSGraphConvolution2DOpDescriptor* ConvolutionDescriptor(int pad_x, int pad_y) {
  return [MPSGraphConvolution2DOpDescriptor
      descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1
                       groups:1 paddingLeft:pad_x paddingRight:pad_x
                    paddingTop:pad_y paddingBottom:pad_y
                 paddingStyle:MPSGraphPaddingStyleExplicit
                   dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
}

class Graph {
 public:
  Graph(std::vector<at::Tensor> weights, std::vector<at::Tensor> biases,
        std::vector<at::Tensor> slopes, bool constant_parameters, bool window_input = false,
        GraphSegment segment = GraphSegment::kFull, int begin_layer = 0,
        int end_layer = kConvolutions, Composition composition = Composition::kPReLU,
        bool slope_inputs = false, bool transpose_interior = false) {
    TORCH_CHECK(weights.size() == kConvolutions && biases.size() == kConvolutions &&
                    slopes.size() == kConvolutions - 1,
                "H12 requires 18 convolutions and 17 PReLUs");
    @autoreleasepool {
      graph_ = [[[MPSGraph alloc] init] autorelease];
      int input_channels = begin_layer ? 64 : (window_input ? 32 : 3);
      MPSShape* input_shape = segment == GraphSegment::kLast
          ? @[@1, @(kInputHeight + 2), @(kInputWidth + 2), @(kFeatureChannels)]
          : @[@1, @(kInputHeight), @(kInputWidth), @(input_channels)];
      input_ = [graph_ placeholderWithShape:input_shape
                                  dataType:MPSDataTypeFloat16 name:nil];
      MPSShape* feature_shape = @[@1, @(kInputHeight), @(kInputWidth), @(kFeatureChannels)];
      MPSGraphTensor* current = input_;
      NSMutableDictionary* parameters = [NSMutableDictionary dictionary];
      auto runtime_slopes = [NSMutableArray array];
      int pad = segment == GraphSegment::kLast ? 0 : 1;
      auto descriptor = ConvolutionDescriptor(pad, pad);
      auto first_descriptor = window_input ? ConvolutionDescriptor(0, 0) : descriptor;
      int start = segment == GraphSegment::kLast ? kConvolutions - 1 : begin_layer;
      int end = segment == GraphSegment::kFirst ? 1 : end_layer;
      for (int layer = start; layer < end; ++layer) {
        int in_channels = layer == 0 ? input_channels : 64;
        int out_channels = layer == kConvolutions - 1 ? 48 : 64;
        const bool interior = layer > 0 && layer < kConvolutions - 1;
        const bool transpose = transpose_interior && interior;
        const int weight_out = transpose ? in_channels : out_channels;
        const int weight_in = transpose ? out_channels : in_channels;
        // Diagnostic sweeps may crop only the 16 interior filters.
        const auto& filter = weights[layer];
        TORCH_CHECK(filter.dim() == 4 && filter.size(0) == weight_out &&
                        filter.size(1) == weight_in, "Expected OIHW weights");
        int height = filter.size(2);
        int width = filter.size(3);
        auto op = layer == 0 ? first_descriptor : descriptor;
        if (interior) {
          TORCH_CHECK((height == 1 || height == 3) && (width == 1 || width == 3),
                      "Unsupported interior filter");
          if (height != 3 || width != 3) op = ConvolutionDescriptor(width / 2, height / 2);
        } else {
          int expected = layer == 0 && window_input ? 1 : 3;
          TORCH_CHECK(height == expected && width == expected, "Invalid outer filter");
        }
        MPSShape* weight_shape = @[@(weight_out), @(weight_in), @(height), @(width)];
        MPSShape* channel_shape = @[@1, @1, @1, @(out_channels)];
        auto weight = AddParameter(weights[layer], weight_shape, parameters, constant_parameters);
        if (transpose) {
          current = [graph_ convolutionTranspose2DWithSourceTensor:current weightsTensor:weight
                                                      outputShape:feature_shape descriptor:op
                                                             name:nil];
        } else {
          current = [graph_ convolution2DWithSourceTensor:current weightsTensor:weight
                                               descriptor:op name:nil];
        }
        if (composition != Composition::kConv) {
          auto bias = AddParameter(biases[layer], channel_shape, parameters, constant_parameters);
          current = [graph_ additionWithPrimaryTensor:current secondaryTensor:bias name:nil];
        }
        if (composition == Composition::kPReLU && layer < kConvolutions - 1) {
          MPSGraphTensor* slope;
          if (slope_inputs) {
            auto name = [NSString stringWithFormat:@"slope_%d", layer];
            slope = [graph_ placeholderWithShape:channel_shape
                                        dataType:MPSDataTypeFloat16 name:name];
            [runtime_slopes addObject:slope];
          } else {
            slope = AddParameter(slopes[layer], channel_shape, parameters, constant_parameters);
          }
          current = [graph_ leakyReLUWithTensor:current alphaTensor:slope name:nil];
        }
      }
      if (segment == GraphSegment::kFirst) {
        current = [graph_ padTensor:current withPaddingMode:MPSGraphPaddingModeConstant
                         leftPadding:@[@0, @1, @1, @0] rightPadding:@[@0, @1, @1, @0]
                        constantValue:0 name:nil];
      }
      parameters_ = [parameters copy];
      runtime_slopes_ = [runtime_slopes copy];
      [graph_ retain];
      [input_ retain];
      [current retain];
      output_ = current;
    }
    if (!constant_parameters) {
      weights_ = std::move(weights);
      biases_ = std::move(biases);
      slopes_ = std::move(slopes);
    }
  }

  ~Graph() {
    [runtime_slopes_ release];
    [parameters_ release];
    [output_ release];
    [input_ release];
    [graph_ release];
  }

  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  void Run(const at::Tensor& input, const at::Tensor& output) const {
    @autoreleasepool {
      NSMutableDictionary* feeds = [[parameters_ mutableCopy] autorelease];
      feeds[input_] = TensorData(input, input_.shape, c10::MemoryFormat::ChannelsLast);
      NSDictionary* results = @{
        output_: TensorData(output, output_.shape, c10::MemoryFormat::ChannelsLast)
      };
      auto* stream = at::mps::getCurrentMPSStream();
      stream->executeMPSGraph(graph_, feeds, results, at::mps::SyncType::NONE);
    }
  }

  MPSGraphExecutable* Compile(id<MTLDevice> device) const {
    auto feeds = [NSMutableDictionary dictionary];
    auto add_feed = [&](MPSGraphTensor* input) {
      feeds[input] = [[[MPSGraphShapedType alloc] initWithShape:input.shape
                                                     dataType:MPSDataTypeFloat16] autorelease];
    };
    add_feed(input_);
    for (MPSGraphTensor* slope in runtime_slopes_) add_feed(slope);
    return [graph_ compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device]
                               feeds:feeds targetTensors:@[output_]
                    targetOperations:nil compilationDescriptor:nil];
  }

  NSArray<MPSGraphTensorData*>* OrderFeeds(MPSGraphExecutable* executable,
      MPSGraphTensorData* input, NSArray<MPSGraphTensorData*>* slopes) const {
    TORCH_CHECK(slopes.count == runtime_slopes_.count &&
                    executable.feedTensors.count == slopes.count + 1,
                "D22A wrong number of graph feeds");
    auto feeds = [NSMutableArray array];
    bool found_input = false;
    NSUInteger found_slopes = 0;
    for (MPSGraphTensor* tensor in executable.feedTensors) {
      if (tensor == input_) {
        TORCH_CHECK(!found_input, "D22A duplicated feature map feed");
        found_input = true;
        [feeds addObject:input];
      } else {
        NSUInteger layer = [runtime_slopes_ indexOfObjectIdenticalTo:tensor];
        TORCH_CHECK(layer != NSNotFound && !(found_slopes & (1u << layer)),
                    "D22A unknown or duplicated slope feed");
        found_slopes |= 1u << layer;
        [feeds addObject:slopes[layer]];
      }
    }
    return feeds;
  }

  MPSShape* InputShape() const { return input_.shape; }
  MPSShape* OutputShape() const { return output_.shape; }

 private:
  MPSGraphTensor* AddParameter(const at::Tensor& tensor, MPSShape* shape,
                               NSMutableDictionary* parameters, bool constant_parameters) {
    if (constant_parameters) {
      TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == at::kHalf &&
                      tensor.is_contiguous() && tensor.numel() == ElementCount(shape),
                  "H13 requires packed FP16 CPU parameters");
      NSData* data = [NSData dataWithBytes:tensor.const_data_ptr<at::Half>()
                                     length:tensor.numel() * sizeof(at::Half)];
      return [graph_ constantWithData:data shape:shape dataType:MPSDataTypeFloat16];
    }
    auto parameter = [graph_ placeholderWithShape:shape dataType:MPSDataTypeFloat16 name:nil];
    parameters[parameter] = TensorData(tensor, shape);
    return parameter;
  }

  // Keep the underlying PyTorch allocations alive while tensor data wraps them.
  std::vector<at::Tensor> weights_;
  std::vector<at::Tensor> biases_;
  std::vector<at::Tensor> slopes_;
  MPSGraph* graph_;
  MPSGraphTensor* input_;
  MPSGraphTensor* output_;
  NSDictionary* parameters_;
  NSArray<MPSGraphTensor*>* runtime_slopes_;
};

id<MTLBuffer> Allocate(id<MTLDevice> device, NSUInteger length, MTLResourceOptions options) {
  auto buffer = [[device newBufferWithLength:length options:options] autorelease];
  TORCH_CHECK(buffer, "H14 could not allocate a Metal buffer of ", length, " bytes");
  return buffer;
}

template <typename T>
id<MTLBuffer> Upload(id<MTLDevice> device, const py::array_t<T, py::array::c_style>& data,
                     py::ssize_t count) {
  TORCH_CHECK(data.size() == count, "H14 received an invalid lookup table");
  auto buffer = Allocate(device, count * sizeof(T), MTLResourceStorageModeShared);
  std::memcpy(buffer.contents, data.data(), count * sizeof(T));
  return buffer;
}

id<MTLComputePipelineState> CompileKernel(id<MTLDevice> device, id<MTLLibrary> library,
                                         NSString* name) {
  auto function = [[library newFunctionWithName:name] autorelease];
  TORCH_CHECK(function, "H14 missing Metal kernel ", name.UTF8String);
  NSError* error = nil;
  auto pipeline = [[device newComputePipelineStateWithFunction:function error:&error] autorelease];
  TORCH_CHECK(pipeline, "H14 Metal pipeline: ", error.localizedDescription.UTF8String);
  return pipeline;
}

void Bind(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
          std::initializer_list<id<MTLBuffer>> buffers) {
  [encoder setComputePipelineState:pipeline];
  NSUInteger index = 0;
  for (auto buffer : buffers) {
    [encoder setBuffer:buffer offset:0 atIndex:index++];
  }
}

void Dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline,
              std::initializer_list<id<MTLBuffer>> buffers, NSUInteger threads) {
  Bind(encoder, pipeline, buffers);
  [encoder dispatchThreads:MTLSizeMake(threads, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

class TensorBody {
 public:
  TensorBody(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> library,
             NSUInteger feature_bytes, const std::vector<at::Tensor>& weights,
             const std::vector<at::Tensor>& biases, const std::vector<at::Tensor>& slopes,
             NSString* kernel = @"tensor_convolution", NSUInteger compact_layers = 0) {
    auto pipeline = CompileKernel(device, library, kernel);
    TORCH_CHECK(pipeline.threadExecutionWidth == 32 &&
                    pipeline.maxTotalThreadsPerThreadgroup >= kTensorGroupThreads,
                "H17 requires four 32-lane SIMD groups per threadgroup");
    auto scratch = Allocate(device, feature_bytes, MTLResourceStorageModePrivate);
    auto buffers = [NSMutableArray arrayWithCapacity:2 * (kConvolutions - 2)];
    auto compact_buffers = [NSMutableArray arrayWithCapacity:compact_layers];
    for (int layer = 1; layer < kConvolutions - 1; ++layer) {
      auto packed = weights[layer].permute({2, 3, 1, 0}).contiguous();
      auto weight = Allocate(device, packed.nbytes(), MTLResourceStorageModeShared);
      std::memcpy(weight.contents, packed.const_data_ptr<at::Half>(), packed.nbytes());
      constexpr NSUInteger row_bytes = kFeatureChannels * sizeof(at::Half);
      auto affine = Allocate(device, 2 * kTensorTile * row_bytes, MTLResourceStorageModeShared);
      auto* rows = static_cast<char*>(affine.contents);
      for (int row = 0; row < kTensorTile; ++row) {
        std::memcpy(rows + row * row_bytes, biases[layer].const_data_ptr<at::Half>(), row_bytes);
        std::memcpy(rows + (kTensorTile + row) * row_bytes,
                    slopes[layer].const_data_ptr<at::Half>(), row_bytes);
      }
      [buffers addObject:weight];
      [buffers addObject:affine];
      if (static_cast<NSUInteger>(layer) <= compact_layers) {
        // One bias tile followed by a single row of the original slopes.
        auto compact = Allocate(device, (kTensorTile + 1) * row_bytes,
                                MTLResourceStorageModeShared);
        std::memcpy(compact.contents, rows, compact.length);
        [compact_buffers addObject:compact];
      }
    }
    // The kernels write only interior pixels. This border stays zero across frames.
    auto command = [queue commandBuffer];
    auto blit = [command blitCommandEncoder];
    [blit fillBuffer:scratch range:NSMakeRange(0, feature_bytes) value:0];
    [blit endEncoding];
    [command commit];
    [command waitUntilCompleted];
    TORCH_CHECK(command.status == MTLCommandBufferStatusCompleted,
                "H17 scratch initialization failed: ", command.error.localizedDescription.UTF8String);
    pipeline_ = [pipeline retain];
    scratch_ = [scratch retain];
    parameters_ = [buffers copy];
    compact_affines_ = compact_layers ? [compact_buffers copy] : nil;
  }

  ~TensorBody() {
    [compact_affines_ release];
    [parameters_ release];
    [scratch_ release];
    [pipeline_ release];
  }

  void Encode(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> padded) const {
    static_assert((kConvolutions - 2) % 2 == 0, "Final features must be in the graph buffer");
    EncodePrefix(encoder, padded, kConvolutions - 2);
  }

  id<MTLBuffer> Scratch() const { return scratch_; }

  NSUInteger WeightBytes(NSUInteger layer) const { return parameters_[2 * layer].length; }

  NSUInteger AffineBytes(NSUInteger layer, bool compact) const {
    return (compact ? compact_affines_[layer] : parameters_[2 * layer + 1]).length;
  }

  void SetSlope(NSUInteger layer, const at::Half* values) const {
    constexpr NSUInteger row_bytes = kFeatureChannels * sizeof(at::Half);
    auto* affine = static_cast<char*>(parameters_[2 * layer + 1].contents);
    for (int row = 0; row < kTensorTile; ++row) {
      std::memcpy(affine + (kTensorTile + row) * row_bytes, values, row_bytes);
    }
  }

  id<MTLBuffer> EncodePrefix(id<MTLComputeCommandEncoder> encoder, id<MTLBuffer> padded,
                             NSUInteger layers, id<MTLComputePipelineState> pipeline = nil,
                             bool compact = false) const {
    if (!pipeline) pipeline = pipeline_;
    auto source = padded;
    auto destination = scratch_;
    for (NSUInteger layer = 0; layer < layers; ++layer) {
      auto affine = compact ? compact_affines_[layer] : parameters_[2 * layer + 1];
      Bind(encoder, pipeline, {source, parameters_[2 * layer], affine, destination});
      [encoder dispatchThreadgroups:MTLSizeMake(kInputWidth / 64, kInputHeight, 1)
              threadsPerThreadgroup:MTLSizeMake(kTensorGroupThreads, 1, 1)];
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      std::swap(source, destination);
    }
    return source;
  }

 private:
  id<MTLComputePipelineState> pipeline_;
  id<MTLBuffer> scratch_;
  NSArray<id<MTLBuffer>>* parameters_;
  NSArray<id<MTLBuffer>>* compact_affines_;
};

class Frame {
  friend class StageProfile;
 public:
  Frame(std::vector<at::Tensor> weights, std::vector<at::Tensor> biases,
        std::vector<at::Tensor> slopes, const std::string& shader,
        const py::array_t<uint16_t, py::array::c_style>& levels,
        const py::array_t<int32_t, py::array::c_style>& horizontal,
        const py::array_t<int32_t, py::array::c_style>& vertical, bool fused_horizontal,
        bool window_input, bool tensor_body, bool transpose_interior)
      : fused_horizontal_(fused_horizontal),
        normalize_threads_(window_input ? kInputPixels : kInputBytes) {
    @autoreleasepool {
      const bool external = weights.empty() && biases.empty() && slopes.empty();
      TORCH_CHECK(!external || (!fused_horizontal && !window_input && !tensor_body &&
                                !transpose_interior),
                  "External residual requires the H14 finish");
      if (!external) {
        graph_ = std::make_unique<Graph>(weights, biases, slopes, true, window_input,
            tensor_body ? GraphSegment::kFirst : GraphSegment::kFull,
            0, kConvolutions, Composition::kPReLU, false, transpose_interior);
      }
      auto device = at::mps::getCurrentMPSStream()->device();
      auto queue = [[device newCommandQueue] autorelease];
      TORCH_CHECK(queue, "H14 could not create its Metal command queue");
      NSError* error = nil;
      MTLCompileOptions* options = nil;
      if (tensor_body) {
        options = [[[MTLCompileOptions alloc] init] autorelease];
        options.languageVersion = MTLLanguageVersion4_0;
      }
      auto library = [[device newLibraryWithSource:[NSString stringWithUTF8String:shader.c_str()]
                                          options:options error:&error] autorelease];
      TORCH_CHECK(library, "H14 Metal source: ", error.localizedDescription.UTF8String);
      auto pipelines = [NSMutableArray arrayWithArray:@[
          CompileKernel(device, library, @"normalize"),
          CompileKernel(device, library, @"vertical")]];
      if (fused_horizontal_) {
        auto pipeline = CompileKernel(device, library, @"finish_horizontal");
        TORCH_CHECK(pipeline.maxTotalThreadsPerThreadgroup >= kFusedGroupThreads &&
                        pipeline.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
                    "H15 exceeds Metal threadgroup limits");
        [pipelines addObject:pipeline];
      } else {
        [pipelines addObject:CompileKernel(device, library, @"finish")];
        [pipelines addObject:CompileKernel(device, library, @"horizontal")];
      }
      auto input = Allocate(device, kInputBytes, MTLResourceStorageModeShared);
      const auto normalized_elements = graph_ ? ElementCount(graph_->InputShape()) : kInputBytes;
      auto normalized = Allocate(device, normalized_elements * sizeof(at::Half),
                                 MTLResourceStorageModePrivate);
      auto residual = Allocate(device, kInputPixels * 48 * sizeof(at::Half),
                               external ? MTLResourceStorageModeShared
                                        : MTLResourceStorageModePrivate);
      auto partial = Allocate(device, kInputHeight * 4 * kOutputWidth * 3,
                              MTLResourceStorageModePrivate);
      auto output = Allocate(device, kOutputBytes, MTLResourceStorageModeShared);
      auto buffers = [NSMutableArray arrayWithArray:@[input, normalized, residual, partial, output]];
      if (!fused_horizontal_) {
        [buffers addObject:Allocate(device, kInputBytes * 16, MTLResourceStorageModePrivate)];
      }
      auto tables = @[Upload(device, levels, 256),
                      Upload(device, horizontal, kOutputWidth * 17),
                      Upload(device, vertical, kOutputHeight * 17)];
      auto executable = graph_ ? graph_->Compile(device) : nil;
      TORCH_CHECK(!graph_ || executable, "H14 graph compilation failed");
      id<MTLBuffer> first_output = residual;
      if (tensor_body) {
        Graph last_graph(weights, biases, slopes, true, false, GraphSegment::kLast);
        const auto feature_bytes = ElementCount(graph_->OutputShape()) * sizeof(at::Half);
        auto padded = Allocate(device, feature_bytes, MTLResourceStorageModePrivate);
        tensor_body_ = std::make_unique<TensorBody>(
            device, queue, library, feature_bytes, weights, biases, slopes);
        auto last_executable = last_graph.Compile(device);
        TORCH_CHECK(last_executable, "H17 final graph compilation failed");
        auto last_input = [[[MPSGraphTensorData alloc] initWithMTLBuffer:padded
                                                                  shape:last_graph.InputShape()
                                                               dataType:MPSDataTypeFloat16] autorelease];
        auto last_output = [[[MPSGraphTensorData alloc] initWithMTLBuffer:residual
                                                                   shape:last_graph.OutputShape()
                                                                dataType:MPSDataTypeFloat16] autorelease];
        first_output = padded;
        padded_ = [padded retain];
        last_executable_ = [last_executable retain];
        last_inputs_ = [@[last_input] retain];
        last_results_ = [@[last_output] retain];
      }

      if (graph_) {
        auto* feed = [[[MPSGraphTensorData alloc] initWithMTLBuffer:normalized
                                                           shape:graph_->InputShape()
                                                        dataType:MPSDataTypeFloat16] autorelease];
        auto* result = [[[MPSGraphTensorData alloc] initWithMTLBuffer:first_output
                                                             shape:graph_->OutputShape()
                                                          dataType:MPSDataTypeFloat16] autorelease];
        executable_ = [executable retain];
        feeds_ = [@[feed] retain];
        results_ = [@[result] retain];
      }

      queue_ = [queue retain];
      pipelines_ = [pipelines retain];
      tables_ = [tables retain];
      buffers_ = [buffers copy];
    }
  }

  ~Frame() {
    [last_results_ release];
    [last_inputs_ release];
    [last_executable_ release];
    [padded_ release];
    [results_ release];
    [feeds_ release];
    [buffers_ release];
    [tables_ release];
    [pipelines_ release];
    [executable_ release];
    [queue_ release];
  }

  py::array_t<uint8_t> Run(const py::array& rgb) const {
    TORCH_CHECK(graph_, "Expected a frame executor with a network");
    return RunFrame(rgb, nullptr, nullptr);
  }

  py::array_t<uint8_t> Finish(const py::array& rgb, const py::array& packed_residual) const {
    TORCH_CHECK(!graph_ && packed_residual.dtype().is(py::dtype::of<uint16_t>()) &&
                    (packed_residual.flags() & py::array::c_style) &&
                    packed_residual.ndim() == 4 && packed_residual.shape(0) == 1 &&
                    packed_residual.shape(1) == kInputHeight &&
                    packed_residual.shape(2) == kInputWidth && packed_residual.shape(3) == 48,
                "Expected a packed FP16-bit NHWC residual on a finish-only executor");
    return RunFrame(rgb, packed_residual.data(), nullptr);
  }

  py::tuple Capture(const py::array& rgb) const {
    TORCH_CHECK(graph_ && !fused_horizontal_ && !tensor_body_ &&
                    normalize_threads_ == kInputBytes, "Expected H14 for residual capture");
    auto residual = py::array_t<uint16_t>({1, kInputHeight, kInputWidth, 48});
    auto output = RunFrame(rgb, nullptr, residual.mutable_data());
    return py::make_tuple(output, residual);
  }

 private:
  py::array_t<uint8_t> RunFrame(const py::array& rgb, const void* packed_residual,
                               void* captured_residual) const {
    TORCH_CHECK(rgb.dtype().is(py::dtype::of<uint8_t>()) && rgb.ndim() == 3 &&
                    rgb.shape(0) == kInputHeight && rgb.shape(1) == kInputWidth &&
                    rgb.shape(2) == 3,
                "Expected a 640x480 RGB8 frame");
    auto packed = py::array_t<uint8_t, py::array::c_style>::ensure(rgb);
    auto output = py::array_t<uint8_t>({kOutputHeight, kOutputWidth, 3});
    // Keep the GIL for the shared resources of this synchronous executor.
    @autoreleasepool {
      auto input = buffers_[0];
      auto normalized = buffers_[1];
      auto residual = buffers_[2];
      auto partial = buffers_[3];
      auto result = buffers_[4];
      std::memcpy(input.contents, packed.data(), kInputBytes);
      if (packed_residual) std::memcpy(residual.contents, packed_residual, residual.length);

      auto* command = [MPSCommandBuffer commandBufferFromCommandQueue:queue_];
      TORCH_CHECK(command, "H14 could not create a command buffer");
      auto first = [[command.rootCommandBuffer retain] autorelease];
      auto encoder = [command computeCommandEncoder];
      Dispatch(encoder, pipelines_[0], {input, tables_[0], normalized}, normalize_threads_);
      [encoder endEncoding];
      if (executable_) {
        [executable_ encodeToCommandBuffer:command inputsArray:feeds_ resultsArray:results_
                       executionDescriptor:nil];
      }

      // The graph can rotate the underlying Metal command buffer while encoding.
      encoder = [command computeCommandEncoder];
      id<MTLCommandBuffer> middle = nil;
      if (tensor_body_) {
        middle = [[command.rootCommandBuffer retain] autorelease];
        tensor_body_->Encode(encoder, padded_);
        [encoder endEncoding];
        [last_executable_ encodeToCommandBuffer:command inputsArray:last_inputs_
                                    resultsArray:last_results_ executionDescriptor:nil];
        encoder = [command computeCommandEncoder];
      }
      if (fused_horizontal_) {
        Bind(encoder, pipelines_[2], {residual, normalized, tables_[1], partial});
        [encoder dispatchThreadgroups:MTLSizeMake(kInputHeight, 3, 1)
                threadsPerThreadgroup:MTLSizeMake(kFusedGroupThreads, 1, 1)];
      } else {
        auto pixels = buffers_[5];
        Dispatch(encoder, pipelines_[2], {residual, normalized, pixels}, kInputPixels * 16);
        [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        Dispatch(encoder, pipelines_[3], {pixels, tables_[1], partial}, partial.length);
      }
      [encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      Dispatch(encoder, pipelines_[1], {partial, tables_[2], result}, kOutputBytes);
      [encoder endEncoding];
      id<MTLBuffer> captured = nil;
      if (captured_residual) {
        captured = Allocate(queue_.device, residual.length, MTLResourceStorageModeShared);
        auto blit = [command blitCommandEncoder];
        [blit copyFromBuffer:residual sourceOffset:0 toBuffer:captured destinationOffset:0
                        size:residual.length];
        [blit endEncoding];
      }
      auto last = command.rootCommandBuffer;
      [command commit];
      [command waitUntilCompleted];
      TORCH_CHECK(first.status == MTLCommandBufferStatusCompleted,
                  "H14 input command failed: ", first.error.localizedDescription.UTF8String);
      TORCH_CHECK(last.status == MTLCommandBufferStatusCompleted,
                  "H14 output command failed: ", last.error.localizedDescription.UTF8String);
      TORCH_CHECK(!middle || middle.status == MTLCommandBufferStatusCompleted,
                  "H17 convolution command failed: ", middle.error.localizedDescription.UTF8String);
      std::memcpy(output.mutable_data(), result.contents, kOutputBytes);
      if (captured_residual) std::memcpy(captured_residual, captured.contents, captured.length);
    }
    return output;
  }

  std::unique_ptr<Graph> graph_;
  std::unique_ptr<TensorBody> tensor_body_;
  id<MTLBuffer> padded_ = nil;
  MPSGraphExecutable* last_executable_ = nil;
  NSArray<MPSGraphTensorData*>* last_inputs_ = nil;
  NSArray<MPSGraphTensorData*>* last_results_ = nil;
  const bool fused_horizontal_;
  const int normalize_threads_;
  id<MTLCommandQueue> queue_;
  MPSGraphExecutable* executable_ = nil;
  NSArray<id<MTLComputePipelineState>>* pipelines_;
  NSArray<id<MTLBuffer>>* tables_;
  NSArray<id<MTLBuffer>>* buffers_;
  NSArray<MPSGraphTensorData*>* feeds_ = nil;
  NSArray<MPSGraphTensorData*>* results_ = nil;
};

#include "profile_h14.h"
#include "d21a.h"
#include "d22a.h"
#include "d23a.h"

}  // namespace

PYBIND11_MODULE(_anime_h12, module) {
  pybind11::class_<Graph>(module, "Graph")
      .def(pybind11::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                          std::vector<at::Tensor>, bool>())
      .def("run", &Graph::Run);
  pybind11::class_<Frame>(module, "Frame")
      .def(pybind11::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                          std::vector<at::Tensor>, const std::string&,
                          const py::array_t<uint16_t, py::array::c_style>&,
                          const py::array_t<int32_t, py::array::c_style>&,
                          const py::array_t<int32_t, py::array::c_style>&, bool, bool, bool, bool>(),
           py::arg("weights"), py::arg("biases"), py::arg("slopes"), py::arg("shader"),
           py::arg("levels"), py::arg("horizontal"), py::arg("vertical"),
           py::arg("fused_horizontal"), py::arg("window_input"), py::arg("tensor_body"),
           py::arg("transpose_interior") = false)
      .def("run", &Frame::Run)
      .def("finish", &Frame::Finish)
      .def("capture", &Frame::Capture);
  py::class_<StageProfile>(module, "StageProfile")
      .def(py::init<Frame&, std::vector<at::Tensor>, std::vector<at::Tensor>,
                    std::vector<at::Tensor>>(), py::keep_alive<1, 2>())
      .def("run", &StageProfile::Run);
  py::class_<BodyDiagnostic>(module, "BodyDiagnostic")
      .def(py::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                    std::vector<at::Tensor>, const std::string&,
                    const py::array_t<uint16_t, py::array::c_style>&>())
      .def("input", &BodyDiagnostic::Input)
      .def("stored_input", &BodyDiagnostic::StoredInput)
      .def("run", &BodyDiagnostic::Run)
      .def("device", &BodyDiagnostic::Device);
  py::class_<SlopeDiagnostic, BodyDiagnostic>(module, "SlopeDiagnostic")
      .def(py::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                    std::vector<at::Tensor>, const std::string&,
                    const py::array_t<uint16_t, py::array::c_style>&>())
      .def("run", &SlopeDiagnostic::Run);
  py::class_<CompactSlopeDiagnostic, BodyDiagnostic>(module, "CompactSlopeDiagnostic")
      .def(py::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                    std::vector<at::Tensor>, const std::string&,
                    const py::array_t<uint16_t, py::array::c_style>&>())
      .def("run", &CompactSlopeDiagnostic::Run)
      .def("buffer_bytes", &CompactSlopeDiagnostic::BufferBytes);
}
