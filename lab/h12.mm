#include <ATen/native/mps/OperationUtils.h>
#include <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <pybind11/stl.h>
#include <torch/csrc/utils/pybind.h>

#include <utility>
#include <vector>

namespace {

constexpr int kConvolutions = 18;

MPSGraphTensorData* TensorData(const at::Tensor& tensor, MPSShape* shape,
                              c10::MemoryFormat layout = c10::MemoryFormat::Contiguous) {
  int64_t elements = 1;
  for (NSNumber* size in shape) {
    elements *= size.longLongValue;
  }
  TORCH_CHECK(tensor.is_mps() && tensor.scalar_type() == at::kHalf &&
                  tensor.is_contiguous(layout) && tensor.storage_offset() == 0 &&
                  tensor.numel() == elements,
              "H12 requires packed FP16 MPS tensors with zero storage offset");
  return [[[MPSGraphTensorData alloc]
      initWithMTLBuffer:at::native::mps::getMTLBufferStorage(tensor)
                  shape:shape
               dataType:MPSDataTypeFloat16] autorelease];
}

class Graph {
 public:
  Graph(std::vector<at::Tensor> weights, std::vector<at::Tensor> biases,
        std::vector<at::Tensor> slopes)
      : weights_(std::move(weights)), biases_(std::move(biases)),
        slopes_(std::move(slopes)) {
    TORCH_CHECK(weights_.size() == kConvolutions && biases_.size() == kConvolutions &&
                    slopes_.size() == kConvolutions - 1,
                "H12 requires 18 convolutions and 17 PReLUs");
    @autoreleasepool {
      graph_ = [[[MPSGraph alloc] init] autorelease];
      input_ = [graph_ placeholderWithShape:@[@1, @480, @640, @3]
                                  dataType:MPSDataTypeFloat16 name:nil];
      MPSGraphTensor* current = input_;
      NSMutableDictionary* parameters = [NSMutableDictionary dictionary];
      auto descriptor = [MPSGraphConvolution2DOpDescriptor
          descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1
                           groups:1 paddingLeft:1 paddingRight:1 paddingTop:1 paddingBottom:1
                     paddingStyle:MPSGraphPaddingStyleExplicit
                       dataLayout:MPSGraphTensorNamedDataLayoutNHWC
                    weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
      for (int layer = 0; layer < kConvolutions; ++layer) {
        int in_channels = layer == 0 ? 3 : 64;
        int out_channels = layer == kConvolutions - 1 ? 48 : 64;
        MPSShape* weight_shape = @[@(out_channels), @(in_channels), @3, @3];
        MPSShape* channel_shape = @[@1, @1, @1, @(out_channels)];
        auto weight = [graph_ placeholderWithShape:weight_shape
                                         dataType:MPSDataTypeFloat16 name:nil];
        auto bias = [graph_ placeholderWithShape:channel_shape
                                       dataType:MPSDataTypeFloat16 name:nil];
        parameters[weight] = TensorData(weights_[layer], weight_shape);
        parameters[bias] = TensorData(biases_[layer], channel_shape);
        current = [graph_ convolution2DWithSourceTensor:current weightsTensor:weight
                                             descriptor:descriptor name:nil];
        current = [graph_ additionWithPrimaryTensor:current secondaryTensor:bias name:nil];
        if (layer < kConvolutions - 1) {
          auto slope = [graph_ placeholderWithShape:channel_shape
                                           dataType:MPSDataTypeFloat16 name:nil];
          parameters[slope] = TensorData(slopes_[layer], channel_shape);
          current = [graph_ leakyReLUWithTensor:current alphaTensor:slope name:nil];
        }
      }
      parameters_ = [parameters copy];
      [graph_ retain];
      [input_ retain];
      [current retain];
      output_ = current;
    }
  }

  ~Graph() {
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

 private:
  // Keep the underlying PyTorch allocations alive while tensor data wraps them.
  std::vector<at::Tensor> weights_;
  std::vector<at::Tensor> biases_;
  std::vector<at::Tensor> slopes_;
  MPSGraph* graph_;
  MPSGraphTensor* input_;
  MPSGraphTensor* output_;
  NSDictionary* parameters_;
};

}  // namespace

PYBIND11_MODULE(_anime_h12, module) {
  pybind11::class_<Graph>(module, "Graph")
      .def(pybind11::init<std::vector<at::Tensor>, std::vector<at::Tensor>,
                          std::vector<at::Tensor>>())
      .def("run", &Graph::Run);
}
