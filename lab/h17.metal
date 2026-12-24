#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

inline void tensor_convolution_contiguous(device half* source,
                                          device half* weights,
                                          device half* affine,
                                          device half* destination,
                                          uint2 group,
                                          uint simdgroup) {
    constexpr int channels = 64;
    constexpr int padded_width = 642;
    constexpr int tile = 32;
#ifdef WIDE_TENSOR_TILE
    constexpr int output_tile = channels;
#else
    constexpr int output_tile = tile;
#endif
    constexpr int channel_tiles = channels / output_tile;
    constexpr int columns_per_group = 4 * tile / channel_tiles;
    constexpr auto descriptor = matmul2d_descriptor(
        tile, output_tile, channels, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> multiply;
    const int x = columns_per_group * group.x + tile * (simdgroup / channel_tiles);
    const int output_channel = output_tile * (simdgroup % channel_tiles);
    const int top_left = (group.y * padded_width + x) * channels;
    constexpr auto strides = array<int, 2>{1, channels};
    using SourceExtent = extents<int, channels, tile>;
    using WeightExtent = extents<int, output_tile, channels>;
    using TileExtent = extents<int, output_tile, tile>;
    using Source = decltype(tensor(source, SourceExtent{}, strides));
    using Weight = decltype(tensor(weights, WeightExtent{}, strides));

    auto accum = multiply.get_destination_cooperative_tensor<Source, Weight, float>();
    for (int i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }
    for (int row = 0; row < 3; ++row) {
        for (int column = 0; column < 3; ++column) {
            const int input_offset = top_left + (row * padded_width + column) * channels;
            const int weight_offset = (row * 3 + column) * channels * channels + output_channel;
            auto inputs = tensor(source + input_offset, SourceExtent{}, strides);
            auto filters = tensor(weights + weight_offset, WeightExtent{}, strides);
            multiply.run(inputs, filters, accum);
        }
    }

    auto bias = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    auto slope = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    bias.load(tensor(affine + output_channel, TileExtent{}, strides));
    slope.load(tensor(affine + tile * channels + output_channel, TileExtent{}, strides));
    for (int i = 0; i < accum.get_capacity(); ++i) {
        const half value = half(accum[i] + float(bias[i]));
        bias[i] = value >= half(0) ? value : half(value * slope[i]);
    }
    const int center = top_left + (padded_width + 1) * channels + output_channel;
    bias.store(tensor(destination + center, TileExtent{}, strides));
}

#ifndef PHASE_X
kernel void tensor_convolution(device half* source,
                               device half* weights,
                               device half* affine,
                               device half* destination,
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    tensor_convolution_contiguous(source, weights, affine, destination, group, simdgroup);
}
#endif
