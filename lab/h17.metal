#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

template <int composition = 2>
inline void tensor_convolution_contiguous(device half* source,
                                          device half* weights,
                                          device half* affine,
                                          device half* destination,
                                          uint2 group,
                                          uint simdgroup) {
    constexpr int channels = 64;
    constexpr int padded_width = 642;
    constexpr int tile = 32;
    constexpr auto descriptor = matmul2d_descriptor(
        tile, tile, channels, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> multiply;
    const int x = channels * group.x + tile * (simdgroup / 2);
    const int output_channel = tile * (simdgroup % 2);
    const int top_left = (group.y * padded_width + x) * channels;
    constexpr auto strides = array<int, 2>{1, channels};
    using SourceExtent = extents<int, channels, tile>;
    using WeightExtent = extents<int, tile, channels>;
    using TileExtent = extents<int, tile, tile>;
    using Source = decltype(tensor(source, SourceExtent{}, strides));
    using Weight = decltype(tensor(weights, WeightExtent{}, strides));

#ifdef HALF_ACCUMULATOR
    using Accumulator = half;
#else
    using Accumulator = float;
#endif
    auto accum = multiply.get_destination_cooperative_tensor<Source, Weight, Accumulator>();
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

    auto result = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    if constexpr (composition > 0) {
        result.load(tensor(affine + output_channel, TileExtent{}, strides));
    }
    if constexpr (composition == 2) {
        auto slope = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
        slope.load(tensor(affine + tile * channels + output_channel, TileExtent{}, strides));
        for (int i = 0; i < accum.get_capacity(); ++i) {
            const half value = half(float(accum[i]) + float(result[i]));
            result[i] = value >= half(0) ? value : half(value * slope[i]);
        }
    } else if constexpr (composition == 3) {
        const half slope = affine[tile * channels];
        for (int i = 0; i < accum.get_capacity(); ++i) {
            const half value = half(float(accum[i]) + float(result[i]));
            result[i] = value >= half(0) ? value : half(value * slope);
        }
    } else if constexpr (composition == 4) {
        for (int i = 0; i < result.get_capacity(); ++i) {
            if (result.is_valid_element(i)) {
                // The first tensor coordinate is the output channel within this tile.
                const int column = result.get_multidimensional_index(i)[0];
                const half slope = affine[tile * channels + output_channel + column];
                const half value = half(float(accum[i]) + float(result[i]));
                result[i] = value >= half(0) ? value : half(value * slope);
            }
        }
    } else {
        for (int i = 0; i < accum.get_capacity(); ++i) {
            if constexpr (composition == 1) {
                result[i] = half(float(accum[i]) + float(result[i]));
            } else {
                result[i] = half(accum[i]);
            }
        }
    }
    const int center = top_left + (padded_width + 1) * channels + output_channel;
    result.store(tensor(destination + center, TileExtent{}, strides));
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
