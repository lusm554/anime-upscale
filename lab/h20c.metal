#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

kernel void tensor_convolution(device half* source,
                               device half* weights,
                               device half* affine,
                               device half* destination,
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane_index [[thread_index_in_threadgroup]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int channels = 64;
    constexpr int padded_width = 642;
    constexpr int tile = 32;
    constexpr int threads = 64;
    constexpr int plane_size = (tile + 2) * channels;
    constexpr int row_stride = padded_width * channels;
    const int top_left = 2 * group.y * row_stride + tile * group.x * channels;
    const int output_channel = tile * simdgroup;

    // Transform four padded input rows into four shared F(2,3) planes.
    threadgroup half4 staged[4][plane_size / 4];
    auto rows = reinterpret_cast<device const half4*>(source + top_left);
    for (int i = lane_index; i < plane_size / 4; i += threads) {
        half4 d0 = rows[i];
        half4 d1 = rows[i + row_stride / 4];
        half4 d2 = rows[i + 2 * row_stride / 4];
        half4 d3 = rows[i + 3 * row_stride / 4];
        staged[0][i] = d0 - d2;
        staged[1][i] = d1 + d2;
        staged[2][i] = d2 - d1;
        staged[3][i] = d1 - d3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto descriptor = matmul2d_descriptor(
        tile, tile, channels, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> multiply;
    constexpr auto strides = array<int, 2>{1, channels};
    using SourceExtent = extents<int, channels, tile>;
    using WeightExtent = extents<int, tile, channels>;
    using TileExtent = extents<int, tile, tile>;
    using Source = decltype(tensor(reinterpret_cast<threadgroup half*>(staged[0]),
                                   SourceExtent{}, strides));
    using Weight = decltype(tensor(weights, WeightExtent{}, strides));

    auto upper = multiply.get_destination_cooperative_tensor<Source, Weight, float>();
    auto lower = multiply.get_destination_cooperative_tensor<Source, Weight, float>();
    for (int i = 0; i < upper.get_capacity(); ++i) {
        upper[i] = 0.0f;
        lower[i] = 0.0f;
    }
    // Keep one GEMM plane live at a time and accumulate the inverse transform.
    for (int plane = 0; plane < 4; ++plane) {
        auto product = multiply.get_destination_cooperative_tensor<Source, Weight, float>();
        for (int i = 0; i < product.get_capacity(); ++i) {
            product[i] = 0.0f;
        }
        auto transformed = reinterpret_cast<threadgroup half*>(staged[plane]);
        for (int column = 0; column < 3; ++column) {
            int weight_offset = (plane * 3 + column) * channels * channels + output_channel;
            auto inputs = tensor(transformed + column * channels, SourceExtent{}, strides);
            auto filters = tensor(weights + weight_offset, WeightExtent{}, strides);
            multiply.run(inputs, filters, product);
        }
        for (int i = 0; i < product.get_capacity(); ++i) {
            if (plane < 3) {
                upper[i] += product[i];
            }
            if (plane == 1) {
                lower[i] = product[i];
            } else if (plane > 1) {
                lower[i] -= product[i];
            }
        }
    }

    auto bias = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    auto slope = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    auto activated = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    bias.load(tensor(affine + output_channel, TileExtent{}, strides));
    slope.load(tensor(affine + tile * channels + output_channel, TileExtent{}, strides));
    const int center = top_left + row_stride + channels + output_channel;
    for (int i = 0; i < upper.get_capacity(); ++i) {
        half value = half(upper[i] + float(bias[i]));
        activated[i] = value >= half(0) ? value : half(value * slope[i]);
    }
    activated.store(tensor(destination + center, TileExtent{}, strides));
    for (int i = 0; i < lower.get_capacity(); ++i) {
        half value = half(lower[i] + float(bias[i]));
        activated[i] = value >= half(0) ? value : half(value * slope[i]);
    }
    activated.store(tensor(destination + center + row_stride, TileExtent{}, strides));
}
