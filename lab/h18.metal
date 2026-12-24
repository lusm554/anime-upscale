kernel void tensor_convolution(device half* source,
                               device half* weights,
                               device half* affine,
                               device half* destination,
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    // Keep a contiguous tile for the last 64 columns.
    if (group.x == 9) {
        tensor_convolution_contiguous(source, weights, affine, destination, group, simdgroup);
        return;
    }

    constexpr int channels = 64;
    constexpr int padded_width = 642;
    constexpr int tile = 32;
    constexpr int row_taps = 3 * channels;
    constexpr auto descriptor = matmul2d_descriptor(
        tile, tile, row_taps, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> multiply;

    // Three groups cover all phases in a 192-column block.
    const int x = 6 * tile * (group.x / 3) + group.x % 3 + 3 * tile * (simdgroup / 2);
    const int output_channel = tile * (simdgroup % 2);
    const int top_left = (group.y * padded_width + x) * channels;
    constexpr auto phase_strides = array<int, 2>{1, row_taps};
    constexpr auto channel_strides = array<int, 2>{1, channels};
    using SourceExtent = extents<int, row_taps, tile>;
    using WeightExtent = extents<int, tile, row_taps>;
    using TileExtent = extents<int, tile, tile>;
    using Source = decltype(tensor(source, SourceExtent{}, phase_strides));
    using Weight = decltype(tensor(weights, WeightExtent{}, channel_strides));

    auto accum = multiply.get_destination_cooperative_tensor<Source, Weight, float>();
    for (int i = 0; i < accum.get_capacity(); ++i) {
        accum[i] = 0.0f;
    }
    for (int row = 0; row < 3; ++row) {
        const int input_offset = top_left + row * padded_width * channels;
        const int weight_offset = row * row_taps * channels + output_channel;
        auto inputs = tensor(source + input_offset, SourceExtent{}, phase_strides);
        auto filters = tensor(weights + weight_offset, WeightExtent{}, channel_strides);
        multiply.run(inputs, filters, accum);
    }

    auto bias = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    auto slope = multiply.get_destination_cooperative_tensor<Source, Weight, half>();
    bias.load(tensor(affine + output_channel, TileExtent{}, channel_strides));
    slope.load(tensor(affine + tile * channels + output_channel, TileExtent{}, channel_strides));
    for (int i = 0; i < accum.get_capacity(); ++i) {
        const half value = half(accum[i] + float(bias[i]));
        bias[i] = value >= half(0) ? value : half(value * slope[i]);
    }
    const int center = top_left + (padded_width + 1) * channels + output_channel;
    bias.store(tensor(destination + center, TileExtent{}, phase_strides));
}
