kernel void tensor_convolution(device half* source,
                               device half* weights,
                               device half* affine,
                               device half* destination,
                               uint2 group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    constexpr int channels = 64;
    constexpr int tile = 64;
    if (group.x == 9) {
        tensor_convolution_contiguous(source, weights, affine, destination, group, simdgroup, tile);
        return;
    }

    constexpr int padded_width = 642;
    constexpr int padded_height = 482;
    constexpr int taps = 3 * channels;
    constexpr int row_stride = padded_width * channels;
    constexpr auto descriptor = convolution2d_descriptor(
        int4(channels, tile, 1, 1), int4(taps, tile, 3, 1), int2(1, 3));
    convolution2d<descriptor, execution_simdgroups<4>> convolve;

    // Three horizontal taps are adjacent channels in each stride-3 phase.
    const int x = 3 * tile * (group.x / 3) + group.x % 3;
    const int top_left = group.y * row_stride + x * channels;
    using SourceExtent = extents<int, taps, tile, 3, 1>;
    using WeightExtent = extents<int, channels, taps, 1, 3>;
    using OutputExtent = extents<int, channels, tile, 1, 1>;
    constexpr auto source_strides = array<int, 4>{1, taps, row_stride, padded_height * row_stride};
    constexpr auto output_strides = array<int, 4>{1, taps, row_stride, padded_height * row_stride};

    auto inputs = tensor(source + top_left, SourceExtent{}, source_strides);
    auto filters = tensor(weights, WeightExtent{});
    auto accum = convolve.get_destination_cooperative_tensor<decltype(inputs), decltype(filters),
                                                            float>();
    // MPP measures the offset from the filter center within the input tile.
    convolve.set_offsets(int2(0, 1));
    convolve.run(inputs, filters, accum);

    auto bias = convolve.get_destination_cooperative_tensor<decltype(inputs), decltype(filters),
                                                           half>();
    auto slope = convolve.get_destination_cooperative_tensor<decltype(inputs), decltype(filters),
                                                            half>();
    bias.load(tensor(affine, OutputExtent{}));
    slope.load(tensor(affine + tile * channels, OutputExtent{}));
    for (int i = 0; i < accum.get_capacity(); ++i) {
        const half value = half(accum[i] + float(bias[i]));
        bias[i] = value >= half(0) ? value : half(value * slope[i]);
    }
    const int center = top_left + row_stride + channels;
    bias.store(tensor(destination + center, OutputExtent{}, output_strides));
}
