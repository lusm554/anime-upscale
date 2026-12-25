// Added only to the D21A library. The P variant is the H17 entry point.
kernel void tensor_conv_only(device half* source [[buffer(0)]],
                             device half* wfours [[buffer(1)]],
                             device half* destination [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    tensor_convolution_contiguous<0>(source, wfours, nullptr, destination, group, simdgroup);
}

kernel void tensor_conv_bias(device half* source [[buffer(0)]],
                             device half* wfours [[buffer(1)]],
                             device half* bias [[buffer(2)]],
                             device half* destination [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    tensor_convolution_contiguous<1>(source, wfours, bias, destination, group, simdgroup);
}

// Each vector holds four channels. Insertion writes the full zero border.
kernel void insert_border(device const half4* dense, device half4* padded,
                          uint index [[thread_position_in_grid]]) {
    uint pixel = index / 16;
    uint x = pixel % 642;
    uint y = pixel / 642;
    uint channel = index % 16;
    padded[index] = (x == 0 || x == 641 || y == 0 || y == 481)
        ? half4(0) : dense[((y - 1) * 640 + x - 1) * 16 + channel];
}

kernel void remove_border(device const half4* padded, device half4* dense,
                          uint index [[thread_position_in_grid]]) {
    uint pixel = index / 16;
    uint x = pixel % 640;
    uint y = pixel / 640;
    dense[index] = padded[((y + 1) * 642 + x + 1) * 16 + index % 16];
}
