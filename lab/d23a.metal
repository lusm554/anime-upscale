kernel void tensor_compact_slope(device half* source [[buffer(0)]],
                                 device half* weights [[buffer(1)]],
                                 device half* affine [[buffer(2)]],
                                 device half* destination [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    tensor_convolution_contiguous<4>(source, weights, affine, destination, group, simdgroup);
}
