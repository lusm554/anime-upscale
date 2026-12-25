// Diagnostic-only scalar slope loaded from the start of the affine slope tile.
kernel void tensor_scalar_slope(device half* source [[buffer(0)]],
                                device half* weights [[buffer(1)]],
                                device half* affine [[buffer(2)]],
                                device half* destination [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    tensor_convolution_contiguous<3>(source, weights, affine, destination, group, simdgroup);
}
