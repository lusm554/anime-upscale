"""Serial AnimeVideo v3 inference for 640x480 RGB8 on Apple Silicon."""

import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from realesrgan import load_model


_FINISH = """
#include <metal_stdlib>
using namespace metal;

// Reconstruct PixelShuffle(4) and the nearest-neighbor skip in FP16.
kernel void finish(device const half *res, device const half *x,
                   device uchar *dst, uint i [[thread_position_in_grid]]) {
    uint y = i / 2560, w = i % 2560;
    uint src = (y / 4) * 640 + w / 4;
    uint phase = (y % 4) * 4 + w % 4;
    for (uint c = 0; c < 3; ++c) {
#ifdef WINDOW_INPUT
        half skip = x[src * 32 + 12 + c];
#else
        half skip = x[src * 3 + c];
#endif
        half value = res[src * 48 + c * 16 + phase] + skip;
        dst[i * 3 + c] = uchar(rint(clamp(value, half(0), half(1)) * half(255)));
    }
}
"""


_RESIZE = """
// Pillow rounds and clips RGB8 after each pass, even for the intermediate.
inline uchar filter_channel(device const uchar *src, device const int *row,
                            uint step, uint length) {
    int total = 1 << 21;
    for (uint j = 0; j < 16; ++j) {
        uint pos = min(uint(row[0]) + j, length - 1);
        total += int(src[pos * step]) * row[j + 1];
    }
    return uchar(clamp(total >> 22, 0, 255));
}

kernel void horizontal(device const uchar *src, device const int *table,
                       device uchar *dst, uint i [[thread_position_in_grid]]) {
    uint x = (i / 3) % 960, y = i / (960 * 3);
    dst[i] = filter_channel(src + y * 2560 * 3 + i % 3, table + x * 17, 3, 2560);
}

kernel void vertical(device const uchar *src, device const int *table,
                     device uchar *dst, uint i [[thread_position_in_grid]]) {
    uint y = i / (960 * 3);
    dst[i] = filter_channel(src + i % (960 * 3), table + y * 17, 960 * 3, 1920);
}
"""


_FUSED_HORIZONTAL = """
#include <metal_stdlib>
using namespace metal;

kernel void finish_horizontal(device const half4 *res, device const half *normalized,
                              device const int *table, device uchar *partial,
                              uint2 group [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
    // Each packed vector contains the four vertical phases of one column.
    threadgroup uchar4 row[2560];
    uint y = group.x, c = group.y;
    for (uint u = lane; u < 640; u += 320) {
        uint pixel = y * 640 + u;
        half4 skip = half4(normalized[pixel * 3 + c]);
        uchar4 phases[4];
        for (uint r = 0; r < 4; ++r) {
            half4 value = res[pixel * 12 + c * 4 + r] + skip;
            phases[r] = uchar4(rint(clamp(value, half4(0), half4(1)) * half4(255)));
        }
        for (uint p = 0; p < 4; ++p) {
            row[u * 4 + p] = uchar4(phases[0][p], phases[1][p], phases[2][p], phases[3][p]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint x = lane; x < 960; x += 320) {
        device const int *weights = table + x * 17;
        int4 total = int4(1 << 21);
        for (uint j = 0; j < 16; ++j) {
            uint pos = min(uint(weights[0]) + j, 2559u);
            total += int4(row[pos]) * weights[j + 1];
        }
        uchar4 value = uchar4(clamp(total >> 22, int4(0), int4(255)));
        for (uint r = 0; r < 4; ++r) {
            partial[((4 * y + r) * 960 + x) * 3 + c] = value[r];
        }
    }
}
"""


_PRELU = """
kernel void activate(device half4 *x, device const half4 *slope,
                     uint i [[thread_position_in_grid]]) {
#if defined(REVERSE_BLOCKS)
    // Visit 1024-vector blocks in reverse, preserving order within each block.
    i = (4915199u - i) ^ 1023u;
#elif defined(REVERSE_ROWS)
    // At one half4 per thread, each row has 640 * 16 threads.
    i = (479u - i / 10240u) * 10240u + i % 10240u;
#endif
    for (uint j = 0; j < VECTORS_PER_THREAD; ++j) {
        uint index = i * VECTORS_PER_THREAD + j;
        half4 z = x[index];
        x[index] = select(z * slope[index & 15u], z, z > half4(0));
    }
}
"""


def _activated_body(body, shader, channels_per_thread, group_size=None):
    """Replace PReLU on fresh convolution outputs only, preserving the skip."""
    blocks = [(body[i], body[i + 1].weight) for i in range(0, 34, 2)]
    for _, weight in blocks:
        if (weight.shape != (64,) or weight.dtype != torch.float16
                or not weight.is_contiguous() or weight.storage_offset()):
            raise RuntimeError('Expected 64 packed FP16 PReLU slopes')

    def run(x):
        for conv, weight in blocks:
            x = conv(x)
            _check_layout(x, 64)
            if x.storage_offset():
                raise RuntimeError('Expected zero storage offset for half4')
            threads = x.numel() // channels_per_thread
            if group_size is None:
                shader.activate(x, weight, threads=threads)
            else:
                shader.activate(x, weight, threads=[threads], group_size=[group_size])
        return body[-1](x)

    return run


def _striped_body(body):
    """Keep 18 context rows for 18 padded 3x3 convolutions at internal seams."""
    def run(x):
        pieces = []
        for start in range(0, 480, 160):
            top = max(0, start - 18)
            bottom = min(480, start + 160 + 18)
            stripe = x[:, :, top:bottom, :]
            if stripe.storage_offset():
                stripe = stripe.clone(memory_format=torch.channels_last)
            offset = start - top
            pieces.append(body(stripe)[:, :, offset:offset + 160, :])
        return torch.cat(pieces, dim=2).contiguous(memory_format=torch.channels_last)

    return run


def _sinc(x: float) -> float:
    angle = x * math.pi
    return math.sin(angle) / angle if angle else 1.0


def _table(length: int, output: int) -> np.ndarray:
    """Pack each 8:3 Lanczos window as its start and 16 signed Q22 weights."""
    scale = length / output
    radius = 3 * scale
    rows = np.zeros((output, 17), dtype=np.int32)
    for j, row in enumerate(rows):
        center = (j + 0.5) * scale
        start = max(0, int(center - radius + 0.5))
        end = min(length, int(center + radius + 0.5))
        row[0] = start
        taps = []
        total = 0.0
        for i in range(start, end):
            x = (i - center + 0.5) * (1 / scale)
            weight = _sinc(x) * _sinc(x / 3) if -3 <= x < 3 else 0.0
            taps.append(weight)
            total += weight
        for index, weight in enumerate(taps, 1):
            row[index] = int(weight / total * (1 << 22) + math.copysign(0.5, weight))
    return rows


def _check_layout(tensor: torch.Tensor, channels: int) -> None:
    if (tensor.shape != (1, channels, 480, 640)
            or tensor.dtype != torch.float16
            or not tensor.is_contiguous(memory_format=torch.channels_last)):
        raise RuntimeError('Metal finish requires packed channels-last FP16')


def build(weights: Path, method: str):
    """Build a synchronous RGB8 to 960x720 RGB8 predictor for one frame."""
    if method not in ('metal', 'gpu', 'h3', 'h4', 'h6', 'h7', 'h8', 'h9', 'h10',
                      'h11', 'h12', 'h13', 'h14', 'h15', 'h16', 'h17', 'h18',
                      'h26b'):
        raise ValueError(f'Unsupported method {method!r}')
    torch.set_num_threads(2)
    device = 'cpu' if method == 'h26b' else 'mps'
    model = load_model(weights / 'anime.pth').to(device, dtype=torch.float16)
    body = model[:-1]
    if method in ('h14', 'h15', 'h16', 'h17', 'h18', 'h26b'):
        from lab import h12
        fused_horizontal = method == 'h15'
        shader = (_FUSED_HORIZONTAL if fused_horizontal else _FINISH) + _RESIZE
        return h12.build_frame(body, shader, _table(2560, 960), _table(1920, 720),
                               fused_horizontal=fused_horizontal, window_input=method == 'h16',
                               tensor_body=method if method in ('h17', 'h18') else None,
                               narrow_first_layer=method == 'h26b')
    use_gpu = method != 'metal'
    source_code = _FINISH + (_RESIZE if use_gpu else '')
    channels_per_thread = {
        'h3': 4, 'h6': 8, 'h7': 4, 'h8': 4, 'h9': 4, 'h10': 4, 'h11': 4,
    }.get(method)
    if channels_per_thread:
        source_code += f'#define VECTORS_PER_THREAD {channels_per_thread // 4}u\n'
        if method in ('h8', 'h10', 'h11'):
            source_code += '#define REVERSE_ROWS\n'
        elif method == 'h9':
            source_code += '#define REVERSE_BLOCKS\n'
        source_code += _PRELU
    shader = torch.mps.compile_shader(source_code)
    if channels_per_thread:
        body = _activated_body(
            body, shader, channels_per_thread, group_size=256 if method == 'h10' else None
        )
    if method == 'h4':
        body = _striped_body(body)
    if method in ('h12', 'h13'):
        from lab import h12
        body = h12.build_body(body, constant_parameters=method == 'h13')
    if use_gpu:
        horizontal = torch.from_numpy(_table(2560, 960)).to('mps')
        vertical = torch.from_numpy(_table(1920, 720)).to('mps')
    if method == 'h11':
        input_buffer = torch.empty((480, 640, 3), dtype=torch.uint8, device='mps')
        host_storage = torch.mps._host_alias_storage(input_buffer.untyped_storage())
        input_host = torch.empty(0, dtype=torch.uint8, device='cpu').set_(
            host_storage, 0, input_buffer.shape, input_buffer.stride()
        )

    @torch.inference_mode()
    def transform(rgb: np.ndarray) -> np.ndarray:
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError('Expected a 640x480 RGB8 frame')
        source = torch.from_numpy(np.ascontiguousarray(rgb))
        if method == 'h7':
            # Keep source alive until the blocking output copy completes.
            x = source.to('mps', dtype=torch.float16, non_blocking=True)
        elif method == 'h11':
            # Order GPU accesses on both sides of the host write to shared storage.
            torch.mps.synchronize()
            input_host.copy_(source)
            torch.mps.synchronize()
            x = input_buffer.to(dtype=torch.float16)
        else:
            x = source.to('mps', dtype=torch.float16)
        x = x.permute(2, 0, 1)[None] / 255
        _check_layout(x, 3)
        residual = body(x)
        _check_layout(residual, 48)
        pixels = torch.empty((1920, 2560, 3), dtype=torch.uint8, device='mps')
        shader.finish(residual, x, pixels, threads=1920 * 2560)
        if use_gpu:
            temp = torch.empty((1920, 960, 3), dtype=torch.uint8, device='mps')
            output = torch.empty((720, 960, 3), dtype=torch.uint8, device='mps')
            shader.horizontal(pixels, horizontal, temp, threads=temp.numel())
            shader.vertical(temp, vertical, output, threads=output.numel())
            return output.cpu().numpy()
        image = Image.fromarray(pixels.cpu().numpy())
        return np.asarray(image.resize((960, 720), Image.Resampling.LANCZOS))

    return transform
