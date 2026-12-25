"""Build and load the MPSGraph Objective-C++ bridge on Apple Silicon."""

import functools
import importlib.util
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import numpy as np
import torch


_NORMALIZE = """
kernel void normalize(device const uchar *rgb, device const half *levels,
                      device half *dst, uint i [[thread_position_in_grid]]) {
    dst[i] = levels[rgb[i]];
}
"""

_NORMALIZE_WINDOWS = """
kernel void normalize(device const uchar *rgb, device const half *levels,
                      device half *dst, uint i [[thread_position_in_grid]]) {
    int x = int(i % 640), y = int(i / 640);
    device half *window = dst + i * 32;
    for (int r = 0; r < 3; ++r) {
        for (int s = 0; s < 3; ++s) {
            int col = x + s - 1, row = y + r - 1;
            int tap = 3 * (3 * r + s);
            if (col >= 0 && col < 640 && row >= 0 && row < 480) {
                int source = 3 * (row * 640 + col);
                for (int c = 0; c < 3; ++c) {
                    window[tap + c] = levels[rgb[source + c]];
                }
            } else {
                for (int c = 0; c < 3; ++c) {
                    window[tap + c] = half(0);
                }
            }
        }
    }
    for (int tap = 27; tap < 32; ++tap) {
        window[tap] = half(0);
    }
}
"""


@functools.cache
def _load_bridge():
    torch_dir = Path(torch.__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='anime-h12-') as directory:
        library = torch_dir / 'lib'
        extension = Path(directory) / ('_anime_h12' + sysconfig.get_config_var('EXT_SUFFIX'))
        subprocess.run([
            'clang++', '-std=c++20', '-O2', '-bundle',
            '-undefined', 'dynamic_lookup',
            '-isystem', str(torch_dir / 'include'),
            '-isystem', sysconfig.get_path('include'),
            str(Path(__file__).with_suffix('.mm')),
            '-L', str(library), '-rpath', str(library),
            '-ltorch_python', '-ltorch_cpu', '-lc10',
            '-framework', 'Foundation', '-framework', 'Metal',
            '-framework', 'MetalPerformanceShaders',
            '-framework', 'MetalPerformanceShadersGraph',
            '-o', str(extension),
        ], check=True)
        spec = importlib.util.spec_from_file_location('_anime_h12', extension)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
    return bridge


def _parameters(body: torch.nn.Sequential, constant_parameters: bool):
    weights = [conv.weight.contiguous() for conv in body[::2]]
    biases = [conv.bias for conv in body[::2]]
    slopes = [activation.weight for activation in body[1::2]]
    if constant_parameters:
        return tuple([tensor.cpu() for tensor in group] for group in (weights, biases, slopes))
    return weights, biases, slopes


@torch.inference_mode()
def build_body(body: torch.nn.Sequential, *, constant_parameters: bool = False):
    """Build the 18-convolution graph with persistent FP16 parameters."""
    bridge = _load_bridge()
    graph = bridge.Graph(*_parameters(body, constant_parameters), constant_parameters)

    def run(x: torch.Tensor) -> torch.Tensor:
        output = torch.empty((1, 48, 480, 640), dtype=x.dtype, device=x.device,
                             memory_format=torch.channels_last)
        graph.run(x, output)
        return output

    return run


@torch.inference_mode()
def normalization_levels() -> np.ndarray:
    """Return the H14 byte-to-FP16 LUT using H13's MPS division."""
    levels = torch.arange(256, dtype=torch.uint8).to('mps', dtype=torch.float16)
    return (levels[None, None, None, :] / 255).cpu().numpy().reshape(256)


def _transpose_convolution_filter(weight: torch.Tensor) -> torch.Tensor:
    """Pack the forward filter for the corresponding input-gradient operator."""
    return weight.transpose(0, 1).flip((2, 3)).contiguous()


@torch.inference_mode()
def build_frame(body: torch.nn.Sequential, shader: str,
                horizontal: np.ndarray, vertical: np.ndarray, *,
                fused_horizontal: bool = False, window_input: bool = False,
                tensor_body: str | None = None, return_executor: bool = False,
                transpose_interior: bool = False):
    """Build the synchronous Metal frame executor."""
    if fused_horizontal and window_input:
        raise ValueError('Fused horizontal kernel requires a packed RGB skip')
    if tensor_body and window_input:
        raise ValueError('TensorOps body requires the 3×3 input convolution')
    if tensor_body and transpose_interior:
        raise ValueError('Transposed interior requires the full MPSGraph body')
    bridge = _load_bridge()
    levels = normalization_levels()
    weights, biases, slopes = _parameters(body, True)
    if transpose_interior:
        weights[1:-1] = [_transpose_convolution_filter(weight) for weight in weights[1:-1]]
    if window_input:
        # Match the Metal window order: row, column, then RGB channel.
        taps = weights[0].permute(0, 2, 3, 1).reshape(64, 27)
        packed = taps.new_zeros((64, 32, 1, 1))
        packed[:, :27, 0, 0] = taps
        weights[0] = packed
        shader = '#define WINDOW_INPUT\n' + shader + _NORMALIZE_WINDOWS
    else:
        shader += _NORMALIZE
    if tensor_body:
        shader += Path(__file__).with_name('h17.metal').read_text(encoding='utf-8')
        if tensor_body == 'h18':
            shader = '#define PHASE_X\n' + shader
            shader += Path(__file__).with_name('h18.metal').read_text(encoding='utf-8')
    executor = bridge.Frame(weights, biases, slopes, shader,
                            levels.view(np.uint16), horizontal, vertical,
                            fused_horizontal, window_input, bool(tensor_body), transpose_interior)
    return executor if return_executor else executor.run
