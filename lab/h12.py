"""Build and load H12's Objective-C++ bridge on Apple Silicon."""

import functools
import importlib.util
from pathlib import Path
import subprocess
import sysconfig
import tempfile

import torch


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


@torch.inference_mode()
def build_body(body: torch.nn.Sequential, *, constant_parameters: bool = False):
    """Build the 18-convolution graph with persistent FP16 parameters."""
    bridge = _load_bridge()
    weights = [conv.weight.contiguous() for conv in body[::2]]
    biases = [conv.bias for conv in body[::2]]
    slopes = [activation.weight for activation in body[1::2]]
    if constant_parameters:
        weights = [weight.cpu() for weight in weights]
        biases = [bias.cpu() for bias in biases]
        slopes = [slope.cpu() for slope in slopes]
    graph = bridge.Graph(weights, biases, slopes, constant_parameters)

    def run(x: torch.Tensor) -> torch.Tensor:
        output = torch.empty((1, 48, 480, 640), dtype=x.dtype, device=x.device,
                             memory_format=torch.channels_last)
        graph.run(x, output)
        return output

    return run
