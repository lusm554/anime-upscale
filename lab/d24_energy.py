"""Check system ANE0 activity around Core ML predictions outside timed runs."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parents[1]
_MODES = {'N': 'CPU_AND_NE', 'G': 'CPU_AND_GPU', 'A': 'ALL'}


def _load():
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'energy.dylib'
        subprocess.run(['clang++', '-O2', '-dynamiclib', '-framework', 'Foundation',
                        '-lIOReport', str(Path(__file__).with_suffix('.mm')), '-o', str(path)],
                       check=True)
        lib = ctypes.CDLL(str(path))
    lib.StartEnergy.restype = ctypes.c_bool
    lib.ReadMillijoules.restype = ctypes.c_int64
    lib.StopEnergy.restype = None
    return lib


def _inputs():
    import torch

    levels = torch.arange(256, dtype=torch.uint8).to('mps', dtype=torch.float16)
    lut = (levels[None, None, None, :] / 255).cpu().numpy().reshape(256)
    inputs = []
    for index in range(1, 11):
        with Image.open(_ROOT / 'frames' / f'480-{index:02}.png') as image:
            rgb = np.array(image.convert('RGB'))
        inputs.append({'rgb': np.ascontiguousarray(lut[rgb].transpose(2, 0, 1)[None])})
    return inputs


def _sample(lib, work):
    if lib.ReadMillijoules() < 0:
        raise RuntimeError('ANE0 energy counter unavailable')
    start = time.perf_counter()
    work()
    elapsed = time.perf_counter() - start
    energy = lib.ReadMillijoules()
    if energy < 0:
        raise RuntimeError('Invalid ANE0 delta')
    return dict(seconds=elapsed, millijoules=energy, milliwatts=energy / elapsed)


def measure(compiled, modes, cycles):
    """Measure the same ten inputs per cycle, plus a matched idle interval."""
    import coremltools as ct
    from coremltools.models import CompiledMLModel

    inputs = _inputs()
    lib = _load()
    if not lib.StartEnergy():
        raise RuntimeError('IOReport subscription unavailable')
    rows = []
    try:
        for mode in modes:
            model = CompiledMLModel(str(compiled.resolve()), compute_units=ct.ComputeUnit[_MODES[mode]])

            def predict():
                for features in inputs:
                    output = model.predict(features)['residual']
                    if output.shape != (1, 48, 480, 640) or output.dtype not in (np.float16, np.float32):
                        raise ValueError('Invalid residual')

            predict()
            samples = [_sample(lib, predict) for _ in range(cycles)]
            duration = sum(s['seconds'] for s in samples)
            idle = _sample(lib, lambda: time.sleep(duration))
            rows.append(dict(mode=mode, samples=samples, idle=idle))
            print(mode, samples, idle, flush=True)
            del model
    finally:
        lib.StopEnergy()
    return dict(counter='Energy Model / ANE0', scope='system', modes=_MODES, rows=rows,
                frames_per_cycle=len(inputs), warmup=len(inputs),
                input_sha256=[hashlib.sha256(x['rgb'].tobytes()).hexdigest() for x in inputs])


def main():
    """Write a fresh activity report or run the same load under Instruments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('compiled', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--modes', default='NGAAGN')
    parser.add_argument('--cycles', type=int, default=4)
    args = parser.parse_args()
    if not args.modes or set(args.modes) - _MODES.keys() or args.cycles < 1:
        parser.error('Expected modes N, G or A and positive cycles')
    if args.output and args.output.exists():
        parser.error('Choose a new report')
    report = measure(args.compiled, args.modes, args.cycles)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write('\n')


if __name__ == '__main__':
    main()
