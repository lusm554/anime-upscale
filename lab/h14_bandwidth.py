"""Measure H14 and compute/memory controls under shared-memory contention."""

import argparse
import collections
import ctypes
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

import gpu_queue

_ROOT = Path(__file__).resolve().parent
_ORDER = ('h14', 'matrix', 'stream')
_SIZE = 1536
_PRODUCTS = 16
_PASSES = 8
_BUFFER = 128 * 1024 * 1024
_LARGE = 48 * 1024 * 1024
_SMALL = 16 * 1024


def _load():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'counters.dylib'
        subprocess.run(['clang++', '-O2', '-std=c++17', '-dynamiclib', '-framework',
                        'Foundation', '-framework', 'IOKit', '-lIOReport',
                        str(_ROOT / 'h14_counters.mm'), '-o', str(path)], check=True)
        lib = ctypes.CDLL(str(path))
    lib.Begin.restype = ctypes.c_bool
    lib.End.restype = ctypes.c_void_p
    lib.FreeReport.argtypes = [ctypes.c_void_p]
    lib.FreeReport.restype = None
    lib.Pressure.argtypes = [ctypes.c_int, ctypes.c_size_t]
    lib.Pressure.restype = None
    return lib


def bandwidth(histogram):
    """Estimate GB/s from equally spaced bin labels, rejecting saturated counters."""
    bins = sorted((int(k.removesuffix('GB/s')), v) for k, v in histogram.items())
    step = bins[0][0]
    if (step <= 0 or bins[-1][1] or not sum(histogram.values())
            or any(edge != i * step or hits < 0 for i, (edge, hits) in enumerate(bins, 1))):
        raise ValueError('Invalid or saturated bandwidth histogram')
    return sum((edge - step / 2) * hits for edge, hits in bins) / sum(histogram.values())


def metrics(counters, seconds):
    """Keep system residency separate from shader utilization."""
    states = counters['GPUPH']
    ticks = sum(states.values())
    return dict(amcc_gbs=bandwidth(counters['AMCC RD+WR']),
                gpu_on_pct=100 * (1 - states['OFF'] / ticks),
                cpu_copy_gbs=counters['cpu_bytes'] / seconds / 1e9)


def _measure(lib, mode, workers, work, iterations, size=_LARGE):
    lib.Pressure(workers, size)
    try:
        if work:
            work(0)
        time.sleep(0.1)
        if not lib.Begin():
            raise RuntimeError('IOReport subscription unavailable')
        samples = []
        begin = time.perf_counter_ns()
        if work:
            for i in range(iterations):
                start = time.perf_counter_ns()
                work(i)
                samples.append((time.perf_counter_ns() - start) / 1e6)
        else:
            time.sleep(0.8)
        elapsed = (time.perf_counter_ns() - begin) / 1e9
        pointer = lib.End()
        if not pointer:
            raise RuntimeError('Missing counters')
        try:
            counters = json.loads(ctypes.string_at(pointer))
        finally:
            lib.FreeReport(pointer)
        usage = lib.DeviceUtilization()
    finally:
        lib.Pressure(0, 0)
    row = dict(mode=mode, workers=workers, cpu_buffer=size if workers else 0,
               seconds=elapsed, ms=samples,
               device_pct=usage, counters=counters, **metrics(counters, elapsed))
    print(mode, workers, 'ms', round(float(np.mean(samples)), 3) if work else '-',
          'AMCC', round(row['amcc_gbs'], 1), 'GPU on', round(row['gpu_on_pct'], 1),
          'device', usage, 'CPU GB/s', round(row['cpu_copy_gbs'], 1), flush=True)
    return row


def measure(weights, blocks, sweep=False):
    """Alternate control order and memory pressure. Keep H14 synchronous."""
    sys.path.insert(0, str(_ROOT.parent))
    import torch
    import candidate

    lib = _load()
    torch.manual_seed(19)
    run = candidate.build(weights, 'h14')
    frames = []
    for i in range(1, 11):
        with Image.open(_ROOT.parent / 'frames' / f'480-{i:02}.png') as image:
            frames.append(np.array(image.convert('RGB')))
    reference = json.loads((_ROOT / 'results/13/pair-1.json').read_text())['runs'][1]['sha256']
    a, b = [torch.randn((_SIZE, _SIZE), device='mps', dtype=torch.float16) for _ in range(2)]
    out = torch.empty_like(a)
    src = torch.randn(_BUFFER // 4, device='mps')
    dst = torch.empty_like(src)
    shader = torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;
        kernel void stream(device const float4 *src, device float4 *dst,
                           uint i [[thread_position_in_grid]]) {
            dst[i] = src[i] + 1.0f;
        }
    """)

    def matrix(_):
        for _ in range(_PRODUCTS):
            torch.mm(a, b, out=out)
        torch.mps.synchronize()

    def stream(_):
        for _ in range(_PASSES):
            shader.stream(src, dst, threads=_BUFFER // 16)
        torch.mps.synchronize()

    def h14(i):
        results[i % 10] = run(frames[i % 10])

    work = dict(h14=h14, matrix=matrix, stream=stream)
    counts = dict(h14=60, matrix=180, stream=100)
    results = [None] * 10
    for fn in work.values():
        for i in range(10):
            fn(i)
    if not torch.equal(dst, src + 1) or not torch.isfinite(out).all().item():
        raise ValueError('Invalid control result')
    rows = []
    for block in range(blocks):
        rows.append(_measure(lib, 'idle', 0, None, 0))
        modes = ('h14',) if sweep else _ORDER
        conditions = [(0, 0), (2, _LARGE)]
        if sweep:
            conditions = [(0, 0), (2, _SMALL), (1, _LARGE), (2, _LARGE)]
            # Rotate each workload through all four positions.
            offset = block % 4
            conditions = conditions[offset:] + conditions[:offset]
        elif block % 2:
            conditions.reverse()
        for mode in (modes if block % 2 == 0 else modes[::-1]):
            for workers, size in conditions:
                row = _measure(lib, mode, workers, work[mode], counts[mode], size)
                if mode == 'h14':
                    hashes = [hashlib.sha256(frame.tobytes()).hexdigest() for frame in results]
                    if hashes != reference:
                        raise ValueError('H14 RGB drift')
                    row['sha256'] = hashes
                rows.append(row)
    return dict(macOS=platform.mac_ver()[0], torch=str(torch.__version__),
                chip=subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'],
                                             text=True).strip(),
                matrix_size=_SIZE, matrix_products=_PRODUCTS, stream_bytes=_BUFFER,
                stream_passes=_PASSES, rows=rows)


def summarize(rows):
    """Pool identical conditions. Controller rates are per-block averages."""
    groups = collections.defaultdict(list)
    for row in rows:
        size = row.get('cpu_buffer', _LARGE if row['workers'] else 0)
        groups[(row['mode'], row['workers'], size)].append(row)
    summary = []
    for (mode, workers, size), group in sorted(groups.items()):
        samples = [ms for row in group for ms in row['ms']]
        entry = dict(mode=mode, workers=workers, cpu_buffer=size, n=len(samples))
        for key in ('amcc_gbs', 'gpu_on_pct', 'device_pct', 'cpu_copy_gbs'):
            entry[key] = float(np.mean([row[key] for row in group]))
        if samples:
            entry['mean_ms'] = float(np.mean(samples))
            entry['p95_ms'] = float(np.percentile(samples, 95))
            base = groups[(mode, 0, 0)]
            baseline = np.mean([ms for row in base for ms in row['ms']])
            entry['delta_pct'] = float(100 * (entry['mean_ms'] / baseline - 1))
        summary.append(entry)
    return summary


def main():
    """Save per-batch histograms and per-call latencies without overwrites."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--sweep', action='store_true', help='H14 with CPU cache and DRAM controls')
    parser.add_argument('--blocks', type=int, choices=(1, 2, 4, 6), default=4)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new path')
    with gpu_queue.reserve():
        data = measure(args.weights, args.blocks, args.sweep)
    data['summary'] = summarize(data['rows'])
    with args.output.open('x') as stream:
        json.dump(data, stream, separators=(',', ':'))
        stream.write('\n')


if __name__ == '__main__':
    main()
