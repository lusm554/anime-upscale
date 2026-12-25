"""Sweep nominal Conv2–17 MACs, retaining all H14 feature shapes and operators."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

import gpu_queue
import h14_bandwidth

_ROOT = Path(__file__).resolve().parent
_CASES = ('point', 'quarter', 'half', 'three_quarters', 'h14', 'row', 'column', 'masked')
_DENSE = dict(point=0, quarter=4, half=8, three_quarters=12, h14=16)
_PIXELS = 480 * 640


def kernels(case):
    """Spread full 3×3 filters evenly across 16 layers. Other layers use 1×1."""
    if case in _DENSE:
        count = _DENSE[case]
        return [(3, 3) if (i + 1) * count // 16 > i * count // 16 else (1, 1)
                for i in range(16)]
    return [dict(row=(1, 3), column=(3, 1), masked=(3, 3))[case]] * 16


def macs(case):
    """Count direct dense convolution MACs including padding, not hardware instructions."""
    inner = _PIXELS * 64 * 64 * sum(h * w for h, w in kernels(case))
    return dict(inner=inner, total=inner + _PIXELS * 9 * (3 * 64 + 64 * 48))


def schedule():
    """Balance run positions and immediate predecessor effects with a Williams design."""
    for shift in range(8):
        yield [_CASES[(i + shift) % 8] for i in (0, 1, 7, 2, 6, 3, 5, 4)]


def _build(weights, case):
    import torch
    import candidate
    from lab import h12

    body = candidate.load_model(weights / 'anime.pth').to('mps', dtype=torch.float16)[:-1]
    with torch.inference_mode():
        for conv, (height, width) in zip(body[2:-1:2], kernels(case), strict=True):
            weight = conv.weight
            if case == 'masked':
                center = weight[:, :, 1, 1].clone()
                weight.zero_()
                weight[:, :, 1, 1] = center
            elif (height, width) != (3, 3):
                y, x = 1 - height // 2, 1 - width // 2
                crop = weight[:, :, y:y + height, x:x + width].contiguous()
                conv.weight = torch.nn.Parameter(crop, requires_grad=False)
        plain = h12.build_frame(body, candidate._FINISH + candidate._RESIZE,
                                candidate._table(2560, 960), candidate._table(1920, 720))
        profile = h12._load_bridge().StageProfile(plain.__self__, *h12._parameters(body, True))
    return plain, profile


def _digest(output):
    if output.shape != (720, 960, 3) or output.dtype != np.uint8:
        raise ValueError('Invalid output format')
    return hashlib.sha256(output.tobytes()).hexdigest()


def summarize(rows):
    """Report full frame, whole GPU graph and isolated interior GPU spans separately."""
    summary = {}
    for case in _CASES:
        blocks = [row for row in rows if row['case'] == case]
        stats = dict(macs=macs(case), kernels=kernels(case))
        for key in ('frame', 'graph', 'inner'):
            samples = np.array([v for row in blocks for v in row[key]])
            if not np.isfinite(samples).all() or not (samples > 0).all():
                raise ValueError('Invalid duration')
            stats[key] = dict(mean_ms=float(samples.mean()),
                              p95_ms=float(np.percentile(samples, 95)))
        summary[case] = stats
    return summary


def _traffic(models, frames, hashes):
    # Separate continuous calls so hashing and profile modes do not affect AMCC.
    lib = h14_bandwidth._load()
    rows = []
    outputs = [None] * 10
    for order in list(schedule())[::2]:
        rows.append(h14_bandwidth._measure(lib, 'idle', 0, None, 0))
        for case in order:
            plain, _ = models[case]

            def work(index, run=plain):
                outputs[index % 10] = run(frames[index % 10])

            rows.append(h14_bandwidth._measure(lib, case, 0, work, 50))
            if [_digest(output) for output in outputs] != hashes[case]:
                raise ValueError(f'RGB mismatch during counter sampling for {case}')
    return rows


def measure(weights, counters=False):
    """Check all warm and measured outputs. Only unmodified H14 is a quality reference."""
    sys.path.insert(0, str(_ROOT.parent))
    import torch

    torch.set_num_threads(2)
    frames = []
    for index in range(1, 11):
        with Image.open(_ROOT.parent / 'frames' / f'480-{index:02}.png') as image:
            frames.append(np.array(image.convert('RGB')))
    historical = json.loads((_ROOT / 'results/13/pair-1.json').read_text())['runs'][1]['sha256']
    models = {case: _build(weights, case) for case in _CASES}
    hashes = {}
    for case, (plain, profile) in models.items():
        hashes[case] = [_digest(plain(frame)) for frame in frames]
        if case == 'h14' and hashes[case] != historical:
            raise ValueError('H14 differs from the repository baseline')
        for split in (False, True):
            for frame, expected in zip(frames, hashes[case], strict=True):
                if _digest(profile.run(frame, split)[0]) != expected:
                    raise ValueError(f'Profile mismatch for {case}')

    rows = []
    for block, order in enumerate(schedule()):
        for case in order:
            plain, profile = models[case]
            row = dict(case=case, block=block, frame=[], graph=[], inner=[])
            for mode in ('frame', 'graph', 'inner'):
                for frame, expected in zip(frames, hashes[case], strict=True):
                    if mode == 'frame':
                        start = time.perf_counter_ns()
                        output = plain(frame)
                        duration = (time.perf_counter_ns() - start) / 1e6
                    else:
                        output, stats = profile.run(frame, mode == 'inner')
                        duration = stats['conv2_17' if mode == 'inner' else 'graph']
                    if _digest(output) != expected:
                        raise ValueError(f'Unstable RGB for {case} in {mode}')
                    row[mode].append(duration)
            rows.append(row)
        print('block', block + 1, flush=True)
    traffic = _traffic(models, frames, hashes) if counters else []
    return dict(torch=str(torch.__version__), macOS=platform.mac_ver()[0],
                traffic=traffic, warmup_per_mode=10, sha256=hashes,
                summary=summarize(rows), rows=rows)


def main():
    """Save a fresh run without modifying checkpoints or comparison frames."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--counters', action='store_true', help='Add separate AMCC runs')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new path')
    with gpu_queue.reserve():
        report = measure(args.weights, args.counters)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    for case, stats in report['summary'].items():
        print(case, *(round(stats[key]['mean_ms'], 4) for key in ('frame', 'graph', 'inner')))


if __name__ == '__main__':
    main()
