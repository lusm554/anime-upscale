"""Profile H14 with full and segmented MPSGraph GPU timestamps on Apple Silicon."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

import quality

_MODES = ('plain', 'full', 'split')


def schedule():
    """Balance every frame and mode across all six orders, ten frames per pass."""
    for order in itertools.permutations(_MODES):
        for index in range(10):
            for mode in order:
                yield index, mode


def summarize(samples):
    """Return milliseconds per mode without adding overlapping CPU and GPU times."""
    summary = {}
    for mode in _MODES:
        rows = [row['ms'] for row in samples if row['mode'] == mode]
        summary[mode] = {}
        for key in rows[0]:
            values = np.array([row[key] for row in rows])
            if not np.isfinite(values).all():
                raise ValueError(f'Invalid timing for {mode}/{key}')
            summary[mode][key] = dict(mean=float(values.mean()),
                                      p95=float(np.percentile(values, 95)))
    return summary


def _read(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def measure(repo, weights):
    """Warm all modes and require byte-identical CPU results for every call."""
    sys.path.insert(0, str(repo.resolve()))
    import torch
    import candidate
    from lab import h12

    plain = candidate.build(weights, 'h14')
    body = candidate.load_model(weights / 'anime.pth').to('mps', dtype=torch.float16)[:-1]
    profile = h12._load_bridge().StageProfile(plain.__self__, *h12._parameters(body, True))
    frames = [_read(repo / 'frames' / f'480-{i:02}.png') for i in range(1, 11)]
    expected = [plain(frame).copy() for frame in frames]
    errors = []
    for i, (frame, reference) in enumerate(zip(frames, expected, strict=True), 1):
        original = _read(repo / 'frames' / f'ai-{i:02}.png')
        error = quality.difference(reference, original)
        if error['max_error'] > 1:
            raise ValueError(f'H14 exceeded tolerance on frame {i}')
        errors.append(error)
        for split in (False, True):
            np.testing.assert_array_equal(profile.run(frame, split)[0], reference)

    samples = []
    for index, mode in schedule():
        frame = frames[index].copy()
        split = mode == 'split'
        if mode == 'plain':
            start = time.perf_counter_ns()
            output = plain(frame)
            end = time.perf_counter_ns()
            timings = {}
        else:
            start = time.perf_counter_ns()
            output, timings = profile.run(frame, split)
            end = time.perf_counter_ns()
        timings['wall'] = (end - start) / 1e6
        if not np.array_equal(frame, frames[index]) or not np.array_equal(output, expected[index]):
            raise ValueError(f'{mode} RGB mismatch, frame {index + 1}')
        samples.append(dict(mode=mode, frame=index + 1, ms=timings))
    return dict(method='h14', torch=str(torch.__version__), warmup_per_mode=10,
                sha256=[hashlib.sha256(rgb.tobytes()).hexdigest() for rgb in expected],
                frames=errors, summary_ms=summarize(samples), samples=samples)


def main():
    """Save the raw trace without overwriting an earlier profile."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    report = measure(args.repo, args.weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    for mode, stats in report['summary_ms'].items():
        print(mode, {key: round(item['mean'], 4) for key, item in stats.items()})


if __name__ == '__main__':
    main()
