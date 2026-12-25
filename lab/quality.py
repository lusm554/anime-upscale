"""Measure four paired runs and classify final RGB against reference PNGs."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

if __package__:
    from lab import verify
else:
    import verify


def classify(max_error):
    """Use the worst absolute channel error across all ten images."""
    if max_error == 0:
        return 'Exact'
    if max_error == 1:
        return 'Near-lossless'
    return 'Rejected'


def difference(actual, expected):
    """Measure pixel and channel changes without uint8 wraparound."""
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError('Mismatched RGB formats')
    delta = np.abs(actual.astype(np.int16) - expected)
    return dict(different_pixels=int(np.count_nonzero(delta.any(axis=2))),
                different_bytes=int(np.count_nonzero(delta)),
                over_one=int(np.count_nonzero(delta > 1)),
                max_error=int(delta.max()), mean_error=float(delta.mean()))


def measure(args):
    """Collect all pairs, including failures, for a requested full evaluation."""
    references = []
    for i in range(1, 11):
        with Image.open(args.repo / 'frames' / f'ai-{i:02}.png') as image:
            reference = np.array(image.convert('RGB'))
        if reference.shape != (720, 960, 3):
            raise ValueError('Unexpected reference size')
        references.append(reference)
    methods = ('h8', args.method)
    runs = []
    outputs = {}
    errors = {}
    wins = []
    for reverse in (False, True, True, False):
        times = {}
        for method in (methods[::-1] if reverse else methods):
            stats, frames = verify._fresh_run(args, method)
            if method in outputs:
                if any(not np.array_equal(a, b) for a, b in
                       zip(frames, outputs[method], strict=True)):
                    raise ValueError(f'Unstable output across processes: {method}')
            else:
                outputs[method] = frames
                errors[method] = [difference(a, b) for a, b in
                                  zip(frames[:-1], references, strict=True)]
            runs.append(stats)
            times[method] = stats['mean_ms']
            print(method, stats['mean_ms'], stats['p95_ms'], flush=True)
        wins.append(times[args.method] < times['h8'])
    probe = difference(outputs[args.method][-1], outputs['h8'][-1])
    summary = {}
    for method in methods:
        samples = np.concatenate([r['ms'] for r in runs if r['method'] == method])
        worst = max(d['max_error'] for d in errors[method])
        summary[method] = dict(quality=classify(worst), max_error=worst,
                               mean_ms=float(samples.mean()),
                               p95_ms=float(np.percentile(samples, 95)))
    if summary['h8']['quality'] != 'Exact':
        raise ValueError('Baseline differs from repository PNGs')
    return dict(summary=summary, wins=wins, frames=errors, probe=probe, runs=runs)


def main():
    """Write a full report. Never replace previous measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('method', choices=['h12'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output file')
    report = measure(args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(report['summary'], report['wins'], report['probe'])


if __name__ == '__main__':
    main()
