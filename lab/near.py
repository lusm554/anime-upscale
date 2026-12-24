"""Run one Near-lossless pair. Stop on the first loss."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import quality
import verify


def order(number):
    """Return the two methods for AB BA BA AB."""
    return ('h12', 'h13') if number in (1, 4) else ('h13', 'h12')


def won(runs):
    """Require both methods within tolerance and a strictly faster candidate."""
    times = {run['method']: run['mean_ms'] for run in runs}
    return (times['h13'] < times['h12']
            and all(frame['max_error'] <= 1 for run in runs
                    for frame in [*run['frames'], run['probe']]))


def check_history(directory, number):
    """Reject skipped or failed pairs. Return first pair for stability checks."""
    first = {}
    for index in range(1, number):
        path = directory / f'pair-{index}.json'
        runs = json.loads(path.read_text())['runs']
        if tuple(run['method'] for run in runs) != order(index) or not won(runs):
            raise ValueError(f'Invalid or lost pair {index}')
        for run in runs:
            _check_stability(first.setdefault(run['method'], run), run)
    return first


def _check_stability(previous, run):
    for key in ('sha256', 'probe_sha256'):
        if previous[key] != run[key]:
            raise ValueError(f"Unstable {run['method']} {key}")


def _rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert('RGB'))


def measure(args):
    """Compare both runs to PNGs and one changed input to Exact H8."""
    first = check_history(args.directory, args.number)
    runs = []
    probes = []
    frames = args.repo / 'frames'
    references = [_rgb(frames / f'ai-{i:02}.png') for i in range(1, 11)]
    for method in order(args.number):
        stats, outputs = verify._fresh_run(args, method)
        print(method, stats['mean_ms'], stats['p95_ms'], flush=True)
        if first:
            _check_stability(first[method], stats)
        probes.append(outputs.pop())
        stats['frames'] = [quality.difference(output, reference)
                           for output, reference in zip(outputs, references, strict=True)]
        runs.append(stats)

    # Build the Exact reference outside both timed processes.
    sys.path.insert(0, str(args.repo.resolve()))
    import candidate
    changed = _rgb(frames / '480-01.png')
    verify._change_input(changed, False)
    reference = candidate.build(args.weights, 'h8')(changed)
    for run, probe in zip(runs, probes, strict=True):
        run['probe'] = quality.difference(probe, reference)
    return runs


def main():
    """Save raw timing and RGB evidence without overwriting completed pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('number', type=int, choices=range(1, 5))
    parser.set_defaults(method='h13')
    args = parser.parse_args()
    path = args.directory / f'pair-{args.number}.json'
    if path.exists():
        parser.error(f'{path} already exists')
    runs = measure(args)
    passed = won(runs)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x') as stream:
        json.dump(dict(runs=runs, won=passed), stream, indent=2)
        stream.write('\n')
    if not passed:
        raise SystemExit('STOP')
    print('PASS' if args.number == 4 else 'CONTINUE')


if __name__ == '__main__':
    main()
