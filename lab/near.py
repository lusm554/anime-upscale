"""Run one Near-lossless pair. Stop on the first loss."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

import quality
import verify


_DEFAULT_METHODS = ('h12', 'h13')


def order(number, methods=_DEFAULT_METHODS):
    """Return the two methods for AB BA BA AB."""
    return methods if number in (1, 4) else methods[::-1]


def won(runs, methods=_DEFAULT_METHODS):
    """Require both methods within tolerance and a strictly faster candidate."""
    times = {run['method']: run['mean_ms'] for run in runs}
    baseline, trial = methods
    return (times[trial] < times[baseline]
            and all(frame['max_error'] <= 1 for run in runs
                    for frame in [*run['frames'], run['probe']]))


def check_history(directory, number, methods=_DEFAULT_METHODS):
    """Reject skipped or failed pairs. Return first pair for stability checks."""
    first = {}
    for index in range(1, number):
        path = directory / f'pair-{index}.json'
        runs = json.loads(path.read_text())['runs']
        if (tuple(run['method'] for run in runs) != order(index, methods)
                or not won(runs, methods)):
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


def measure(args, *, history=None):
    """Compare both runs to PNGs and one changed input to Exact H8."""
    if history is None:
        first = check_history(args.directory, args.number, args.methods)
    else:
        first = {row['method']: row for row in history[0]} if history else {}
    runs = []
    probes = []
    frames = args.repo / 'frames'
    references = [_rgb(frames / f'ai-{i:02}.png') for i in range(1, 11)]
    for method in order(args.number, args.methods):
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
    parser.add_argument('--methods', nargs=2, metavar=('BASE', 'TRIAL'),
                        default=_DEFAULT_METHODS)
    args = parser.parse_args()
    args.methods = tuple(args.methods)
    if args.methods[0] == args.methods[1]:
        parser.error('Choose distinct methods')
    args.method = args.methods[1]
    path = args.directory / f'pair-{args.number}.json'
    if path.exists():
        parser.error(f'{path} already exists')
    runs = measure(args)
    passed = won(runs, args.methods)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('x') as stream:
        json.dump(dict(runs=runs, won=passed), stream, indent=2)
        stream.write('\n')
    if not passed:
        raise SystemExit('STOP')
    print('PASS' if args.number == 4 else 'CONTINUE')


if __name__ == '__main__':
    main()
