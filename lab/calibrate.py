"""Estimate timing noise from independent H14/H14 pairs on the same device."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

import gpu_queue
import verify


def thresholds(pairs):
    """P95 absolute time change, one pair and balanced AB BA BA AB resampling."""
    times = np.array([[r['mean_ms'] for r in pair] for pair in pairs])
    if times.shape != (12, 2) or not np.isfinite(times).all() or (times <= 0).any():
        raise ValueError('Expected twelve positive pairs')
    changes = 100 * (times[:, 1] / times[:, 0] - 1)
    # Enumerate all 12**4 draws with replacement. Preserve within-pair correlation.
    draws = times[np.array(list(itertools.product(range(len(pairs)), repeat=4)))]
    draws[:, 1:3] = draws[:, 1:3, ::-1].copy()
    base, trial = draws.mean(axis=1).T
    noise = 100 * (trial / base - 1)
    return dict(change_pct=changes.tolist(), median_abs_pct=float(np.median(abs(changes))),
                single_pct=float(np.percentile(abs(changes), 95)),
                four_pct=float(np.percentile(abs(noise), 95)))


def main():
    """Save fresh processes, raw times and reproducible thresholds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new path')
    args.method = 'h14'
    reference = json.loads((args.repo / 'lab/results/13/pair-1.json').read_text())['runs'][1]
    pairs = []
    with gpu_queue.reserve():
        for number in range(12):
            pair = []
            for _ in range(2):
                stats, _frames = verify._fresh_run(args, args.method)
                if any(stats[key] != reference[key] for key in ('sha256', 'probe_sha256')):
                    raise ValueError('H14 reference mismatch')
                pair.append(stats)
            pairs.append(pair)
            print(number + 1, *(r['mean_ms'] for r in pair), flush=True)
    report = dict(thresholds=thresholds(pairs), pairs=pairs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(report['thresholds'])


if __name__ == '__main__':
    main()
