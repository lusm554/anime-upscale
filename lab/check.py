"""Check a candidate from saved runs and repository RGB references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


_H8_TRIALS = ('h9', 'h10', 'h11', 'h12')
_EARLY_STOP = ('h5', 'h6', 'h7', 'h8', *_H8_TRIALS)


def main():
    """Reject missing samples, changed RGB, or a win in only one order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument(
        '--method', choices=('gpu', 'h3', 'h4', *_EARLY_STOP), default='gpu')
    parser.add_argument(
        '--through', type=int, choices=range(1, 5), default=4,
        help='Check a prefix of the four pairs. Partial wins never yield PASS.')
    args = parser.parse_args()
    if args.through != 4 and args.method not in _EARLY_STOP:
        parser.error('--through requires early stopping')
    saved = []
    for i in range(1, 11):
        with Image.open(args.repo / 'frames' / f'ai-{i:02}.png') as image:
            if image.size != (960, 720):
                raise ValueError(f'Bad reference size, frame {i}')
            saved.append(hashlib.sha256(image.convert('RGB').tobytes()).hexdigest())

    def check(run, method):
        samples = np.asarray(run['ms'], dtype=float)
        if (run['method'] != method or samples.shape != (50,)
                or not np.isfinite(samples).all() or samples.min() <= 0):
            raise ValueError(f'Invalid samples for {method}')
        if saved != run['sha256']:
            raise ValueError(f'{method} differs from repository')
        print(f'{method:6} mean {samples.mean():.3f} ms  '
              f'p95 {np.percentile(samples, 95):.3f} ms  RGB 10/10')
        return samples.mean()

    def pair(directory, reverse):
        method = args.method
        baseline = 'esr' if method == 'gpu' else 'gpu'
        if method in _H8_TRIALS:
            baseline = 'h8'
        if reverse:
            report = json.loads((directory / f'verify-{method}.json').read_text())
            candidate, reference = report['runs']
            if (len(report['frames']) != 10 or report['different_bytes']
                    or any(frame['different_bytes'] for frame in report['frames'])
                    or report['probe']['different_bytes']
                    or candidate['probe_sha256'] != reference['probe_sha256']
                    or candidate['probe_sha256'] == saved[0]):
                raise ValueError('Verifier found differences')
            ordered = [candidate, reference]
        else:
            reference = json.loads((directory / f'{baseline}.json').read_text())
            candidate = json.loads((directory / f'{method}.json').read_text())
            ordered = [reference, candidate]
        control = check(reference, baseline)
        return ordered, check(candidate, method) < control

    root = args.results
    extra = root / 'repeat'
    schedule = [(root, False), (root, True)]
    if args.method == 'gpu':
        check(json.loads((root / 'metal.json').read_text()), 'metal')
    elif args.method != 'h3' or extra.is_dir():
        schedule.extend([(extra, True), (extra, False)])

    runs = []
    wins = []
    end = 0
    for directory, reverse in schedule[:args.through]:
        batch, won = pair(directory, reverse)
        if args.method in ('h4', *_EARLY_STOP):
            for run in batch:
                if not end < run['started_ns'] < run['ended_ns']:
                    raise ValueError('Overlapping or misordered measurements')
                end = run['ended_ns']
        runs.extend(batch)
        wins.append(won)
        if args.method in _EARLY_STOP and not won:
            raise SystemExit(f'STOP {args.method} pair {len(wins)}: no latency gain')

    print(f'{args.method} wins {sum(wins)}/{len(wins)}')
    for method in dict.fromkeys(run['method'] for run in runs):
        samples = np.concatenate([r['ms'] for r in runs if r['method'] == method])
        print(f'{method} n={samples.size} mean={samples.mean():.3f} ms '
              f'p95={np.percentile(samples, 95):.3f} ms')
    if not all(wins):
        raise SystemExit('Inconsistent latency gain')
    if len(wins) < len(schedule):
        print(f'CONTINUE {args.method} pair {len(wins) + 1}')
    else:
        print(f'PASS {args.method}')


if __name__ == '__main__':
    main()
