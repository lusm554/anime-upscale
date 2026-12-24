"""Screen one Near-lossless lane using a frozen A/A calibration."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import gpu_queue
import near
import quality

_ROOT = Path(__file__).resolve().parent
_CALIBRATION = _ROOT / 'results/18/aa.json'


def decide(pairs, methods, limits):
    """Apply RGB, speed and order gates. Negative percent means faster."""
    if not 1 <= len(pairs) <= 4:
        raise ValueError('Need one to four pairs')
    first = {}
    times = {method: [] for method in methods}
    for number, runs in enumerate(pairs, 1):
        if tuple(run['method'] for run in runs) != near.order(number, methods):
            raise ValueError('Unexpected pair order')
        for run in runs:
            name = run['method']
            near._check_stability(first.setdefault(name, run), run)
            if len(run['frames']) != 10 or len(run['ms']) != 50:
                raise ValueError('Incomplete run')
            if any(frame['max_error'] > 1 for frame in [*run['frames'], run['probe']]):
                return 'STOP_RGB'
            times[name].append(run['mean_ms'])
    base, trial = (times[name] for name in methods)
    change = 100 * (sum(trial) / sum(base) - 1)
    if len(pairs) == 1:
        if change > limits['single_pct']:
            return 'STOP_SLOW'
        return 'VERIFY' if change < -limits['single_pct'] else 'REVERSE'
    if len(pairs) == 2:
        return 'VERIFY' if change < 0 else 'STOP_SLOW'
    if len(pairs) == 3:
        return 'FINAL'
    if any(trial[i] + trial[j] >= base[i] + base[j] for i, j in ((0, 3), (1, 2))):
        return 'STOP_ORDER'
    return 'PASS' if change < -limits['four_pct'] else 'STOP_NOISE'


def _save(path, report):
    with path.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


def _probe(args):
    sys.path.insert(0, str(args.repo.resolve()))
    import candidate
    frames = args.repo / 'frames'
    rgb = near._rgb(frames / '480-04.png')
    output = candidate.build(args.weights, args.method)(rgb)
    diff = quality.difference(output, near._rgb(frames / 'ai-04.png'))
    report = dict(method=args.method, frame=4, sha256=hashlib.sha256(output.tobytes()).hexdigest(),
                  **diff)
    _save(args.directory / 'probe-rgb.json', report)
    print(report)
    return 'STOP_RGB' if diff['max_error'] > 1 else 'PAIR'


def run_pair(args):
    """Validate all earlier decisions and hashes before measuring the next pair."""
    limits = json.loads(_CALIBRATION.read_text())['thresholds']
    probe = json.loads((args.directory / 'probe-rgb.json').read_text())
    if probe['method'] != args.method or probe['max_error'] > 1:
        raise ValueError('Missing passing probe')
    pairs = []
    for index in range(1, args.number):
        report = json.loads((args.directory / f'pair-{index}.json').read_text())
        pairs.append(report['runs'])
        if report['limits'] != limits or decide(pairs, args.methods, limits).startswith('STOP'):
            raise ValueError('Stopped series or changed calibration')
    path = args.directory / f'pair-{args.number}.json'
    if path.exists():
        raise FileExistsError(path)
    runs = near.measure(args, history=pairs)
    for row in runs:
        if row['method'] == 'h14':
            reference = json.loads((_ROOT / 'results/13/pair-1.json').read_text())
            near._check_stability(reference['runs'][1], row)
        if row['method'] == args.method and row['sha256'][3] != probe['sha256']:
            raise ValueError('Frame 04 changed since probe')
    decision = decide([*pairs, runs], args.methods, limits)
    _save(path, dict(runs=runs, limits=limits, decision=decision))
    return decision


def main():
    """Run a single queued probe (zero) or pair (one to four)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('method')
    parser.add_argument('number', type=int, choices=range(5))
    parser.add_argument('--base', default='h14')
    args = parser.parse_args()
    if args.method == args.base:
        parser.error('Use calibrate.py for A/A')
    args.methods = (args.base, args.method)
    args.repo = _ROOT.parent
    args.directory.mkdir(exist_ok=True, parents=True)
    with gpu_queue.reserve():
        print(_probe(args) if not args.number else run_pair(args))


if __name__ == '__main__':
    main()
