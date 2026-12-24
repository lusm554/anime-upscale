"""Check a candidate from saved runs and repository RGB references."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def main():
    """Reject missing samples, changed RGB, or a win in only one order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--method', choices=['gpu', 'h3'], default='gpu')
    args = parser.parse_args()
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

    def compare(directory):
        def read(name):
            return json.loads((directory / f'{name}.json').read_text())

        print(directory)
        method = args.method
        baseline = 'esr' if method == 'gpu' else 'gpu'
        base = check(read(baseline), baseline)
        if method == 'gpu':
            check(read('metal'), 'metal')
        first = check(read(method), method)
        report = read(f'verify-{method}')
        candidate, reference = report['runs']
        repeat = check(candidate, method)
        control = check(reference, baseline)
        if (len(report['frames']) != 10 or report['different_bytes']
                or any(frame['different_bytes'] for frame in report['frames'])
                or report['probe']['different_bytes']
                or candidate['probe_sha256'] != reference['probe_sha256']
                or candidate['probe_sha256'] == saved[0]):
            raise ValueError('Verifier found differences')
        if not (first < base and repeat < control):
            raise SystemExit('Inconsistent latency gain')
        print(f'PASS {method}  {base / first:.3f}x  reverse {control / repeat:.3f}x')

    compare(args.results)
    extra = args.results / 'repeat'
    if args.method == 'h3' and extra.is_dir():
        compare(extra)


if __name__ == '__main__':
    main()
