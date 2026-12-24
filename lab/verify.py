"""Recheck a serial RGB8 candidate, then its baseline, in fresh processes."""

import argparse
from concurrent import futures
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

_CASES = {
    'metal': ('esr', 'results'),
    'gpu': ('esr', 'results'),
    'h3': ('gpu', 'results/02'),
    'h4': ('gpu', 'results/03'),
    'h6': ('gpu', 'results/05'),
    'h8': ('gpu', 'results/07'),
    'h10': ('h8', 'results/09'),
    'h11': ('h8', 'results/10'),
}


def _check_frame(frame, shape):
    if (not isinstance(frame, np.ndarray) or frame.shape != shape
            or frame.dtype != np.uint8):
        raise ValueError(f'Expected a uint8 NumPy array of shape {shape}')


def _change_input(rgb, check_seams):
    rgb[180:212, 310:342] ^= 255
    if check_seams:
        # H4 divides the input into three 160-row strips.
        for seam in (160, 320):
            rgb[seam - 16:seam + 16] ^= 255


def _measure(repo, weights, method, check_seams):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo.resolve()))
    if method == 'esr':
        import benchmark
        run, _ = benchmark.neural('esr', weights)
    else:
        import candidate
        run = candidate.build(weights, method)

    frames = []
    for i in range(1, 11):
        with Image.open(repo / 'frames' / f'480-{i:02}.png') as image:
            frame = np.array(image.convert('RGB'))
        _check_frame(frame, (480, 640, 3))
        frames.append(frame)

    # Keep snapshots independent of any reusable output memory.
    snapshots = []
    samples = []
    started_ns = time.time_ns()
    for iteration in range(6):
        for i, frame in enumerate(frames):
            rgb = frame.copy()
            start = time.perf_counter_ns()
            output = run(rgb)
            elapsed = time.perf_counter_ns() - start
            _check_frame(output, (720, 960, 3))
            if not np.array_equal(frame, rgb):
                raise ValueError(f'{method} modified input {i + 1}')
            if iteration == 0:
                snapshots.append(output.copy())
            else:
                if not np.array_equal(output, snapshots[i]):
                    raise ValueError(f'{method} changed output {i + 1} on pass {iteration}')
                samples.append(elapsed / 1e6)
    ended_ns = time.time_ns()

    # Reuse a single address for A, changed A and A again, outside timing.
    rgb = frames[0].copy()
    for changed in (False, True, False):
        rgb[:] = frames[0]
        if changed:
            _change_input(rgb, check_seams)
        output = run(rgb)
        _check_frame(output, (720, 960, 3))
        if np.array_equal(output, snapshots[0]) == changed:
            raise ValueError(f'{method} failed the in-place input change test')
        if changed:
            snapshots.append(output.copy())

    stats = dict(method=method, started_ns=started_ns, ended_ns=ended_ns,
                 ms=samples, mean_ms=float(np.mean(samples)),
                 p95_ms=float(np.percentile(samples, 95)),
                 sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in snapshots[:10]],
                 probe_sha256=hashlib.sha256(snapshots[-1].tobytes()).hexdigest())
    return stats, snapshots


def _fresh_run(args, method):
    with futures.ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
        return pool.submit(_measure, args.repo, args.weights, method,
                           args.method == 'h4').result()


def _compare(actual, expected):
    delta = np.abs(actual.astype(np.int16) - expected)
    return dict(different_bytes=int(np.count_nonzero(delta)),
                max_error=int(delta.max()), mean_error=float(delta.mean()))


def main():
    """Save both timing traces and fail if any RGB byte differs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('method', choices=_CASES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    control, directory = _CASES[args.method]
    path = args.output or Path(directory) / f'verify-{args.method}.json'

    trial, actual = _fresh_run(args, args.method)
    baseline, expected = _fresh_run(args, control)
    differences = [_compare(a, b) for a, b in zip(actual, expected, strict=True)]
    probe = differences.pop()
    total = sum(d['different_bytes'] for d in differences)
    speedup = baseline['mean_ms'] / trial['mean_ms']
    report = dict(runs=[trial, baseline], speedup=speedup, frames=differences,
                  different_bytes=total, probe=probe)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for run in (trial, baseline):
        print(run['method'], 'mean', run['mean_ms'], 'p95', run['p95_ms'], 'ms')
    print('speedup', speedup, 'different bytes', total, 'probe', probe)
    if total or probe['different_bytes']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
