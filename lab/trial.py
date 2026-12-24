"""Measure serial RGB latency and fingerprint the ten outputs in a fresh process."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch


def main():
    """Run one method. Each result must be available to CPU before returning."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument(
        'method', choices=['esr', 'metal', 'gpu', 'h3', 'h4', 'h6', 'h7',
                           'h8', 'h9', 'h10', 'h11', 'h12'])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    import benchmark
    torch.set_num_threads(2)
    if args.method == 'esr':
        run, _ = benchmark.neural('esr', args.weights)
    else:
        import candidate
        run = candidate.build(args.weights, args.method)
    frames = [np.array(Image.open(args.repo / 'frames' / f'480-{i:02}.png').convert('RGB'))
              for i in range(1, 11)]
    started_ns = time.time_ns()
    hashes = []
    for frame in frames:
        hashes.append(hashlib.sha256(run(frame).tobytes()).hexdigest())
    samples = []
    for _ in range(5):
        for i, frame in enumerate(frames):
            start = time.perf_counter_ns()
            result = run(frame)
            samples.append((time.perf_counter_ns() - start) / 1e6)
            if result.shape != (720, 960, 3) or result.dtype != np.uint8:
                raise ValueError('Expected 960x720 RGB8')
            if hashlib.sha256(result.tobytes()).hexdigest() != hashes[i]:
                raise ValueError(f'Unstable output on frame {i+1}')
    stats = dict(started_ns=started_ns, ended_ns=time.time_ns(),
                 method=args.method, torch=torch.__version__, ms=samples,
                 mean_ms=float(np.mean(samples)), p95_ms=float(np.percentile(samples, 95)),
                 sha256=hashes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(stats, indent=2) + '\n')
    print(args.method, stats['mean_ms'], stats['p95_ms'])


if __name__ == '__main__':
    main()
