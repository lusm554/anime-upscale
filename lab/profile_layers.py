"""Measure H2 by layer with forced CPU/GPU synchronization.

Each interval includes dispatch, hooks and an MPS wait. These barriers break
overlap and change scheduling. Use trial.py for actual serial frame latency.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest import mock

import numpy as np
from PIL import Image
import torch


def main():
    """Measure 18 convolutions and 17 activations per frame."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    import candidate

    boundaries = []

    def mark(*unused):
        torch.mps.synchronize()
        boundaries.append(time.perf_counter_ns())

    model = candidate.load_model(args.weights / 'anime.pth')
    model[0].register_forward_pre_hook(mark)
    layers = []
    for index, layer in enumerate(model[:-1]):
        layers.append(f'{index}_{type(layer).__name__}')
        layer.register_forward_hook(mark)
    columns = ['input', *layers, 'post_cpu']
    with mock.patch.object(candidate, 'load_model', return_value=model):
        run = candidate.build(args.weights, 'gpu')
    frames = [np.array(Image.open(args.repo / 'frames' / f'480-{i:02}.png').convert('RGB'))
              for i in range(1, 11)]
    baseline = Path(__file__).parent / 'results' / 'gpu.json'
    hashes = json.loads(baseline.read_text())['sha256']
    samples = []
    for repeat in range(6):
        for i, rgb in enumerate(frames):
            boundaries.clear()
            mark()
            result = run(rgb)
            mark()
            if len(boundaries) != len(columns) + 1 or hashlib.sha256(result.tobytes()).hexdigest() != hashes[i]:
                raise ValueError(f'Invalid measurement for frame {i + 1}')
            if repeat:
                samples.append((np.diff(boundaries) / 1e6).tolist())
    values = np.asarray(samples)
    totals = {}
    for kind in ('Conv2d', 'PReLU'):
        indices = [i for i, name in enumerate(columns) if name.endswith('_' + kind)]
        times = values[:, indices].sum(axis=1)
        totals[kind] = dict(count=len(indices), mean_ms=float(times.mean()),
                            p95_ms=float(np.percentile(times, 95)))
    stats = dict(method='gpu', torch=torch.__version__, synchronized=True,
                 columns=columns, ms=samples, totals=totals,
                 caveat='Per-layer CPU dispatch and MPS waits included. Overlap disrupted.',
                 mean_ms=np.mean(samples, axis=0).tolist(),
                 p95_ms=np.percentile(samples, 95, axis=0).tolist(), sha256=hashes)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(stats, indent=2) + '\n')
    print(totals)


if __name__ == '__main__':
    main()
