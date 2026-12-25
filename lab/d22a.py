"""Measure the eight D22A PReLU conditions through lab/gpu_queue.py."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from PIL import Image

from lab import candidate
from lab import d21a
from lab import h12


ORDER = ('TB', 'TS', 'TU', 'TP', 'GP', 'GR', 'GU', 'GB')
PHASES = ('aa', 'experiment')
BASE_SHA = 'a60a3aaab6e2eaa38c4133689c3e5b3d3ac7d4b9'
BASELINE = {'TB': 'T8B', 'TP': 'T8P', 'GB': 'G8B', 'GP': 'G8P'}
COMPARE = (('TS', 'TB'), ('TU', 'TB'), ('GU', 'GB'), ('GR', 'GP'),
           ('TP', 'TU'), ('GR', 'GU'))


def block_orders():
    """Return the rotations, alternating the first direction at each shift."""
    blocks = []
    for shift in range(len(ORDER)):
        forward = ORDER[shift:] + ORDER[:shift]
        pair = [('forward', forward), ('reverse', forward[::-1])]
        for direction, order in pair if shift % 2 == 0 else pair[::-1]:
            blocks.append(dict(block=len(blocks) + 1, shift=shift, direction=direction,
                               order=order))
    return blocks


def slot_mode(phase, slot):
    """Use the corresponding engine's single PReLU mode in A/A."""
    if phase == 'aa':
        return 'TP' if slot.startswith('T') else 'GP'
    return slot


def compare_half(left, right):
    """Count differences and calculate error against the right-hand map."""
    value_mismatches = 0
    signed_zero_mismatches = 0
    bit_mismatches = 0
    for row in range(0, left.shape[1], 16):
        first, second = left[:, row:row + 16], right[:, row:row + 16]
        different = first != second
        bit_mismatches += int(np.count_nonzero(different))
        first, second = first.view(np.float16), second.view(np.float16)
        value_mismatches += int(np.count_nonzero(first != second))
        signed_zero_mismatches += int(np.count_nonzero(different & (first == 0) & (second == 0)))
    return dict(bit_mismatches=bit_mismatches, value_mismatches=value_mismatches,
                signed_zero_mismatches=signed_zero_mismatches, **d21a._error(left, right))


def _bridge(body):
    import torch

    levels = (torch.arange(256, dtype=torch.uint8).to('mps', dtype=torch.float16)
              [None, None, None, :] / 255).cpu().numpy().reshape(256)
    shader = '#include <metal_stdlib>\nusing namespace metal;\n' + h12._NORMALIZE
    shader += ''.join(
        Path(__file__).with_name(name).read_text(encoding='utf-8')
        for name in ('h17.metal', 'd21a.metal', 'd22a.metal')
    )
    return h12._load_bridge().SlopeDiagnostic(
        *h12._parameters(body, True), shader, levels.view(np.uint16))


def _run(bridge, mode, frame, *, read=True, audit=False, scalar=1.0):
    output, intervals, roots = bridge.run(mode, frame - 1, read, audit, scalar)
    label = f'{mode} frame {frame}'
    if read and (output.shape != d21a.SHAPE or output.dtype != np.uint16):
        raise ValueError(f'Invalid output layout: {label}')
    if (not roots or roots[0]['start_ms'] != 0 or roots[-1]['end_ms'] != intervals['gpu_span']
            or any(not math.isfinite(value) or value <= 0 for value in intervals.values())
            or any(not 0 <= root['start_ms'] <= root['end_ms'] <= intervals['gpu_span']
                   for root in roots)):
        raise ValueError(f'Invalid timing: {label}')
    return output, intervals, roots


def _synthetic():
    bridge = _bridge(d21a._synthetic_model())
    rng = np.random.default_rng(21)
    rgb = rng.integers(0, 2, (480, 640, 3), dtype=np.uint8) * 255
    images = (rgb, rgb ^ 255)
    sources = []
    for image in images:
        expected = np.ascontiguousarray(
            (0.25 - 0.5 * (image[..., np.arange(64) % 3] / 255))[None], dtype=np.float16)
        actual = bridge.input(image)
        d21a._assert_same(actual, expected.view(np.uint16), 'Synthetic Conv1')
        sources.append(actual)
    runs = [(mode, 1.0) for mode in ORDER] + [('TS', 0.5)]
    checked = []
    for composition, scalar in (('B', None), ('P', None), ('B', 0.5)):
        modes = {'TP', 'GP', 'GR'} if composition == 'P' else set(ORDER) - {'TP', 'GP', 'GR'}
        selected = [(mode, slope) for mode, slope in runs
                    if (mode in modes and scalar is None and slope == 1.0)
                    or (mode == 'TS' and scalar == slope == 0.5)]
        references = [
            list(d21a._synthetic_reference(
                source.view(np.float16).astype(np.float32), composition, scalar=scalar,
                layers=8))[-1][1]
            for source in sources
        ]
        if scalar is not None and any(not np.any(reference < 0) for reference in references):
            raise ValueError('Scalar synthetic reference lacks negative outputs')
        for mode, slope in selected:
            first = None
            for frame in (1, 2, 1):
                actual = _run(bridge, mode, frame, audit=True, scalar=slope)[0]
                if not np.array_equal(actual.view(np.float16), references[frame - 1]):
                    raise ValueError(f'Synthetic reference mismatch: {mode}, {slope}, {frame}')
                if first is None:
                    first = actual
                elif frame == 1:
                    d21a._assert_same(actual, first, f'Synthetic repeat {mode} {slope}')
            checked.append(dict(mode=mode, scalar=slope))
    for frame, expected in enumerate(sources):
        d21a._assert_same(bridge.stored_input(frame), expected, 'Synthetic immutable X')
    return dict(runs=checked, sequence=[1, 2, 1], exact_values=True, repeat_bitwise=True,
                checked_working_inputs=True, checked_tensor_borders=True,
                immutable_inputs=True, scalar_half_negative_outputs=True)


def _digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _prepare_inputs(bridge, repo, prior):
    inputs = []
    for frame in d21a.FRAMES:
        png = repo / 'frames' / f'480-{frame:02d}.png'
        with Image.open(png) as image:
            x = bridge.input(np.array(image.convert('RGB')))
        if (x.shape != d21a.SHAPE or x.dtype != np.uint16
                or not np.isfinite(x.view(np.float16)).all()):
            raise ValueError(f'Invalid Conv1 map: frame {frame}')
        record = dict(frame=frame, png_sha256=_digest(png), x_sha256=d21a._hash(x))
        if record != prior['inputs'][frame - 1]:
            raise ValueError(f'D21A input hash mismatch: frame {frame}')
        inputs.append(record)
    return inputs


def _preflight(bridge, prior):
    expected = {
        (row['condition'], row['frame']): row['sha256'] for row in prior['checks']['real']
    }
    checks, comparisons, switches = [], [], []
    for frame in d21a.FRAMES:
        outputs = {}
        for mode in ORDER:
            output = _run(bridge, mode, frame, audit=True)[0]
            repeat = _run(bridge, mode, frame)[0]
            d21a._assert_same(output, repeat, f'Real repeat {mode} frame {frame}')
            invalid = int(np.count_nonzero(~np.isfinite(output.view(np.float16))))
            if invalid:
                raise ValueError(f'Nonfinite output: {mode}, frame {frame}, count {invalid}')
            digest = d21a._hash(output)
            baseline = BASELINE.get(mode)
            if baseline and digest != expected[(baseline, frame)]:
                raise ValueError(f'D21A output hash mismatch: {mode}, frame {frame}')
            checks.append(dict(mode=mode, frame=frame, sha256=digest, d21a_condition=baseline,
                               shape=list(output.shape), dtype='float16', repeat_bitwise=True,
                               nonfinite=invalid, input_restored=True,
                               tensor_borders_zero=True if mode.startswith('T') else None))
            outputs[mode] = output
        for unit, real in (('TU', 'TP'), ('GU', 'GR')):
            for mode in (unit, real, unit):
                output = _run(bridge, mode, frame)[0]
                d21a._assert_same(output, outputs[mode], f'Slope switch {mode} frame {frame}')
            switches.append(dict(frame=frame, sequence=[unit, real, unit], repeat_bitwise=True))
        for first, second in COMPARE:
            error = compare_half(outputs[first], outputs[second])
            if first in ('TS', 'TU') and error['value_mismatches']:
                raise ValueError(f'Unit tensor slope changed values: {first}, frame {frame}, {error}')
            comparisons.append(dict(frame=frame, first=first, second=second, **error))
        print(f'Preflight {frame:02d} verified', flush=True)
    return dict(real=checks, comparisons=comparisons, switches=switches)


def _sample(bridge, orders):
    samples = []
    for phase in PHASES:
        for slot in ORDER:
            for frame in d21a.FRAMES:
                _run(bridge, slot_mode(phase, slot), frame, read=False)
        print(f'{phase}: 80 warmups complete', flush=True)
        for block in orders:
            for position, slot in enumerate(block['order'], 1):
                mode = slot_mode(phase, slot)
                for frame in d21a.FRAMES:
                    _, intervals, roots = _run(bridge, mode, frame, read=False)
                    samples.append(dict(
                        phase=phase, block=block['block'], shift=block['shift'],
                        direction=block['direction'], position=position, slot=slot, mode=mode,
                        frame=frame, ms=intervals, roots=roots))
            print(f'{phase}: block {block["block"]:02d}/16 complete', flush=True)
    return samples


def measure(weights, repo):
    """Check every mode before timing and return one report with both phases."""
    import torch

    torch.set_num_threads(1)
    started = time.monotonic()
    synthetic = _synthetic()
    print('Synthetic eight modes and TS 0.5 verified', flush=True)
    prior_path = repo / 'lab/results/21/a/matrix.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    checkpoint = weights / 'anime.pth'
    weights_sha = _digest(checkpoint)
    if weights_sha != prior['weights_sha256']:
        raise ValueError('D21A weights hash mismatch')
    body = candidate.load_model(checkpoint).to(dtype=torch.float16)[:-1]
    bridge = _bridge(body)
    inputs = _prepare_inputs(bridge, repo, prior)
    checks = _preflight(bridge, prior)
    checks['synthetic'] = synthetic
    d21a._assert_sources(bridge, inputs)
    orders = block_orders()
    samples = _sample(bridge, orders)
    d21a._assert_sources(bridge, inputs)
    checks['stored_inputs_unchanged'] = True
    return dict(
        schema_version=1, method='D22A', base_sha=BASE_SHA,
        environment=dict(macos=platform.mac_ver()[0], arch=platform.machine(),
                         gpu=bridge.device(), python=platform.python_version(),
                         torch=str(torch.__version__), numpy=np.__version__,
                         metal_sdk=subprocess.check_output(
                             ['xcrun', '--show-sdk-version'], text=True).strip()),
        order_s=ORDER, block_orders=orders, warmup_per_slot=10,
        d21a_report_sha256=_digest(prior_path), inputs=inputs, weights_sha256=weights_sha,
        checks=checks, samples=samples,
        summary_ms={
            phase: d21a.summarize(dict(condition=row['slot'], ms=row['ms'])
                                  for row in samples if row['phase'] == phase)
            for phase in PHASES
        },
        elapsed_s=time.monotonic() - started)


def main():
    """Write a new report after verification and both timing phases finish."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    report = measure(args.weights, Path(__file__).resolve().parents[1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write('\n')
    print(f'Saved {len(report["samples"])} measurements', flush=True)


if __name__ == '__main__':
    main()
