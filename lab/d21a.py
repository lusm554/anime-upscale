"""Run the D21A Conv2–17 diagnostic through lab/gpu_queue.py."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np
from PIL import Image

from lab import candidate
from lab import h12


LAYERS = (1, 2, 4, 8, 16)
COMPOSITIONS = 'CBP'
SHAPE = (1, 480, 640, 64)
FRAMES = range(1, 11)
SITES = ((0, 0), (0, 639), (479, 0), (479, 639), (0, 319), (479, 31),
         (211, 0), (236, 639), (239, 31), (239, 32), (240, 63), (240, 64),
         (103, 319), (103, 320), (304, 511), (304, 512))


def conditions():
    """Return the preregistered G/T pairs and the two dense-interface controls."""
    rows = [
        dict(id=f'{engine}{layers}{composition}', engine=engine, layers=layers,
             composition=composition, control=None)
        for layers in LAYERS for composition in COMPOSITIONS for engine in 'GT'
    ]
    rows.extend((
        dict(id='G16split', engine='G', layers=16, composition='P', control='split'),
        dict(id='T16wrap', engine='T', layers=16, composition='P', control='wrap'),
    ))
    return rows


def block_orders(rows, excluded=()):
    """Return four condition orders with paired forward and reverse blocks."""
    order = [row['id'] for row in rows if row['id'] not in excluded]
    return [order, order[::-1], order[::-1], order]


def summarize(samples):
    """Calculate the mean and linear P95 of each raw interval per condition."""
    grouped = {}
    for sample in samples:
        grouped.setdefault(sample['condition'], []).append(sample['ms'])
    return {
        condition: {
            key: dict(mean=statistics.fmean(values), p95=float(np.percentile(values, 95)))
            for key, values in (
                (key, [row[key] for row in intervals]) for key in intervals[0]
            )
        }
        for condition, intervals in grouped.items()
    }


def _hash(array):
    return hashlib.sha256(memoryview(array)).hexdigest()


def _bridge(body):
    import torch

    levels = (torch.arange(256, dtype=torch.uint8).to('mps', dtype=torch.float16)
              [None, None, None, :] / 255).cpu().numpy().reshape(256)
    shader = '#include <metal_stdlib>\nusing namespace metal;\n' + h12._NORMALIZE
    shader += ''.join(
        Path(__file__).with_name(name).read_text(encoding='utf-8')
        for name in ('h17.metal', 'd21a.metal')
    )
    return h12._load_bridge().BodyDiagnostic(
        *h12._parameters(body, True), shader, levels.view(np.uint16))


def _run(bridge, condition, frame, *, read=True, audit=False):
    mode = {'split': 2, 'wrap': 3}.get(condition['control'], int(condition['engine'] == 'T'))
    output, intervals, roots, zero_duration = bridge.run(
        mode, condition['layers'], COMPOSITIONS.index(condition['composition']),
        frame - 1, read, audit)
    if read and (output.shape != SHAPE or output.dtype != np.uint16):
        raise ValueError(f'Invalid output layout for {condition["id"]} on frame {frame}')
    if roots < 1 or any(not np.isfinite(value) or value <= 0 for value in intervals.values()):
        raise ValueError(f'Invalid timing for {condition["id"]} on frame {frame}')
    return output, intervals, roots, zero_duration


def _assert_same(first, second, label):
    if not np.array_equal(first, second):
        count = np.count_nonzero(first != second)
        raise ValueError(f'{label}: {count} half bit patterns differ')


def _error(left, right):
    """Compare finite half maps in Float64 with the right map as reference."""
    left = left.view(np.float16)
    right = right.view(np.float16)
    max_abs = 0.0
    squared_delta = 0.0
    squared_reference = 0.0
    for offset in range(0, left.shape[1], 16):
        reference = right[:, offset:offset + 16].astype(np.float64)
        delta = left[:, offset:offset + 16].astype(np.float64) - reference
        max_abs = max(max_abs, float(np.max(np.abs(delta))))
        squared_delta += float(np.sum(delta * delta))
        squared_reference += float(np.sum(reference * reference))
    relative = (squared_delta / squared_reference) ** 0.5 if squared_reference else None
    return dict(max_abs=max_abs, relative_l2=relative)


def _reference_n1(x, body, composition):
    """Evaluate a direct 3×3 Float32 Conv2 at the audit coordinates."""
    x = x[0].view(np.float16)
    conv, activation = body[2:4]
    weight = conv.weight.detach().numpy().astype(np.float32)
    bias = conv.bias.detach().numpy().astype(np.float32)
    slope = activation.weight.detach().numpy().astype(np.float32)
    patches = np.zeros((len(SITES), 64, 3, 3), dtype=np.float32)
    for index, (y, x_coordinate) in enumerate(SITES):
        for row in range(3):
            yy = y + row - 1
            for column in range(3):
                xx = x_coordinate + column - 1
                if 0 <= yy < SHAPE[1] and 0 <= xx < SHAPE[2]:
                    patches[index, :, row, column] = x[yy, xx]
    patches = patches.reshape(len(SITES), -1)
    matrix = weight.reshape(64, -1)
    reference = patches @ matrix.T
    magnitude = np.abs(patches) @ np.abs(matrix.T)
    if composition != 'C':
        reference += bias
        magnitude += np.abs(bias)
    if composition == 'P':
        reference = np.where(reference >= 0, reference, reference * slope)
        magnitude *= np.maximum(1, np.abs(slope))
    return reference, magnitude


def _check_n1(output, reference, magnitude):
    y, x = np.array(SITES).T
    actual = output.view(np.float16)[0, y, x].astype(np.float64)
    delta = actual - reference.astype(np.float64)
    # Allow up to 4 half unit roundoffs of the absolute terms and 1e-5 floor.
    tolerance = (4 * 2 ** -11) * magnitude + 1e-5
    ratio = float(np.max(np.abs(delta) / tolerance))
    if ratio > 1:
        raise ValueError(f'N=1 exceeds FP32 error bound by {ratio:.3f}×')
    return dict(max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(reference)),
                max_tolerance_ratio=ratio)


def _synthetic_model():
    import torch
    from torch import nn

    modules = [nn.Conv2d(3, 64, 3, padding=1), nn.PReLU(64)]
    for _ in range(16):
        modules.extend((nn.Conv2d(64, 64, 3, padding=1), nn.PReLU(64)))
    modules.append(nn.Conv2d(64, 48, 3, padding=1))
    body = nn.Sequential(*modules).to(dtype=torch.float16)
    with torch.inference_mode():
        for conv in body[::2]:
            conv.weight.zero_()
            conv.bias.zero_()
        for activation in body[1::2]:
            activation.weight.fill_(1)
        for channel in range(64):
            body[0].weight[channel, channel % 3, 1, 1] = -0.5
            body[0].bias[channel] = 0.25
            for layer in range(1, 17):
                conv = body[2 * layer]
                source = (channel + layer) % 64
                conv.weight[channel, source, 1, 1] = 1
                if layer in (1, 5):
                    row, column = divmod(channel % 9, 3)
                    conv.weight[channel, (source + 1) % 64, row, column] = 0.5
                    conv.bias[channel] = (channel % 3 - 1) * 0.125
                    body[2 * layer + 1].weight[channel] = 0.25 * (channel % 3 + 1)
    return body


def _synthetic_reference(x, composition, *, scalar=None, layers=16):
    """Evaluate exactly representable sparse taps without either GPU engine."""
    channels = np.arange(64)
    rows = np.arange(SHAPE[1])[:, None, None]
    columns = np.arange(SHAPE[2])[None, :, None]
    for layer in range(1, layers + 1):
        source = (channels + layer) % 64
        output = x[..., source].copy()
        if layer in (1, 5):
            padded = np.pad(x[0], ((1, 1), (1, 1), (0, 0)))
            second = padded[rows + (channels % 9 // 3), columns + (channels % 3),
                            (source + 1) % 64]
            output += 0.5 * second
            if composition != 'C':
                output += (channels % 3 - 1) * 0.125
            if composition == 'P':
                np.multiply(output, 0.25 * (channels % 3 + 1), out=output, where=output < 0)
        if scalar is not None:
            np.multiply(output, scalar, out=output, where=output < 0)
        x = output
        if layer in LAYERS:
            yield layer, np.ascontiguousarray(x, dtype=np.float16)


def _synthetic(rows):
    bridge = _bridge(_synthetic_model())
    rng = np.random.default_rng(21)
    rgb = rng.integers(0, 2, (480, 640, 3), dtype=np.uint8) * 255
    images = (rgb, rgb ^ 255)
    for image in images:
        expected = np.ascontiguousarray(
            (0.25 - 0.5 * (image[..., np.arange(64) % 3] / 255))[None], dtype=np.float16)
        actual = bridge.input(image)
        _assert_same(actual, expected.view(np.uint16), 'Synthetic Conv1')
    checked = []
    for composition in COMPOSITIONS:
        references = [
            _synthetic_reference(bridge.stored_input(index).view(np.float16).astype(np.float32),
                                 composition)
            for index in range(len(images))
        ]
        for x_result, y_result in zip(*references, strict=True):
            layers, reference_x = x_result
            _, reference_y = y_result
            for row in rows:
                if row['composition'] != composition or row['layers'] != layers:
                    continue
                first = None
                for frame, reference in ((1, reference_x), (2, reference_y), (1, reference_x)):
                    actual = _run(bridge, row, frame, audit=True)[0]
                    # Different sign of zero has no effect on convolution.
                    if not np.array_equal(actual.view(np.float16), reference):
                        raise ValueError(f'Synthetic reference mismatch: {row["id"]}, {frame}')
                    if frame == 1 and first is None:
                        first = actual
                    elif frame == 1:
                        _assert_same(actual, first, f'Synthetic reuse {row["id"]}')
                checked.append(row['id'])
    return dict(conditions=checked, sequence=[1, 2, 1], exact_values=True,
                repeat_bitwise=True, checked_working_inputs=True, checked_borders=True)


def _preflight(bridge, rows, body):
    real, errors, cpu, split, wrap = [], [], [], [], []
    for frame in FRAMES:
        x = bridge.stored_input(frame - 1)
        for composition in COMPOSITIONS:
            reference, magnitude = _reference_n1(x, body, composition)
            for layers in LAYERS:
                group = [row for row in rows
                         if row['composition'] == composition and row['layers'] == layers]
                outputs = {}
                finite = {}
                for row in group:
                    name = row['id']
                    output = _run(bridge, row, frame, audit=True)[0]
                    repeat = _run(bridge, row, frame)[0]
                    _assert_same(output, repeat, f'Real repeat {name} #{frame}')
                    invalid = int(np.count_nonzero(~np.isfinite(output.view(np.float16))))
                    finite[name] = not invalid
                    real.append(dict(condition=name, frame=frame, shape=list(output.shape),
                                     sha256=_hash(output), repeat_bitwise=True,
                                     nonfinite=invalid, input_restored=True,
                                     borders_zero=True if row['engine'] == 'T' else None))
                    if invalid and composition == 'P':
                        raise ValueError(f'Nonfinite P output for {name} on frame {frame}')
                    if layers == 1 and not invalid:
                        cpu.append(dict(condition=name, frame=frame,
                                        **_check_n1(output, reference, magnitude)))
                    outputs[name] = output
                graph, tensor = (f'{engine}{layers}{composition}' for engine in 'GT')
                if finite[graph] and finite[tensor]:
                    errors.append(dict(frame=frame, composition=composition, layers=layers,
                                       **_error(outputs[tensor], outputs[graph])))
                if 'G16split' in outputs:
                    split.append(dict(frame=frame, **_error(outputs['G16split'], outputs[graph])))
                    _assert_same(outputs['T16wrap'], outputs[tensor], f'T16wrap #{frame}')
                    wrap.append(dict(frame=frame, bitwise=True))
        print(f'Preflight {frame:02d} verified', flush=True)
    return dict(real=real, t_minus_g=errors, n1_cpu=cpu,
                g16split=split, t16wrap=wrap, n1_sites=SITES,
                n1_limit='abs(error) <= 4 * 2^-11 * abs_terms + 1e-5')


def _skips(rows, checks):
    skips = []
    for composition in 'CB':
        affected = {row['id']: row['layers'] for row in rows if row['composition'] == composition}
        nonfinite = [check for check in checks
                     if check['condition'] in affected and check['nonfinite']]
        if nonfinite:
            first = min(affected[check['condition']] for check in nonfinite)
            skips.append(dict(composition=composition, first_invalid_n=first,
                              conditions=[name for name, layers in affected.items() if layers >= first],
                              nonfinite=nonfinite))
    return skips


def _assert_sources(bridge, inputs):
    for index, record in enumerate(inputs):
        if _hash(bridge.stored_input(index)) != record['x_sha256']:
            raise ValueError(f'Immutable X changed for frame {record["frame"]}')


def measure(weights, repo):
    """Verify all 32 conditions and record four timed blocks of valid conditions."""
    import torch

    torch.set_num_threads(1)
    started = time.monotonic()
    rows = conditions()
    synthetic = _synthetic(rows)
    print('Synthetic 32 conditions verified', flush=True)
    body = candidate.load_model(weights / 'anime.pth').to(dtype=torch.float16)[:-1]
    bridge = _bridge(body)
    inputs = []
    for frame in FRAMES:
        png = repo / 'frames' / f'480-{frame:02d}.png'
        with Image.open(png) as image:
            x = bridge.input(np.array(image.convert('RGB')))
        if x.shape != SHAPE or x.dtype != np.uint16 or not np.isfinite(x.view(np.float16)).all():
            raise ValueError(f'Invalid Conv1 map for frame {frame}')
        with png.open('rb') as stream:
            png_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        inputs.append(dict(frame=frame, png_sha256=png_sha, x_sha256=_hash(x)))
    checks = _preflight(bridge, rows, body)
    checks['synthetic'] = synthetic
    _assert_sources(bridge, inputs)
    skips = _skips(rows, checks['real'])
    excluded = {name for skip in skips for name in skip['conditions']}
    orders = block_orders(rows, excluded)
    by_id = {row['id']: row for row in rows}
    if skips:
        print(f'Excluded preflight overflow: {sorted(excluded)}', flush=True)
    for name in orders[0]:
        for frame in FRAMES:
            _run(bridge, by_id[name], frame, read=False)
    print(f'Warmup complete for {len(orders[0])} conditions', flush=True)

    samples = []
    for block, order in enumerate(orders, 1):
        for name in order:
            for frame in FRAMES:
                _, intervals, roots, zero_duration = _run(bridge, by_id[name], frame, read=False)
                samples.append(dict(block=block, condition=name, frame=frame, ms=intervals,
                                    root_count=roots, zero_duration_roots=zero_duration))
        print(f'Block {block}/4 complete', flush=True)
    _assert_sources(bridge, inputs)
    checks['stored_inputs_unchanged'] = True
    with (weights / 'anime.pth').open('rb') as checkpoint:
        weights_sha = hashlib.file_digest(checkpoint, 'sha256').hexdigest()
    return dict(
        schema_version=1, method='D21A', base_sha='1047ce2',
        environment=dict(macos=platform.mac_ver()[0], arch=platform.machine(),
                         gpu=bridge.device(), python=platform.python_version(),
                         torch=str(torch.__version__), numpy=np.__version__,
                         metal_sdk=subprocess.check_output(
                             ['xcrun', '--show-sdk-version'], text=True).strip()),
        conditions=rows, order_s=[row['id'] for row in rows], block_orders=orders,
        inputs=inputs, weights_sha256=weights_sha, checks=checks, skips=skips,
        warmup_per_condition=10, samples=samples, summary_ms=summarize(samples),
        elapsed_s=time.monotonic() - started)


def main():
    """Write a fresh report after all checks and measurement blocks finish."""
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
