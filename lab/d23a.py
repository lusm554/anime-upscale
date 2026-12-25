"""Measure TP vs compact slopes on Conv2–9 through lab/gpu_queue.py."""

import argparse
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import time

import numpy as np

from lab import candidate
from lab import d21a
from lab import d22a
from lab import h12


BASE_SHA = 'd7b07677938aba3cb459cdffa10f94afc4d51b17'
BLOCK_ORDERS = ('AB', 'BA', 'BA', 'AB') * 4
MODES = ('TP', 'TC')
PHASES = ('aa', 'experiment')


def slot_mode(phase, slot):
    """Return the kernel used by this phase and slot."""
    return 'TP' if phase == 'aa' or slot == 'A' else 'TC'


def transition(samples):
    """Apply the preregistered unrounded GPU gate to all measured blocks."""
    grouped = {}
    for row in samples:
        key = (row['phase'], row['block'], row['order'], row['slot'])
        grouped.setdefault(key, []).append(row['ms']['gpu_span'])

    blocks = {}
    for phase in PHASES:
        blocks[phase] = []
        for block, order in enumerate(BLOCK_ORDERS, 1):
            first, second = (grouped[(phase, block, order, slot)] for slot in 'AB')
            if len(first) != len(d21a.FRAMES) or len(second) != len(d21a.FRAMES):
                raise ValueError(f'Invalid block size: {phase} block {block}')
            mean_a, mean_b = statistics.fmean(first), statistics.fmean(second)
            blocks[phase].append(dict(block=block, order=order, mean_a_ms=mean_a,
                                      mean_b_ms=mean_b, d_ms=mean_a - mean_b))
    noise = float(np.percentile([abs(row['d_ms']) for row in blocks['aa']], 95))
    measured = blocks['experiment']
    mean = statistics.fmean(row['d_ms'] for row in measured)
    by_order = {order: statistics.fmean(row['d_ms'] for row in measured
                                        if row['order'] == order)
                for order in ('AB', 'BA')}
    positive = sum(row['d_ms'] > 0 for row in measured)
    return dict(noise_p95_ms=noise, mean_d_ms=mean, mean_d_by_order_ms=by_order,
                positive_blocks=positive, blocks=blocks,
                signal=mean > noise and all(value > 0 for value in by_order.values())
                and positive >= 12)


def _bridge(body):
    import torch

    levels = (torch.arange(256, dtype=torch.uint8).to('mps', dtype=torch.float16)
              [None, None, None, :] / 255).cpu().numpy().reshape(256)
    shader = '#include <metal_stdlib>\nusing namespace metal;\n' + h12._NORMALIZE
    shader += ''.join(
        Path(__file__).with_name(name).read_text(encoding='utf-8')
        for name in ('h17.metal', 'd21a.metal', 'd23a.metal')
    )
    return h12._load_bridge().CompactSlopeDiagnostic(
        *h12._parameters(body, True), shader, levels.view(np.uint16))


def _run(bridge, mode, frame, *, read=True, audit=False):
    output, intervals, roots = bridge.run(mode, frame - 1, read, audit)
    label = f'{mode} frame {frame}'
    if read and (output.shape != d21a.SHAPE or output.dtype != np.uint16):
        raise ValueError(f'Invalid output layout: {label}')
    if (len(roots) != 1 or roots[0]['start_ms'] != 0
            or roots[0]['end_ms'] != intervals['gpu_span']
            or any(not math.isfinite(value) or value <= 0 for value in intervals.values())
            or not 0 < roots[0]['start_s'] < roots[0]['end_s'] < math.inf):
        raise ValueError(f'Invalid timing: {label}')
    return output, intervals, roots


def _synthetic():
    import torch

    body = d21a._synthetic_model()
    channels = np.arange(64)
    slopes = np.arange(1, 65, dtype=np.float16) / np.float16(64)
    with torch.inference_mode():
        body[0].bias.fill_(-0.25)
        for layer in range(1, 9):
            conv, activation = body[2 * layer:2 * layer + 2]
            conv.weight.zero_()
            conv.bias.zero_()
            conv.weight[channels, channels, 1, 1] = 1
            activation.weight.fill_(1)
        body[17].weight.copy_(torch.from_numpy(slopes))
    bridge = _bridge(body)

    rgb = np.random.default_rng(23).integers(0, 2, (480, 640, 3), dtype=np.uint8) * 255
    sources = []
    for image in (rgb, rgb ^ 255):
        expected = np.ascontiguousarray(
            (-0.25 - 0.5 * (image[..., channels % 3] / 255))[None], dtype=np.float16)
        actual = bridge.input(image)
        d21a._assert_same(actual, expected.view(np.uint16), 'D23A synthetic Conv1')
        sources.append(actual)

    references = [(source.view(np.float16) * slopes).view(np.uint16) for source in sources]
    if not all(np.all(reference.view(np.float16) < 0) for reference in references):
        raise ValueError('D23A synthetic reference lacks negative outputs')
    hashes = []
    sequence = (1, 2, 1)
    for frame in sequence:
        digests = {}
        for mode in MODES:
            actual = _run(bridge, mode, frame, audit=True)[0]
            d21a._assert_same(actual, references[frame - 1],
                              f'D23A synthetic CPU {mode} frame {frame}')
            digests[mode] = d21a._hash(actual)
        hashes.append(digests)
    if hashes[0] != hashes[2] or hashes[0] == hashes[1]:
        raise ValueError('D23A synthetic X/Y/X sequence failed')
    for index, source in enumerate(sources):
        d21a._assert_same(bridge.stored_input(index), source, 'D23A synthetic immutable X')
    return dict(sequence=sequence, slopes=slopes.tolist(), slope_conv=9,
                negative_channels=64, checked_working_inputs=True,
                checked_tensor_borders=True, immutable_inputs=True, cpu_bitwise=True,
                repeat_bitwise=True, hashes=hashes,
                x_sha256=[d21a._hash(source) for source in sources])


def _preflight(bridge, prior):
    expected = {row['frame']: row['sha256'] for row in prior['checks']['real']
                if row['mode'] == 'TP'}
    checks = []
    for frame in d21a.FRAMES:
        outputs, digests = {}, {}
        for mode in MODES:
            output = _run(bridge, mode, frame, audit=True)[0]
            repeat = _run(bridge, mode, frame)[0]
            d21a._assert_same(output, repeat, f'D23A real repeat {mode} frame {frame}')
            if not np.isfinite(output.view(np.float16)).all():
                raise ValueError(f'Nonfinite output: {mode} frame {frame}')
            outputs[mode] = output
            digests[mode] = d21a._hash(output)
        if digests['TP'] != expected[frame]:
            raise ValueError(f'D22A TP output hash mismatch: frame {frame}')
        tp, tc = (outputs[mode] for mode in MODES)
        different = tp != tc
        bit_mismatches = int(np.count_nonzero(different))
        signed_zeros = int(np.count_nonzero(different & ((tp | tc) == 0x8000)))
        checks.append(dict(frame=frame, d22a_tp_sha256=expected[frame], sha256=digests,
                           shape=list(tp.shape), dtype='uint16', repeat_bitwise=True,
                           nonfinite=0, input_restored=True, tensor_borders_zero=True,
                           bit_mismatches=bit_mismatches, signed_zero_mismatches=signed_zeros))
        print(f'Preflight {frame:02d}: {bit_mismatches} bit mismatches', flush=True)
        if bit_mismatches:
            break
    return checks


def _sample(bridge):
    samples = []
    for phase in PHASES:
        for slot in 'AB':
            for frame in d21a.FRAMES:
                _run(bridge, slot_mode(phase, slot), frame, read=False)
        print(f'{phase}: 20 warmups complete', flush=True)
        for block, order in enumerate(BLOCK_ORDERS, 1):
            for position, slot in enumerate(order, 1):
                mode = slot_mode(phase, slot)
                for frame in d21a.FRAMES:
                    _, intervals, roots = _run(bridge, mode, frame, read=False)
                    samples.append(dict(phase=phase, block=block, order=order, position=position,
                                        slot=slot, mode=mode, frame=frame, ms=intervals,
                                        roots=roots))
            print(f'{phase}: block {block:02d}/16 complete', flush=True)
    return samples


def measure(weights, repo):
    """Verify both modes and measure only if the complete output bits match."""
    import torch

    torch.set_num_threads(1)
    started = time.monotonic()
    prior_path = repo / 'lab/results/22/a/matrix.json'
    prior = json.loads(prior_path.read_text(encoding='utf-8'))
    checkpoint = weights / 'anime.pth'
    weights_sha = d22a._digest(checkpoint)
    if weights_sha != prior['weights_sha256']:
        raise ValueError('D22A weights hash mismatch')

    synthetic = _synthetic()
    print('Synthetic 64 slopes verified against CPU', flush=True)
    body = candidate.load_model(checkpoint).to(dtype=torch.float16)[:-1]
    bridge = _bridge(body)
    inputs = d22a._prepare_inputs(bridge, repo, prior)
    real = _preflight(bridge, prior)
    bitwise = len(real) == len(inputs) and all(not row['bit_mismatches'] for row in real)
    d21a._assert_sources(bridge, inputs)
    samples = _sample(bridge) if bitwise else []
    d21a._assert_sources(bridge, inputs)

    return dict(
        schema_version=1, method='D23A', base_sha=BASE_SHA,
        source_sha=subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                           text=True).strip(),
        environment=dict(macos=platform.mac_ver()[0], arch=platform.machine(),
                         gpu=bridge.device(), python=platform.python_version(),
                         torch=str(torch.__version__), numpy=np.__version__,
                         metal_sdk=subprocess.check_output(
                             ['xcrun', '--show-sdk-version'], text=True).strip()),
        d22a_report_sha256=d22a._digest(prior_path), weights_sha256=weights_sha,
        buffers_bytes=bridge.buffer_bytes(), inputs=inputs, block_orders=BLOCK_ORDERS,
        warmup_per_slot=10, samples=samples,
        checks=dict(synthetic=synthetic, real=real, stored_inputs_unchanged=True,
                    bitwise_equal=bitwise),
        summary_ms={
            phase: d21a.summarize(dict(condition=row['slot'], ms=row['ms'])
                                  for row in samples if row['phase'] == phase)
            for phase in PHASES
        },
        transition=transition(samples) if bitwise else None,
        elapsed_s=time.monotonic() - started)


def main():
    """Write a new report and print the gate decision."""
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
    gated = report['transition']
    print(f'Saved {len(report["samples"])} measurements', flush=True)
    if gated is None:
        print('STOP_BITWISE', flush=True)
    else:
        print('SIGNAL' if gated['signal'] else 'STOP_NO_SIGNAL', flush=True)


if __name__ == '__main__':
    main()
