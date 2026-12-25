"""Construct and describe the single FP16 ML Program for D24A."""

from collections import Counter
import hashlib
import json

import numpy as np


INPUT_SHAPE = (1, 3, 480, 640)
OUTPUT_SHAPE = (1, 48, 480, 640)
MODES = {'N': 'CPU_AND_NE', 'G': 'CPU_AND_GPU', 'A': 'ALL'}


def _parameter(tensor, shape):
    result = tensor.detach().cpu().contiguous().numpy()
    if (result.shape != shape or result.dtype != np.float16
            or not np.isfinite(result).all()):
        raise ValueError(f'Expected a finite FP16 parameter of shape {shape}')
    return result


def parameters(body):
    """Extract the H14-rounded OIHW filters, biases and per-channel slopes."""
    from lab import h12

    weights, biases, slopes = h12._parameters(body, True)
    if (len(weights), len(biases), len(slopes)) != (18, 18, 17):
        raise ValueError('Expected 18 convolutions and 17 PReLUs')
    layers = []
    for index in range(18):
        convolution = body[2 * index]
        if (convolution.stride != (1, 1) or convolution.padding != (1, 1)
                or convolution.dilation != (1, 1) or convolution.groups != 1
                or convolution.padding_mode != 'zeros'):
            raise ValueError('Expected a stride-1, zero-padded convolution')
        in_channels = 3 if index == 0 else 64
        out_channels = 48 if index == 17 else 64
        layer = {'weight': _parameter(weights[index], (out_channels, in_channels, 3, 3)),
                 'bias': _parameter(biases[index], (out_channels,))}
        if index < 17:
            layer['slope'] = _parameter(slopes[index], (64,))
        layers.append(layer)
    return layers


def fingerprint(layers):
    """Describe parameters in layer order and hash their FP16 bytes."""
    entries = []
    for index, layer in enumerate(layers, 1):
        for name, tensor in layer.items():
            entries.append(dict(layer=index, name=name, shape=list(tensor.shape),
                                dtype=str(tensor.dtype),
                                sha256=hashlib.sha256(tensor.tobytes()).hexdigest()))
    encoded = json.dumps(entries, sort_keys=True, separators=(',', ':')).encode()
    return dict(tensors=entries, sha256=hashlib.sha256(encoded).hexdigest())


def prepare(layers, package, compiled):
    """Save one ML Program and compile it for reuse across compute units."""
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    for path in (package, compiled):
        if path.exists():
            raise FileExistsError(path)

    @mb.program(input_specs=[mb.TensorSpec(shape=INPUT_SHAPE, dtype=types.fp16)],
                opset_version=ct.target.macOS14)
    def program(rgb):
        x = rgb
        for index, layer in enumerate(layers, 1):
            x = mb.conv(x=x, weight=layer['weight'], bias=layer['bias'],
                        pad_type='custom', pad=[1, 1, 1, 1], strides=[1, 1],
                        name='residual' if index == 18 else f'conv_{index:02d}')
            if 'slope' in layer:
                x = mb.prelu(x=x, alpha=layer['slope'], name=f'prelu_{index:02d}')
        return x

    # The graph is already FP16. Keep operator boundaries intact in MIL.
    model = ct.convert(program, convert_to='mlprogram',
                       minimum_deployment_target=ct.target.macOS14,
                       compute_precision=ct.precision.FLOAT32,
                       pass_pipeline=ct.PassPipeline.EMPTY, skip_model_load=True)
    spec = model.get_spec()
    for feature, shape in zip((*spec.description.input, *spec.description.output),
                              (INPUT_SHAPE, OUTPUT_SHAPE), strict=True):
        array_type = feature.type.multiArrayType
        if (tuple(array_type.shape) != shape
                or array_type.ArrayDataType.Name(array_type.dataType) != 'FLOAT16'):
            raise ValueError('Export changed the FP16 model interface')
    package.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(package))
    return ct.models.utils.compile_model(str(package), str(compiled))


def compute_units(mode):
    """Resolve the only Core ML variable in the experiment."""
    import coremltools as ct

    return ct.ComputeUnit[MODES[mode]]


def compute_plan(compiled, mode):
    """Record the plan for this compiled graph and compute unit selection."""
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(str(compiled), compute_units=compute_units(mode))
    block = plan.model_structure.program.functions['main'].block
    operations = []
    counts = {'conv': Counter(), 'prelu': Counter()}
    for index, operation in enumerate(block.operations):
        kind = operation.operator_name
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        cost = plan.get_estimated_cost_for_mlprogram_operation(operation)
        preferred = (type(usage.preferred_compute_device).__name__
                     if usage and usage.preferred_compute_device else None)
        supported = ([type(device).__name__ for device in usage.supported_compute_devices]
                     if usage is not None else None)
        operations.append(dict(index=index, operator=kind,
                               outputs=[output.name for output in operation.outputs],
                               preferred=preferred, supported=supported,
                               weight=cost.weight if cost is not None else None))
        base_kind = kind.rsplit('.', 1)[-1]
        if base_kind in counts:
            counts[base_kind][preferred or 'unknown'] += 1
    if tuple(sum(count.values()) for count in counts.values()) != (18, 17):
        raise ValueError('Compute plan changed the Conv/PReLU counts')
    return dict(compute_units=MODES[mode], operations=operations, preferred_counts=counts)
