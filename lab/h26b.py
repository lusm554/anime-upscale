"""Fold a synthetic Conv1 activation reconstruction into Conv2."""

import numpy as np
import torch


def _patches() -> np.ndarray:
    """Generate fixed NHWC RGB patches including padded edges and corners."""
    rng = np.random.Generator(np.random.PCG64(25))
    count = 4096
    colors = rng.random((3, count, 1, 1, 3))
    solid = np.broadcast_to(colors[0], (count, 3, 3, 3))
    angle = rng.uniform(0, 2 * np.pi, (count, 1, 1))
    offset = rng.uniform(-1.5, 1.5, (count, 1, 1))
    row, column = np.mgrid[-1:2, -1:2]
    half_plane = row * np.sin(angle) + column * np.cos(angle) >= offset
    edges = np.where(half_plane[..., None], colors[1], colors[2])
    noise = np.clip(colors[0] + rng.normal(0, 0.02, solid.shape), 0, 1)
    groups = (solid, edges, noise, rng.random(solid.shape))

    padded = []
    subset = np.concatenate([group[:32] for group in groups])
    for pad_row in (None, 0, 2):
        for pad_column in (None, 0, 2):
            if pad_row is None and pad_column is None:
                continue
            boundary = subset.copy()
            if pad_row is not None:
                boundary[:, pad_row, :, :] = 0
            if pad_column is not None:
                boundary[:, :, pad_column, :] = 0
            padded.append(boundary)
    return np.concatenate([*groups, *padded])


def _fit(activations: np.ndarray, channels: int) -> tuple[list[int], np.ndarray]:
    """Select channels by residual column norm and fit an uncentered map."""
    residual = activations.copy()
    selected = []
    for _ in range(channels):
        norms = np.einsum('ni,ni->i', residual, residual)
        norms[selected] = -np.inf
        pivot = int(np.argmax(norms))
        selected.append(pivot)
        if norms[pivot] > 0:
            direction = residual[:, pivot] / np.sqrt(norms[pivot])
            residual -= np.outer(direction, direction @ residual)
    reconstruction, *_ = np.linalg.lstsq(activations[:, selected], activations, rcond=None)
    return selected, reconstruction


def narrow_input_pair(
    weights: list[torch.Tensor], biases: list[torch.Tensor], slopes: list[torch.Tensor]
) -> float:
    """Narrow the first feature map in place and return relative fit error."""
    first = weights[0].numpy().astype(np.float64)
    first_bias = biases[0].numpy().astype(np.float64)
    first_slope = slopes[0].numpy().astype(np.float64)
    patches = _patches().transpose(0, 3, 1, 2).reshape(-1, 27)
    linear = patches @ first.reshape(64, 27).T + first_bias
    activations = np.where(linear > 0, linear, linear * first_slope)
    selected, reconstruction = _fit(activations, 32)

    folded = np.einsum('oiyx,ji->ojyx', weights[1].numpy().astype(np.float64),
                       reconstruction, optimize=True)
    weights[0] = weights[0][selected]
    weights[1] = torch.from_numpy(folded.astype(np.float16, order='C'))
    biases[0] = biases[0][selected]
    slopes[0] = slopes[0][selected]

    magnitude = np.linalg.norm(activations)
    if magnitude == 0:
        return 0.0
    return float(np.linalg.norm(activations[:, selected] @ reconstruction - activations)
                 / magnitude)
