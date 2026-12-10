"""Compact exact zero padding in frozen RoFormer inference weights."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _used_width(active):
    indices = np.flatnonzero(active)
    return int(indices[-1]) + 1 if indices.size else 1


def _output_rows(layer):
    active = np.any(np.asarray(layer.weight) != 0, axis=1)
    if "bias" in layer:
        active |= np.asarray(layer.bias) != 0
    return active


def _input_columns(layer):
    return np.any(np.asarray(layer.weight) != 0, axis=0)


class _TrimmedLinear(nn.Module):
    """Use a smaller matrix and restore the output shape for residual connections."""

    def __init__(self, layer, rows, columns):
        super().__init__()
        self.weight = mx.contiguous(layer.weight[:rows, :columns])
        if "bias" in layer:
            self.bias = mx.contiguous(layer.bias[:rows])
        self.padding = layer.weight.shape[0] - rows

    def __call__(self, x):
        x = x[..., :self.weight.shape[1]]
        y = mx.addmm(self.bias, x, self.weight.T) if "bias" in self else x @ self.weight.T
        if self.padding:
            y = mx.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, self.padding)])
        return y


def _trim_projection(parent, key):
    layer = parent[key]
    rows = _used_width(_output_rows(layer))
    columns = _used_width(_input_columns(layer))
    if (rows, columns) != layer.weight.shape:
        parent[key] = _TrimmedLinear(layer, rows, columns)


def _trim_hidden(pairs):
    # GELU and tanh preserve zero. A hidden channel can also be dropped
    # when its outgoing weights are all zero, even if its bias is nonzero.
    # Bands share one width so the backend can still batch their projections.
    width = max(_used_width(_output_rows(left) & _input_columns(right))
                for left, right in pairs)
    for left, right in pairs:
        if width < left.weight.shape[0]:
            left.weight = mx.contiguous(left.weight[:width])
            if "bias" in left:
                left.bias = mx.contiguous(left.bias[:width])
            right.weight = mx.contiguous(right.weight[:, :width])


def compact_projections(network):
    for i in range(network.depth):
        block = getattr(network, f"layers_{i}")
        for transformer in (block.time_transformer, block.freq_transformer):
            for j in range(transformer.depth):
                layer = getattr(transformer, f"layers_{j}")
                ff = layer.ff.net.layers
                _trim_hidden([(ff[1], ff[4])])
                for parent, key in ((layer.attn, "to_qkv"), (layer.attn, "to_gates"),
                                    (layer.attn.to_out.layers, 0), (ff, 1), (ff, 4)):
                    _trim_projection(parent, key)

    for stem in range(network.num_stems):
        mask = getattr(network, f"mask_estimators_{stem}")
        for _, group in mask._grouped_band_indices:
            stacks = [getattr(mask, mask._mlp_module_names[index]).layers for index in group]
            for i in range(0, len(stacks[0]) - 2, 2):
                if all(isinstance(stack[i + 1], nn.Tanh) for stack in stacks):
                    _trim_hidden([(stack[i], stack[i + 2]) for stack in stacks])

    _compact_residual(network)


def _compact_residual(network):
    # Only remove a residual channel if the band split and EVERY additive
    # branch produce an exact zero there, including their biases.
    bands = [getattr(network.band_split, name).linear
             for name in network.band_split._band_module_names]
    projections = []
    norms = [network.final_norm]
    consumers = []
    end_width = bands[0].weight.shape[0]
    for i in range(network.depth):
        block = getattr(network, f"layers_{i}")
        if block.has_linear:
            return
        for transformer in (block.time_transformer, block.freq_transformer):
            norms.append(transformer.norm)
            for j in range(transformer.depth):
                layer = getattr(transformer, f"layers_{j}")
                ff = layer.ff.net.layers
                norms.extend((layer.attn.norm, ff[0]))
                projections.extend((layer.attn.to_out.layers[0], ff[4]))
                consumers.extend((layer.attn.to_qkv, layer.attn.to_gates, ff[1]))
    if any(not isinstance(p, _TrimmedLinear) or p.weight.shape[0] + p.padding != end_width
           for p in projections):
        return
    if any(getattr(norm, "weight", None) is None or norm.weight.shape != (end_width,)
           or getattr(norm, "use_fast_norm", True) for norm in norms):
        return
    width = max(max(p.weight.shape[0] for p in projections),
                max(_used_width(_output_rows(band)) for band in bands))
    # The pinned reduction uses the same FP32 addition tree for these
    # power-of-two widths. The learned norm scale stays at its original value.
    if width != 128 or end_width != 256:
        return
    for band in bands:
        band.weight = mx.contiguous(band.weight[:width])
        if "bias" in band:
            band.bias = mx.contiguous(band.bias[:width])
    for projection in projections:
        projection.padding = width - projection.weight.shape[0]
    for norm in norms:
        norm.weight = norm.weight[:width]
    for stem in range(network.num_stems):
        mask = getattr(network, f"mask_estimators_{stem}")
        consumers.extend(getattr(mask, name).layers[0] for name in mask._mlp_module_names)
    for projection in consumers:
        projection.weight = mx.contiguous(projection.weight[:, :width])
