"""Validate public tensor layouts before passing raw pointers to native code."""

import operator

import torch


def image_size(height, width, tiles=None):
    try:
        height, width = operator.index(height), operator.index(width)
    except TypeError as error:
        raise ValueError("Image dimensions must be positive integers") from error
    if min(height, width) < 1 or max(height, width) > 0x7fffffff or height * width > 0xffffffff:
        raise ValueError("Image dimensions must be positive and fit native 32-bit indexing")
    expected = ((width + 15) // 16, (height + 15) // 16, 1)
    if tiles is not None and tuple(tiles) != expected:
        raise ValueError("tile_bounds must match 16x16 tiles")
    return height, width


def cpu_tensor(name, value, dtype=torch.float32):
    if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != dtype:
        raise TypeError(f"{name} must be a CPU {dtype} tensor")


def raster_inputs(xys, depths, radii, conics, hits, colors, opacity, height, width, background):
    image_size(height, width)
    for name, value in (("xys", xys), ("depths", depths), ("conics", conics),
                        ("colors", colors), ("opacity", opacity)):
        cpu_tensor(name, value)
    cpu_tensor("radii", radii, torch.int32)
    cpu_tensor("num_tiles_hit", hits, torch.int32)
    if xys.ndim != 2 or xys.shape[1] != 2:
        raise ValueError("xys must have dimensions (N, 2)")
    n = xys.shape[0]
    if colors.ndim != 2 or colors.shape[0] != n or colors.shape[1] < 1:
        raise ValueError("colors must have dimensions (N, D) with D positive")
    if conics.shape != (n, 3):
        raise ValueError("conics must have dimensions (N, 3)")
    for name, value in (("depths", depths), ("radii", radii), ("num_tiles_hit", hits), ("opacity", opacity)):
        if value.shape not in ((n,), (n, 1)):
            raise ValueError(f"{name} must have dimensions (N,) or (N, 1)")
    if background is not None:
        cpu_tensor("background", background)
        if background.shape != (colors.shape[1],):
            raise ValueError("background must contain one value per color channel")
