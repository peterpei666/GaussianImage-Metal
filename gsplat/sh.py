"""Python bindings for SH"""

# Modified for the C++ and Metal backends.

from . import backend as _C
from ._validation import cpu_tensor

import operator

from jaxtyping import Float
from torch import Tensor
from torch.autograd import Function


def num_sh_bases(degree: int):
    degree = operator.index(degree)
    if not 0 <= degree <= 4:
        raise ValueError("SH degree must be between 0 and 4")
    if degree == 0:
        return 1
    if degree == 1:
        return 4
    if degree == 2:
        return 9
    if degree == 3:
        return 16
    return 25


def deg_from_sh(num_bases: int):
    if num_bases == 1:
        return 0
    if num_bases == 4:
        return 1
    if num_bases == 9:
        return 2
    if num_bases == 16:
        return 3
    if num_bases == 25:
        return 4
    raise ValueError("Invalid number of SH bases; expected 1, 4, 9, 16 or 25")


def spherical_harmonics(
    degrees_to_use: int,
    viewdirs: Float[Tensor, "*batch 3"],
    coeffs: Float[Tensor, "*batch D C"],
) -> Float[Tensor, "*batch D C"]:
    """Compute spherical harmonics

    Note:
        This function is only differentiable to the input coeffs.

    Args:
        degrees_to_use (int): degree of SHs to use (<= total number available).
        viewdirs (Tensor): viewing directions.
        coeffs (Tensor): harmonic coefficients.

    Returns:
        The spherical harmonics.
    """
    bases = num_sh_bases(degrees_to_use)
    cpu_tensor("viewdirs", viewdirs)
    cpu_tensor("coeffs", coeffs)
    if viewdirs.ndim < 1 or viewdirs.shape[-1] != 3 or coeffs.ndim < 2 or coeffs.shape[-1] != 3:
        raise ValueError("Expected viewdirs (*batch, 3) and coeffs (*batch, D, 3)")
    if viewdirs.shape[:-1] != coeffs.shape[:-2]:
        raise ValueError("SH directions and coefficients must have the same batch shape")
    deg_from_sh(coeffs.shape[-2])
    if coeffs.shape[-2] < bases:
        raise ValueError("Insufficient SH coefficients for the requested degree")
    # Native kernels use a flat Gaussian index; preserve arbitrary public batch
    # dimensions, including an empty batch, in both output and autograd.
    output = _SphericalHarmonics.apply(
        degrees_to_use, viewdirs.reshape(-1, 3).contiguous(),
        coeffs.reshape(-1, coeffs.shape[-2], 3).contiguous(),
    )
    return output.reshape(*viewdirs.shape[:-1], 3)


class _SphericalHarmonics(Function):
    """Compute spherical harmonics

    Args:
        degrees_to_use (int): degree of SHs to use (<= total number available).
        viewdirs (Tensor): viewing directions.
        coeffs (Tensor): harmonic coefficients.
    """

    @staticmethod
    @_C.record_backend
    def forward(
        ctx,
        degrees_to_use: int,
        viewdirs: Float[Tensor, "*batch 3"],
        coeffs: Float[Tensor, "*batch D C"],
    ):
        num_points = coeffs.shape[0]
        ctx.degrees_to_use = degrees_to_use
        degree = deg_from_sh(coeffs.shape[-2])
        ctx.degree = degree
        ctx.save_for_backward(viewdirs)
        return _C.compute_sh_forward(
            num_points, degree, degrees_to_use, viewdirs, coeffs
        )

    @staticmethod
    @_C.restore_backend
    def backward(ctx, v_colors: Float[Tensor, "*batch 3"]):
        degrees_to_use = ctx.degrees_to_use
        degree = ctx.degree
        viewdirs = ctx.saved_tensors[0]
        num_points = v_colors.shape[0]
        return (
            None,
            None,
            _C.compute_sh_backward(
                num_points, degree, degrees_to_use, viewdirs, v_colors
            ),
        )
