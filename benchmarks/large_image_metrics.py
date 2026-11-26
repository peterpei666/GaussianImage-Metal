"""Full-resolution metrics with bounded SSIM working storage."""
import math

import torch
import torch.nn.functional as F
from pytorch_msssim.ssim import _fspecial_gauss_1d, _ssim


@torch.no_grad()
def full_resolution_metrics(image, target, stripe_rows=128):
    if image.shape != target.shape or image.ndim != 4:
        raise ValueError("Metrics require matching NCHW images")
    if image.device.type != "cpu" or target.device.type != "cpu":
        raise ValueError("Striped metrics require CPU images")
    if stripe_rows < 1:
        raise ValueError("stripe_rows must be positive")
    height = image.shape[-2]
    squared_error = 0.0
    for start in range(0, height, stripe_rows):
        difference = image[:, :, start:start+stripe_rows] - target[:, :, start:start+stripe_rows]
        squared_error += difference.square().sum(dtype=torch.float64).item()
    mse = squared_error/image.numel()
    result = dict(psnr=-10*math.log10(mse) if mse else "inf", ms_ssim=None, mse=mse)
    if min(image.shape[-2:]) <= 160:
        return result

    window = _fspecial_gauss_1d(11, 1.5).repeat(image.shape[1], 1, 1, 1)
    weights = image.new_tensor([.0448, .2856, .3001, .2363, .1333])
    x, y = image, target
    values = []
    for level in range(5):
        valid_rows = x.shape[-2]-10
        ssim_sum = torch.zeros(x.shape[:2], dtype=torch.float64)
        cs_sum = torch.zeros_like(ssim_sum)
        for start in range(0, valid_rows, stripe_rows):
            count = min(stripe_rows, valid_rows-start)
            # The ten-row halo gives exactly the same valid convolution centers
            # as a full-image pass. Each center contributes once.
            ssim, cs = _ssim(x[:, :, start:start+count+10],
                             y[:, :, start:start+count+10],
                             data_range=1., win=window, size_average=False)
            ssim_sum += ssim.double()*count
            cs_sum += cs.double()*count
        value = (ssim_sum if level == 4 else cs_sum)/valid_rows
        values.append(torch.relu(value.to(image.dtype)))
        if level < 4:
            padding = [size % 2 for size in x.shape[-2:]]
            x = F.avg_pool2d(x, 2, padding=padding)
            y = F.avg_pool2d(y, 2, padding=padding)
    result["ms_ssim"] = torch.prod(torch.stack(values)**weights[:, None, None], dim=0).mean().item()
    return result
