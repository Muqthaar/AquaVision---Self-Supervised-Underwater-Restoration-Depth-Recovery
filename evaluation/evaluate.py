import torch
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

def depth_metrics(pred, gt, mask=None):
    if mask is None:
        mask = gt > 0
    pred, gt = pred[mask], gt[mask]
    abs_rel = np.mean(np.abs(pred - gt) / gt)
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    thresh = np.maximum(pred / gt, gt / pred)
    return {
        "AbsRel": abs_rel, "RMSE": rmse,
        "delta1.25": np.mean(thresh < 1.25),
        "delta1.25^2": np.mean(thresh < 1.25 ** 2),
        "delta1.25^3": np.mean(thresh < 1.25 ** 3),
    }

def restoration_metrics(restored, reference):
    p = psnr_fn(reference, restored, data_range=1.0)
    s = ssim_fn(reference, restored, data_range=1.0, channel_axis=2)
    return {"PSNR": p, "SSIM": s}

def disparity_to_depth(disp, baseline_m, focal_px, max_disp_frac=0.3, image_width_px=256):
    disp_px = disp * max_disp_frac * image_width_px
    disp_px = np.clip(disp_px, 1e-3, None)
    return (baseline_m * focal_px) / disp_px
