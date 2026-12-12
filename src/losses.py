import torch
import torch.nn as nn
import torch.nn.functional as F


def warp_from_disparity(img, disp, max_disp=0.3):
    B, C, H, W = img.shape
    device = img.device
    ys, xs = torch.meshgrid(
        torch.linspace(-1, 1, H, device=device),
        torch.linspace(-1, 1, W, device=device),
        indexing="ij",
    )
    xs = xs.unsqueeze(0).expand(B, H, W)
    ys = ys.unsqueeze(0).expand(B, H, W)
    disp_grid_units = disp.squeeze(1) * max_disp * 2.0
    x_sample = xs - disp_grid_units
    grid = torch.stack([x_sample, ys], dim=-1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)


def ssim(x, y):
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    pool = nn.AvgPool2d(3, 1, padding=0)
    x = F.pad(x, (1, 1, 1, 1), mode="reflect")
    y = F.pad(y, (1, 1, 1, 1), mode="reflect")
    mu_x, mu_y = pool(x), pool(y)
    sigma_x = pool(x * x) - mu_x ** 2
    sigma_y = pool(y * y) - mu_y ** 2
    sigma_xy = pool(x * y) - mu_x * mu_y
    ssim_n = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    ssim_d = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x + sigma_y + C2)
    return torch.clamp((1 - ssim_n / ssim_d) / 2, 0, 1)


def photometric_loss(pred_img, target_img, alpha=0.85):
    l1 = torch.abs(pred_img - target_img).mean(1, keepdim=True)
    ssim_map = ssim(pred_img, target_img).mean(1, keepdim=True)
    return (alpha * ssim_map + (1 - alpha) * l1).mean()


def disp_smoothness_loss(disp, img):
    grad_disp_x = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
    grad_disp_y = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])
    grad_img_x = torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]).mean(1, keepdim=True)
    grad_img_y = torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]).mean(1, keepdim=True)
    grad_disp_x = grad_disp_x * torch.exp(-grad_img_x)
    grad_disp_y = grad_disp_y * torch.exp(-grad_img_y)
    return grad_disp_x.mean() + grad_disp_y.mean()


def restoration_loss(restored, reference, alpha=0.85):
    l1 = torch.abs(restored - reference).mean(1, keepdim=True)
    ssim_map = ssim(restored, reference).mean(1, keepdim=True)
    return (alpha * ssim_map + (1 - alpha) * l1).mean()
