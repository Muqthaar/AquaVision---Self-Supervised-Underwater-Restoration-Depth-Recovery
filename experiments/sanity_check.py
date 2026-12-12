import torch
from network import AquaVisionNet
from losses import warp_from_disparity, photometric_loss, disp_smoothness_loss, restoration_loss

model = AquaVisionNet(pretrained=False)
x = torch.randn(2, 3, 256, 256)
disp, restored = model(x)
print("disp shape:", disp.shape, "range:", disp.min().item(), disp.max().item())
print("restored shape:", restored.shape, "range:", restored.min().item(), restored.max().item())
assert disp.shape == (2, 1, 256, 256)
assert restored.shape == (2, 3, 256, 256)
print("network.py: shapes correct.\n")

img = torch.rand(2, 3, 256, 256)
d = torch.rand(2, 1, 256, 256)
warped = warp_from_disparity(img, d)
print("warped shape:", warped.shape)
p_loss = photometric_loss(warped, img)
s_loss = disp_smoothness_loss(d, img)
r_loss = restoration_loss(img, img)
print("photometric_loss:", p_loss.item())
print("smoothness_loss:", s_loss.item())
print("restoration_loss(identical images):", r_loss.item())
assert not torch.isnan(p_loss) and not torch.isnan(s_loss) and not torch.isnan(r_loss)
print("losses.py: no NaNs, restoration_loss on identical images ~0:", r_loss.item() < 0.01)
