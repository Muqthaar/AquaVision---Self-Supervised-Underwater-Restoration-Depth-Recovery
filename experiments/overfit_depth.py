import argparse
import torch
from torch.utils.data import DataLoader, Subset

from network import AquaVisionNet
from losses import warp_from_disparity, photometric_loss, disp_smoothness_loss
from datasets import StereoDataset


def overfit_depth(stereo_dir, n_samples=8, epochs=200, lr=1e-3, image_size=256,
                   left_folder="left", right_folder="right"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_ds = StereoDataset(stereo_dir, image_size=image_size,
                             left_folder=left_folder, right_folder=right_folder)
    n = min(n_samples, len(full_ds))
    small_ds = Subset(full_ds, list(range(n)))
    loader = DataLoader(small_ds, batch_size=n, shuffle=False)

    model = AquaVisionNet(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    left, right = next(iter(loader))
    left, right = left.to(device), right.to(device)

    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        disp_l, _ = model(left)
        recon_left = warp_from_disparity(right, disp_l, max_disp=0.3)
        loss = photometric_loss(recon_left, left) + 0.001 * disp_smoothness_loss(disp_l, left)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d}: loss={loss.item():.5f}")

    print(f"\nfirst loss: {losses[0]:.5f}  ->  last loss: {losses[-1]:.5f}")
    print("Look at the trend, not one fixed number: loss should fall sharply and")
    print("keep trending down, not flatten out near the starting value in the")
    print("first 20-30 epochs. If it's flat from the start, check: learning rate,")
    print("that disp isn't stuck at 0 or 1 (a dead Sigmoid), that gradients are")
    print("actually nonzero, and that left_folder/right_folder point at real,")
    print("matching images -- not that it hit some exact target number.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stereo_dir", type=str, required=True)
    p.add_argument("--left_folder", type=str, default="left")
    p.add_argument("--right_folder", type=str, default="right")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image_size", type=int, default=256)
    args = p.parse_args()
    overfit_depth(args.stereo_dir, n_samples=args.n_samples, epochs=args.epochs, lr=args.lr,
                  image_size=args.image_size, left_folder=args.left_folder, right_folder=args.right_folder)
