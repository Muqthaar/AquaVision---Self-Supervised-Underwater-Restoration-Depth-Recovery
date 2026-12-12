import argparse
import torch
from torch.utils.data import DataLoader, Subset

from network import AquaVisionNet
from losses import restoration_loss
from datasets import RestorationPairDataset


def overfit_restoration(restore_dir, n_samples=8, epochs=200, lr=1e-3, image_size=256,
                         raw_folder="raw", ref_folder="reference"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    full_ds = RestorationPairDataset(restore_dir, image_size=image_size,
                                      raw_folder=raw_folder, ref_folder=ref_folder)
    n = min(n_samples, len(full_ds))
    small_ds = Subset(full_ds, list(range(n)))
    loader = DataLoader(small_ds, batch_size=n, shuffle=False)

    model = AquaVisionNet(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    degraded, reference = next(iter(loader))
    degraded, reference = degraded.to(device), reference.to(device)

    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        _, restored = model(degraded)
        loss = restoration_loss(restored, reference)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if epoch % 20 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:4d}: loss={loss.item():.5f}")

    print(f"\nfirst loss: {losses[0]:.5f}  ->  last loss: {losses[-1]:.5f}")
    print("Look at the trend, not one fixed number: loss should fall sharply and")
    print("keep trending down, not flatten out near the starting value in the")
    print("first 20-30 epochs. If it's flat from the start, check: learning rate,")
    print("that gradients are actually nonzero, and that raw_folder/ref_folder")
    print("point at real, matching images -- not that it hit some exact number.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--restore_dir", type=str, required=True)
    p.add_argument("--raw_folder", type=str, default="raw")
    p.add_argument("--ref_folder", type=str, default="reference")
    p.add_argument("--n_samples", type=int, default=8)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--image_size", type=int, default=256)
    args = p.parse_args()
    overfit_restoration(args.restore_dir, n_samples=args.n_samples, epochs=args.epochs, lr=args.lr,
                        image_size=args.image_size, raw_folder=args.raw_folder, ref_folder=args.ref_folder)
