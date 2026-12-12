import os, time, argparse
import torch
from torch.utils.data import DataLoader

from network import AquaVisionNet
from losses import photometric_loss  # reused as-is for the supervised depth warm-start loss
from datasets import AtlantisDataset


def train_phase_a(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = AquaVisionNet(pretrained=True).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))

    ds = AtlantisDataset(
        args.atlantis_dir,
        image_size=args.image_size,
        img_folder=args.img_folder,
        depth_folder=args.depth_folder,
    )
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=True)

    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {args.resume} at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()

        for i, (img, depth_gt) in enumerate(loader):
            img, depth_gt = img.to(device), depth_gt.to(device)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                pred_disp, _ = model(img)  # restoration output unused this phase
                loss = photometric_loss(pred_disp, depth_gt, alpha=args.alpha)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            if i % 20 == 0:
                print(f"[Phase A] epoch {epoch} [{i}/{len(loader)}] loss={loss.item():.4f}")

        print(f"[Phase A] epoch {epoch} done | avg loss {epoch_loss/len(loader):.4f} | {time.time()-t0:.1f}s")

        os.makedirs(args.checkpoint_dir, exist_ok=True)
        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}
        torch.save(ckpt, os.path.join(args.checkpoint_dir, f"phaseA_epoch{epoch}.pt"))
        torch.save(ckpt, os.path.join(args.checkpoint_dir, "phaseA_latest.pt"))
        print(f"saved Phase A checkpoint for epoch {epoch}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--atlantis_dir", type=str, required=True)
    p.add_argument("--img_folder", type=str, default="Underwater")
    p.add_argument("--depth_folder", type=str, default="Depth")
    p.add_argument("--checkpoint_dir", type=str, default="/content/drive/MyDrive/AquaVision/checkpoints")
    p.add_argument("--resume", type=str, default="/content/drive/MyDrive/AquaVision/checkpoints/phaseA_latest.pt")
    p.add_argument("--image_size", type=int, default=256)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=8)   # brief warm-start, not full training
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--alpha", type=float, default=0.85)
    args = p.parse_args()
    train_phase_a(args)
