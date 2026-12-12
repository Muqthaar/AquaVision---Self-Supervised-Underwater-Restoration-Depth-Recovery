"""AquaVision training (corrected version of Build Guide v2 train.py).

What changed from v2, and why:
  * folder names are arguments (ULVStereo uses LL/NL, not left/right)
  * --mode restore | depth | both   (restoration-only works without stereo data)
  * drop_last=False and an explicit "zero batches" error (v2 could silently train on nothing)
  * --init_weights loads ONLY the weights (Phase A -> Phase B); --resume continues an interrupted run
  * validation after every epoch, best checkpoint kept, one CSV log per run
  * mixed precision is OFF unless you pass --amp (fewer ways to get NaNs)
"""
import os, csv, time, argparse
import torch
from torch.utils.data import DataLoader

from network import AquaVisionNet
from losses import warp_from_disparity, photometric_loss, disp_smoothness_loss, restoration_loss
from datasets import StereoDataset, RestorationPairDataset


def depth_step(model, left, right, max_disp):
    disp_l, _ = model(left)
    recon_left = warp_from_disparity(right, disp_l, max_disp=max_disp)
    return photometric_loss(recon_left, left) + 0.001 * disp_smoothness_loss(disp_l, left)


def restore_step(model, degraded, reference):
    _, restored = model(degraded)
    return restoration_loss(restored, reference)


def make_loader(ds, args, shuffle):
    return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                      num_workers=args.num_workers, drop_last=False)


@torch.no_grad()
def validate(model, args, device, stereo_val, restore_val):
    model.eval()
    d_sum = r_sum = 0.0
    d_n = r_n = 0
    if stereo_val is not None:
        for left, right in stereo_val:
            left, right = left.to(device), right.to(device)
            d_sum += depth_step(model, left, right, args.max_disp).item() * left.size(0); d_n += left.size(0)
    if restore_val is not None:
        for deg, ref in restore_val:
            deg, ref = deg.to(device), ref.to(device)
            r_sum += restore_step(model, deg, ref).item() * deg.size(0); r_n += deg.size(0)
    d = d_sum / d_n if d_n else None
    r = r_sum / r_n if r_n else None
    total = (args.w_depth * d if d is not None else 0.0) + (args.w_restore * r if r is not None else 0.0)
    return d, r, total


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | mode={args.mode} | image_size={args.image_size} | batch_size={args.batch_size}")
    use_depth = args.mode in ("depth", "both")
    use_restore = args.mode in ("restore", "both")

    model = AquaVisionNet(pretrained=not args.no_pretrained).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    stereo_loader = restore_loader = stereo_val = restore_val = None
    if use_depth:
        ds = StereoDataset(args.stereo_dir, image_size=args.image_size,
                           left_folder=args.left_folder, right_folder=args.right_folder)
        stereo_loader = make_loader(ds, args, True)
        print(f"stereo train pairs: {len(ds)}")
        if args.stereo_val_dir:
            stereo_val = make_loader(StereoDataset(args.stereo_val_dir, image_size=args.image_size,
                                     left_folder=args.left_folder, right_folder=args.right_folder), args, False)
    if use_restore:
        ds = RestorationPairDataset(args.restore_dir, image_size=args.image_size,
                                    raw_folder=args.raw_folder, ref_folder=args.ref_folder)
        restore_loader = make_loader(ds, args, True)
        print(f"restoration train pairs: {len(ds)}")
        if args.restore_val_dir:
            restore_val = make_loader(RestorationPairDataset(args.restore_val_dir, image_size=args.image_size,
                                      raw_folder=args.raw_folder, ref_folder=args.ref_folder), args, False)

    loaders = [l for l in (stereo_loader, restore_loader) if l is not None]
    n_batches = min(len(l) for l in loaders)
    if n_batches == 0:
        raise RuntimeError("Zero batches per epoch -- the dataset is empty. Check the folders.")

    os.makedirs(args.checkpoint_dir, exist_ok=True)
    latest_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_latest.pt")
    best_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_best.pt")
    log_path = os.path.join(args.checkpoint_dir, f"{args.run_name}_log.csv")

    start_epoch, best_val = 0, float("inf")
    if args.init_weights:
        ck = torch.load(args.init_weights, map_location=device)
        model.load_state_dict(ck["model"])
        print(f"Loaded weights only from {args.init_weights} (fresh optimizer, epoch 0)")
    if args.resume and os.path.exists(latest_path):
        ck = torch.load(latest_path, map_location=device)
        model.load_state_dict(ck["model"]); optimizer.load_state_dict(ck["optimizer"])
        start_epoch = ck["epoch"] + 1; best_val = ck.get("best_val", float("inf"))
        print(f"Resumed {latest_path} at epoch {start_epoch}")
    if start_epoch >= args.epochs:
        print("Nothing to do: already trained for", args.epochs, "epochs."); return

    new_log = not os.path.exists(log_path) or start_epoch == 0
    log_f = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_f)
    if new_log:
        log.writerow(["epoch", "train_loss", "train_depth", "train_restore", "val_depth", "val_restore", "val_total", "seconds"])

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0 = time.time()
        tot = dsum = rsum = 0.0
        done = 0
        its = [iter(l) for l in loaders]
        for i in range(n_batches):
            batch = []
            for k, l in enumerate(loaders):
                try:
                    batch.append(next(its[k]))
                except StopIteration:
                    its[k] = iter(l); batch.append(next(its[k]))
            bi = 0
            d_loss = r_loss = torch.zeros((), device=device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = torch.zeros((), device=device)
                if use_depth:
                    left, right = (t.to(device) for t in batch[bi]); bi += 1
                    d_loss = depth_step(model, left, right, args.max_disp); loss = loss + args.w_depth * d_loss
                if use_restore:
                    deg, ref = (t.to(device) for t in batch[bi])
                    r_loss = restore_step(model, deg, ref); loss = loss + args.w_restore * r_loss
            if not torch.isfinite(loss):
                print(f"WARNING: non-finite loss at epoch {epoch} batch {i}; batch skipped"); continue
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            tot += loss.item(); dsum += d_loss.detach().item(); rsum += r_loss.detach().item(); done += 1
            if i % 20 == 0:
                print(f"epoch {epoch} [{i}/{n_batches}] loss={loss.item():.4f} depth={d_loss.detach().item():.4f} restore={r_loss.detach().item():.4f}")
        if done == 0:
            raise RuntimeError("Every batch had a non-finite loss -- stop and debug (see Stage 3).")

        vd, vr, vt = validate(model, args, device, stereo_val, restore_val) if (stereo_val or restore_val) else (None, None, None)
        secs = time.time() - t0
        print(f"epoch {epoch} done | train {tot/done:.4f} | val_total {vt if vt is None else round(vt,4)} | {secs:.1f}s")
        log.writerow([epoch, round(tot/done, 5), round(dsum/done, 5), round(rsum/done, 5),
                      "" if vd is None else round(vd, 5), "" if vr is None else round(vr, 5),
                      "" if vt is None else round(vt, 5), round(secs, 1)]); log_f.flush()

        score = vt if vt is not None else tot / done
        if score < best_val:
            best_val = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": score}, best_path)
            print(f"  new best ({score:.4f}) -> {best_path}")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "epoch": epoch, "best_val": best_val}, latest_path)
    log_f.close()
    print("Finished. Latest:", latest_path, "| Best:", best_path, "| Log:", log_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["restore", "depth", "both"], default="restore")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--stereo_dir"); p.add_argument("--stereo_val_dir")
    p.add_argument("--left_folder", default="LL"); p.add_argument("--right_folder", default="NL")
    p.add_argument("--restore_dir"); p.add_argument("--restore_val_dir")
    p.add_argument("--raw_folder", default="raw"); p.add_argument("--ref_folder", default="reference")
    p.add_argument("--checkpoint_dir", default="/content/drive/MyDrive/AquaVision/checkpoints")
    p.add_argument("--init_weights", default=None, help="weights-only start, e.g. Phase A checkpoint")
    p.add_argument("--resume", action="store_true", help="continue <run_name>_latest.pt")
    p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--max_disp", type=float, default=0.3)
    p.add_argument("--w_depth", type=float, default=1.0); p.add_argument("--w_restore", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--amp", action="store_true"); p.add_argument("--no_pretrained", action="store_true")
    a = p.parse_args()
    if a.mode in ("depth", "both") and not a.stereo_dir: p.error("--stereo_dir is required for mode depth/both")
    if a.mode in ("restore", "both") and not a.restore_dir: p.error("--restore_dir is required for mode restore/both")
    train(a)
