"""Measure restoration quality on the held-out TEST split. Run once, at the end.

Reports PSNR/SSIM for (a) the raw input vs the reference (the "do nothing" baseline)
and (b) the model output vs the reference. Only the gap between them means anything.
"""
import os, csv, glob, argparse
import numpy as np, cv2, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from network import AquaVisionNet
from evaluate import restoration_metrics

def load_rgb(p, size):
    img = cv2.cvtColor(cv2.imread(p, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AquaVisionNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location=device)["model"]); model.eval()
    raws = sorted(glob.glob(os.path.join(a.restore_dir, a.raw_folder, "*")))
    refs = sorted(glob.glob(os.path.join(a.restore_dir, a.ref_folder, "*")))
    assert len(raws) == len(refs) > 0, "raw/reference counts differ or are zero"
    assert [os.path.basename(p) for p in raws] == [os.path.basename(p) for p in refs], "filenames differ"
    os.makedirs(a.out_dir, exist_ok=True)
    rows, keep = [], []
    with torch.no_grad():
        for rp, fp in zip(raws, refs):
            x, y = load_rgb(rp, a.image_size), load_rgb(fp, a.image_size)
            out = model(torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device))[1][0].permute(1, 2, 0).cpu().numpy()
            out = np.clip(out, 0, 1)
            b, m = restoration_metrics(x, y), restoration_metrics(out, y)
            rows.append([os.path.basename(rp), b["PSNR"], b["SSIM"], m["PSNR"], m["SSIM"]])
            if len(keep) < a.n_figs: keep.append((x, out, y))
    with open(os.path.join(a.out_dir, "restoration_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["file", "input_PSNR", "input_SSIM", "model_PSNR", "model_SSIM"]); w.writerows(rows)
    arr = np.array([r[1:] for r in rows], dtype=float)
    print(f"test images: {len(rows)} | image_size: {a.image_size}")
    print(f"INPUT  vs reference : PSNR {arr[:,0].mean():.2f} dB (+/-{arr[:,0].std():.2f}) | SSIM {arr[:,1].mean():.3f}")
    print(f"MODEL  vs reference : PSNR {arr[:,2].mean():.2f} dB (+/-{arr[:,2].std():.2f}) | SSIM {arr[:,3].mean():.3f}")
    print(f"images where model PSNR > input PSNR: {(arr[:,2] > arr[:,0]).sum()} of {len(rows)}")
    fig, ax = plt.subplots(len(keep), 3, figsize=(9, 3 * len(keep)))
    ax = np.atleast_2d(ax)
    for i, (x, o, y) in enumerate(keep):
        for j, (im, t) in enumerate(((x, "input"), (o, "restored"), (y, "reference"))):
            ax[i, j].imshow(im); ax[i, j].set_title(t); ax[i, j].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(a.out_dir, "restoration_examples.png"), dpi=120)
    print("saved:", a.out_dir)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--restore_dir", required=True)
    p.add_argument("--raw_folder", default="raw"); p.add_argument("--ref_folder", default="reference")
    p.add_argument("--out_dir", required=True); p.add_argument("--image_size", type=int, default=128)
    p.add_argument("--n_figs", type=int, default=6)
    main(p.parse_args())
