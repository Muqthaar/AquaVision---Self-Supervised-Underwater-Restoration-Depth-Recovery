"""Which image is the LEFT view?  (No training involved.)

The depth loss assumes left(x) = right(x - d) with d >= 0.  For each pair this script tries every
horizontal shift s from -S..+S pixels, compares LL(x) with NL(x - s) on brightness-normalised greyscale,
and reports the shift with the smallest error.
   median best shift  > 0  -> LL really is the left view   (use --left_folder LL --right_folder NL)
   median best shift  < 0  -> reversed                      (swap the two folder names everywhere)
   median best shift ~ 0   -> inconclusive: shifts are under 1 pixel at this size; try a larger --image_size
Works on any folder that has two sub-folders of matching filenames, e.g. one ULVStereo scene at full size.
"""
import argparse, numpy as np, torch
from torch.utils.data import Subset
from datasets import StereoDataset
from losses import warp_from_disparity

def gray_norm(x):                                   # (B,3,H,W) -> (B,1,H,W), zero mean / unit std per image
    g = x.mean(1, keepdim=True)
    return (g - g.mean((2, 3), keepdim=True)) / (g.std((2, 3), keepdim=True) + 1e-6)

@torch.no_grad()
def main(a):
    ds = StereoDataset(a.stereo_dir, image_size=a.image_size, left_folder=a.left_folder, right_folder=a.right_folder)
    idx = np.linspace(0, len(ds) - 1, min(a.n_samples, len(ds))).astype(int)
    S, W = a.max_shift, a.image_size
    best, n_total = [], 0
    for i in idx:
        L, R = ds[int(i)]
        L, R = gray_norm(L.unsqueeze(0)), gray_norm(R.unsqueeze(0))
        errs = []
        for s in range(-S, S + 1):
            disp = torch.full((1, 1, W, W), s / ((W - 1) * 0.3))      # constant signed shift of s pixels
            warped = warp_from_disparity(R, disp, max_disp=0.3)
            c = S + 2
            errs.append((L[..., c:-c, c:-c] - warped[..., c:-c, c:-c]).abs().mean().item())
        errs = np.array(errs); b = int(np.argmin(errs)) - S
        sure = errs.min() < 0.85 * np.median(errs)          # a clear dip, not just noise
        if sure: best.append(b)
        n_total = n_total + 1
        print(f"pair {int(i):5d}: best shift {b:+3d} px | error {errs.min():.3f} (typical {np.median(errs):.3f}) | {'clear match' if sure else 'no clear match'}")
    print(f"\nclear matches: {len(best)} of {n_total} pairs")
    if len(best) < max(3, n_total // 2):
        print("RESULT: inconclusive -- most pairs show no clear match (little overlap, too dark, or shift larger than --max_shift). Paste this output to me.")
        return
    med = float(np.median(best))
    print(f"median best shift over the clear matches: {med:+.1f} px")
    if med > 0.5:    print("RESULT: LL is the LEFT view (correct). Keep --left_folder LL --right_folder NL.")
    elif med < -0.5: print("RESULT: REVERSED. NL is the left view. Swap: --left_folder NL --right_folder LL, everywhere.")
    else:            print("RESULT: inconclusive (shifts under ~1 px at this size). Re-run on one full-size scene with --image_size 512.")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stereo_dir", required=True)
    p.add_argument("--left_folder", default="LL"); p.add_argument("--right_folder", default="NL")
    p.add_argument("--image_size", type=int, default=256); p.add_argument("--n_samples", type=int, default=20)
    p.add_argument("--max_shift", type=int, default=16)
    main(p.parse_args())
