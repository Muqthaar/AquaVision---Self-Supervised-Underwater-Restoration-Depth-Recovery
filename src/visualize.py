"""Save a grid: input | predicted disparity | restored image, for any folder of images (test split, DRUVA frames...).
Disparity is shown NORMALISED per image -- it is a relative map, not distance in metres."""
import os, glob, argparse, numpy as np, cv2, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from network import AquaVisionNet

def load_model(ckpt, device):
    m = AquaVisionNet(pretrained=False).to(device)
    m.load_state_dict(torch.load(ckpt, map_location=device)["model"]); m.eval()
    return m

@torch.no_grad()
def predict(model, rgb_float, device):
    x = torch.from_numpy(rgb_float).permute(2, 0, 1).unsqueeze(0).to(device)
    disp, restored = model(x)
    d = disp[0, 0].cpu().numpy(); d = (d - d.min()) / (d.max() - d.min() + 1e-8)
    return d, np.clip(restored[0].permute(1, 2, 0).cpu().numpy(), 0, 1)

def main(a):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(a.ckpt, device)
    files = sorted(p for p in glob.glob(os.path.join(a.images_dir, "*")) if p.lower().endswith((".png", ".jpg", ".jpeg")))
    assert files, f"no images in {a.images_dir}"
    files = [files[i] for i in np.linspace(0, len(files) - 1, min(a.n, len(files))).astype(int)]
    fig, ax = plt.subplots(len(files), 3, figsize=(9, 3 * len(files))); ax = np.atleast_2d(ax)
    for r, p in enumerate(files):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (a.image_size, a.image_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        d, rest = predict(model, img, device)
        for c, (im, t, cm) in enumerate(((img, "input", None), (d, "disparity (relative)", "magma"), (rest, "restored", None))):
            ax[r, c].imshow(im, cmap=cm); ax[r, c].set_title(t); ax[r, c].axis("off")
    plt.tight_layout(); os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    plt.savefig(a.out, dpi=120); print("saved", a.out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True); p.add_argument("--images_dir", required=True)
    p.add_argument("--out", required=True); p.add_argument("--n", type=int, default=6)
    p.add_argument("--image_size", type=int, default=128)
    main(p.parse_args())
