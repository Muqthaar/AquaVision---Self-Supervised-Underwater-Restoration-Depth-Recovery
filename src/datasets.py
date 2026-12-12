import os, glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def load_and_resize(path, size):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


class StereoDataset(Dataset):
    """Expects left/ and right/ subfolders with matching filenames. Adapt
    folder names to whatever the actual downloaded dataset uses."""
    def __init__(self, root_dir, image_size=256, left_folder="left", right_folder="right"):
        self.left_paths = sorted(glob.glob(os.path.join(root_dir, left_folder, "*")))
        self.right_paths = sorted(glob.glob(os.path.join(root_dir, right_folder, "*")))
        assert len(self.left_paths) == len(self.right_paths) and len(self.left_paths) > 0, \
            f"Found {len(self.left_paths)} left / {len(self.right_paths)} right images in {root_dir} -- check folder names"
        self.image_size = image_size

    def __len__(self):
        return len(self.left_paths)

    def __getitem__(self, idx):
        left = load_and_resize(self.left_paths[idx], self.image_size)
        right = load_and_resize(self.right_paths[idx], self.image_size)
        # If you add horizontal-flip augmentation later, you MUST swap
        # left<->right AND keep stereo geometry consistent -- flipping only
        # one image silently breaks the self-supervised loss.
        return torch.from_numpy(left).permute(2, 0, 1), torch.from_numpy(right).permute(2, 0, 1)


class RestorationPairDataset(Dataset):
    """Expects raw/ (degraded) and reference/ (clean) subfolders with
    matching filenames -- UIEB's and EUVP's paired-data layout."""
    def __init__(self, root_dir, image_size=256, raw_folder="raw", ref_folder="reference"):
        self.raw_paths = sorted(glob.glob(os.path.join(root_dir, raw_folder, "*")))
        self.ref_paths = sorted(glob.glob(os.path.join(root_dir, ref_folder, "*")))
        assert len(self.raw_paths) == len(self.ref_paths) and len(self.raw_paths) > 0, \
            f"Found {len(self.raw_paths)} raw / {len(self.ref_paths)} reference images in {root_dir} -- check folder names"
        self.image_size = image_size

    def __len__(self):
        return len(self.raw_paths)

    def __getitem__(self, idx):
        degraded = load_and_resize(self.raw_paths[idx], self.image_size)
        reference = load_and_resize(self.ref_paths[idx], self.image_size)
        return torch.from_numpy(degraded).permute(2, 0, 1), torch.from_numpy(reference).permute(2, 0, 1)


class AtlantisDataset(Dataset):
    """Atlantis (Zhang et al., CVPR 2024): synthetic underwater images with
    depth derived from real terrestrial depth maps -- RELATIVE depth (their
    pipeline predicts it with MiDaS, then 8-bit-grayscale-encodes it as a
    ControlNet conditioning signal), NOT metric depth in meters. That is
    fine for our purposes: Phase A only needs to place the depth head in a
    sensible basin before Phase B's real, calibrated self-supervision takes
    over (see the debugging findings) -- it doesn't need to be metrically
    correct.

    Released via Kaggle (https://www.kaggle.com/datasets/zkawfanx/atlantis),
    not GitHub directly. The GitHub README documents the recipe for
    BUILDING your own {Underwater, Depth, Text} triplets to train their
    ControlNet -- that is a different folder layout than the released
    archive necessarily has. Treat img_folder/depth_folder below as
    starting guesses (matching the README's own "Underwater" / "Depth"
    naming): after unzipping the real download, run
        ls <root_dir>
    and pass whatever the two matching-image-count folders are actually
    called. The assertion below will tell you clearly if the guess is
    wrong rather than failing silently.
    """
    def __init__(self, root_dir, image_size=256, img_folder="Underwater", depth_folder="Depth"):
        self.img_paths = sorted(glob.glob(os.path.join(root_dir, img_folder, "*")))
        self.depth_paths = sorted(glob.glob(os.path.join(root_dir, depth_folder, "*")))
        assert len(self.img_paths) == len(self.depth_paths) and len(self.img_paths) > 0, \
            f"Found {len(self.img_paths)} images / {len(self.depth_paths)} depth maps in {root_dir} " \
            f"-- check img_folder/depth_folder against what you see after unzipping the Kaggle download"
        self.image_size = image_size

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = load_and_resize(self.img_paths[idx], self.image_size)

        # Depth is read with IMREAD_UNCHANGED (not load_and_resize, which
        # assumes a 3-channel /255 image) so this works whether the actual
        # files turn out to be 8-bit or 16-bit grayscale.
        depth_raw = cv2.imread(self.depth_paths[idx], cv2.IMREAD_UNCHANGED)
        if depth_raw is None:
            raise FileNotFoundError(f"Could not read depth file: {self.depth_paths[idx]}")
        if depth_raw.ndim == 3:
            depth_raw = cv2.cvtColor(depth_raw, cv2.COLOR_BGR2GRAY)
        depth_raw = cv2.resize(depth_raw, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        depth_raw = depth_raw.astype(np.float32)

        # Per-image min-max normalize to [0,1]. Deliberate choice, not a
        # shortcut: since this is relative depth to begin with, and our
        # depth head's Sigmoid output is also a relative [0,1] disparity,
        # matching scales this way is more honest than pretending either
        # side has absolute units.
        d_min, d_max = float(depth_raw.min()), float(depth_raw.max())
        depth_norm = (depth_raw - d_min) / (d_max - d_min + 1e-8)

        return (
            torch.from_numpy(img).permute(2, 0, 1),
            torch.from_numpy(depth_norm).unsqueeze(0),
        )
