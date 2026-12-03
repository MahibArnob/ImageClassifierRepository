"""Imagenette data: class list, training transform, and the test set that is compressed once."""
import numpy as np
import torchvision.transforms as T
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from src.codec_utils import RandomCompress, compress, compute_psnr, compute_ssim

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

# The 10 Imagenette folders, in the sorted order that ImageFolder uses ...
IMAGENETTE_WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
                    "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]
# ... and the index of the same class among the 1000 ImageNet outputs.
IMAGENETTE_TO_IN1K = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]


def check_classes(folder, strict=True):
    """Stop early if the folder is not the Imagenette layout we expect."""
    if folder.classes != IMAGENETTE_WNIDS:
        if strict:
            raise SystemExit(f"Unexpected class folders: {folder.classes}")
        print(f"Warning: Custom classes found ({len(folder.classes)} classes)")


def train_transform(setup, codecs, color_jitter=False):
    """Random crop and flip. Optionally applies color jitter.
    The 'comp_aug' setup also compresses half of the images.
    """
    steps = [T.RandomResizedCrop(224), T.RandomHorizontalFlip()]
    if color_jitter:
        steps.append(T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05))
    if setup == "comp_aug":
        steps.append(RandomCompress(codecs, q_range=(10, 95), p=0.5))
    steps += [T.ToTensor(), T.Normalize(MEAN, STD)]
    return T.Compose(steps)


class CompressedSet(Dataset):
    """Images resized to 256, center-cropped to 224, compressed once, then normalized.

    codec="clean" means no compression.
    If return_metrics=True, returns (image_tensor, label, bpp, psnr, ssim).
    If return_metrics=False, returns (image_tensor, label, bpp).
    `indices` picks a subset of the folder (used for the holdout part of the training set).
    """

    def __init__(self, root, codec="clean", quality=0, indices=None, return_metrics=False, strict_classes=True):
        self.base = ImageFolder(root)  # no transform: we get PIL images
        check_classes(self.base, strict=strict_classes)
        self.indices = np.arange(len(self.base)) if indices is None else np.asarray(indices)
        self.codec, self.quality = codec, quality
        self.return_metrics = return_metrics
        self.pre = T.Compose([T.Resize(256), T.CenterCrop(224)])
        self.post = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        raw_img, label = self.base[int(self.indices[i])]
        clean_img = self.pre(raw_img)
        bpp = float("nan")
        psnr = float("nan")
        ssim = float("nan")

        if self.codec != "clean":
            comp_img, bpp = compress(clean_img, self.codec, self.quality)
            if self.return_metrics:
                psnr = compute_psnr(clean_img, comp_img)
                ssim = compute_ssim(clean_img, comp_img)
            out_img = comp_img
        else:
            out_img = clean_img
            if self.return_metrics:
                psnr = float("inf")
                ssim = 1.0

        if self.return_metrics:
            return self.post(out_img), label, bpp, psnr, ssim
        return self.post(out_img), label, bpp

    @property
    def labels(self):
        return np.array(self.base.targets)[self.indices]
