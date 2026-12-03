"""Compress an image, decode it again, and report the file size in bits per pixel (bpp).

Pillow does the encoding. Everything here works on PIL images, so it needs no torch.
"""
import io
import math
import random

import numpy as np
from PIL import Image, ImageFilter

# Condition name -> (Pillow format, extra save options).
# "jpeg" uses Pillow's default chroma subsampling (4:2:0).
# "jpeg444" keeps full color detail (4:4:4). It only exists for the chroma subsampling test.
CODECS = {
    "jpeg": ("JPEG", {}),
    "jpeg444": ("JPEG", {"subsampling": 0}),
    "webp": ("WEBP", {}),
    "avif": ("AVIF", {}),
}

# The formats used to compress training images in the "comp_aug" setup.
TRAIN_CODECS = ("jpeg", "webp", "avif")

# Non-compression degradation baselines
DEGRADATIONS = ("blur", "noise")


def compress(img, codec, quality):
    """Encode `img` with `codec` at `quality` (0-100), decode it, and return (RGB image, bpp).

    Also supports non-compression degradation baselines:
    - 'blur': Gaussian blur, where lower quality means stronger blur.
    - 'noise': Gaussian noise, where lower quality means stronger noise.
    """
    img = img.convert("RGB")
    q = float(quality)

    if codec == "blur":
        # quality 5 -> radius 6.0, quality 95 -> radius 0.3
        radius = max(0.1, (100.0 - q) / 15.0)
        blurred = img.filter(ImageFilter.GaussianBlur(radius=radius))
        # Pseudo-bpp proxy based on spatial frequency retention
        pseudo_bpp = max(0.1, q / 30.0)
        return blurred, pseudo_bpp

    if codec == "noise":
        # quality 5 -> std 50, quality 95 -> std 2
        std = max(1.0, (100.0 - q) * 0.5)
        arr = np.array(img).astype(np.float32)
        rng = np.random.default_rng(int(q * 100))
        noisy = np.clip(arr + rng.normal(0, std, arr.shape), 0, 255).astype(np.uint8)
        pseudo_bpp = max(0.1, q / 30.0)
        return Image.fromarray(noisy), pseudo_bpp

    # Standard image compression codecs
    if codec in CODECS:
        fmt, extra = CODECS[codec]
    elif codec.upper() in Image.SAVE:
        fmt, extra = codec.upper(), {}
    else:
        fmt, extra = codec, {}

    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=int(quality), **extra)
    n_bytes = buf.tell()
    buf.seek(0)
    decoded = Image.open(buf)
    decoded.load()  # decode now, while the buffer still exists
    return decoded.convert("RGB"), 8.0 * n_bytes / (img.width * img.height)


def compute_psnr(img1, img2):
    """Peak Signal-to-Noise Ratio (PSNR) in dB between two PIL Images or numpy arrays."""
    a = np.asarray(img1).astype(np.float64)
    b = np.asarray(img2).astype(np.float64)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(20.0 * math.log10(255.0 / math.sqrt(mse)))


def compute_ssim(img1, img2):
    """Mean Structural Similarity Index (SSIM) between two PIL Images or numpy arrays."""
    a = np.asarray(img1).astype(np.float64)
    b = np.asarray(img2).astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = a.mean(axis=(0, 1))
    mu_b = b.mean(axis=(0, 1))
    sigma_a_sq = ((a - mu_a) ** 2).mean(axis=(0, 1))
    sigma_b_sq = ((b - mu_b) ** 2).mean(axis=(0, 1))
    sigma_ab = ((a - mu_a) * (b - mu_b)).mean(axis=(0, 1))
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_per_ch = num / den
    return float(np.mean(ssim_per_ch))


def available_codecs(names=None):
    """Return the names from `names` (default: all) that this Pillow build can write.

    AVIF needs a recent Pillow (12.x has it built in). If it is missing, it is left out.
    Also tests for JPEG-XL ('jxl') if present.
    """
    probe = Image.new("RGB", (32, 32), (120, 60, 200))
    candidates = list(CODECS.keys())
    # Try JPEG-XL if supported
    try:
        buf = io.BytesIO()
        probe.save(buf, format="JXL", quality=50)
        if "jxl" not in candidates:
            candidates.append("jxl")
            CODECS["jxl"] = ("JXL", {})
    except Exception:
        pass

    target_names = names if names is not None else candidates
    ok = []
    for name in target_names:
        if name in DEGRADATIONS:
            ok.append(name)
            continue
        try:
            compress(probe, name, 50)
            ok.append(name)
        except Exception:
            pass
    return ok


class RandomCompress:
    """Training augmentation: with probability p, compress with a random format and quality."""

    def __init__(self, codecs, q_range=(10, 95), p=0.5):
        self.codecs = tuple(codecs)
        self.q_range = q_range
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            img, _ = compress(img, random.choice(self.codecs), random.randint(*self.q_range))
        return img
