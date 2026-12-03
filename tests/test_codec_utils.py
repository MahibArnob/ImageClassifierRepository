import random
import unittest

import numpy as np
from PIL import Image

from src.codec_utils import RandomCompress, available_codecs, compress, compute_psnr, compute_ssim


def noisy_image(size=96, seed=0):
    """A smooth gradient plus noise, so compression has something to remove."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 255, size)
    base = np.add.outer(x, x)[:, :, None] / 2 * np.ones((1, 1, 3))
    return Image.fromarray(np.clip(base + rng.normal(0, 25, base.shape), 0, 255).astype(np.uint8))


class CompressTests(unittest.TestCase):
    def test_jpeg_is_always_available(self):
        self.assertIn("jpeg", available_codecs())

    def test_output_is_rgb_with_same_size(self):
        img = noisy_image()
        for codec in available_codecs():
            out, bpp = compress(img, codec, 50)
            self.assertEqual(out.mode, "RGB", codec)
            self.assertEqual(out.size, img.size, codec)
            self.assertGreater(bpp, 0, codec)

    def test_lower_quality_means_fewer_bits(self):
        img = noisy_image()
        for codec in available_codecs():
            bpps = [compress(img, codec, q)[1] for q in (95, 50, 10)]
            self.assertGreater(bpps[0], bpps[1], codec)
            self.assertGreater(bpps[1], bpps[2], codec)

    def test_low_quality_changes_pixels(self):
        img = noisy_image()
        out, _ = compress(img, "jpeg", 10)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_chroma_subsampling_costs_bits(self):
        img = noisy_image()
        self.assertGreater(compress(img, "jpeg444", 50)[1], compress(img, "jpeg", 50)[1])

    def test_degradations_blur_and_noise(self):
        img = noisy_image()
        blurred, bpp_b = compress(img, "blur", 10)
        noisy, bpp_n = compress(img, "noise", 10)
        self.assertEqual(blurred.size, img.size)
        self.assertEqual(noisy.size, img.size)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(blurred)))
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(noisy)))

    def test_psnr_and_ssim(self):
        img = noisy_image()
        # Identical image
        self.assertEqual(compute_psnr(img, img), float("inf"))
        self.assertAlmostEqual(compute_ssim(img, img), 1.0, places=4)

        # Compressed image has finite PSNR and SSIM < 1
        comp, _ = compress(img, "jpeg", 20)
        psnr = compute_psnr(img, comp)
        ssim = compute_ssim(img, comp)
        self.assertGreater(psnr, 15.0)
        self.assertLess(psnr, 50.0)
        self.assertGreater(ssim, 0.5)
        self.assertLess(ssim, 1.0)


class RandomCompressTests(unittest.TestCase):
    def test_p_zero_returns_the_same_image(self):
        img = noisy_image()
        self.assertIs(RandomCompress(["jpeg"], p=0.0)(img), img)

    def test_p_one_always_compresses(self):
        img = noisy_image()
        out = RandomCompress(["jpeg"], q_range=(10, 10), p=1.0)(img)
        self.assertIsNot(out, img)
        self.assertFalse(np.array_equal(np.asarray(img), np.asarray(out)))

    def test_about_half_are_compressed_at_p_half(self):
        random.seed(0)
        img = noisy_image(32)
        aug = RandomCompress(["jpeg"], q_range=(10, 10), p=0.5)
        changed = sum(aug(img) is not img for _ in range(400))
        self.assertTrue(150 < changed < 250, changed)


if __name__ == "__main__":
    unittest.main()
