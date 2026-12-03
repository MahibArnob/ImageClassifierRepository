"""Score every saved model (plus the no-training baseline A) on every compressed version of the test set.

    python -m src.score --data data/imagenette2-320

Each test image is compressed ONCE per condition and then shown to all models. That is much cheaper
than compressing it again for every model, and it guarantees every model sees the same pixels.

Output, in --results (default "results"):
    models.json              one entry per model (setup, learning rate, seed, holdout score)
    scores/<codec>_<q>.npz   the predicted class, probabilities, bpp, psnr, ssim for every test image
                             ("clean_0" is the uncompressed test set)
A condition that is already scored is skipped, so a stopped session can simply be restarted.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.codec_utils import available_codecs
from src.data import CompressedSet
from src.models import build


def load_models(ckpt_dir, pretrained=True, arch=None, optimizer=None):
    """Load baseline A for each architecture found (or requested), then checkpoints found in ckpt_dir."""
    models, metas = [], []
    ckpts = sorted(Path(ckpt_dir).glob("*.pt"))
    archs_found = set()
    loaded_ckpts = []

    for path in ckpts:
        ck = torch.load(path, map_location="cpu")
        m_arch = ck.get("arch", "resnet18")
        m_opt = ck.get("meta", {}).get("optimizer", "sgd")
        if arch is not None and m_arch != arch:
            continue
        if optimizer is not None and m_opt != optimizer:
            continue
        archs_found.add(m_arch)
        loaded_ckpts.append((path, ck, m_arch))

    # If an arch was requested explicitly, ensure it is in archs_found
    if arch is not None:
        archs_found.add(arch)
    elif not archs_found:
        archs_found.add("resnet18")

    # Add zeroshot baseline for each architecture
    for a in sorted(archs_found):
        zs_name = "zeroshot" if len(archs_found) == 1 else f"zeroshot_{a}"
        models.append(build(a, "zeroshot", pretrained=pretrained))
        metas.append({
            "name": zs_name, "arch": a, "setup": "zeroshot",
            "lr": None, "seed": None, "hold_score": None
        })

    # Add all trained checkpoints
    for path, ck, a in loaded_ckpts:
        model = build(a, ck["setup"], pretrained=False)
        model.load_state_dict(ck["state_dict"])
        models.append(model)
        metas.append(ck["meta"])

    return models, metas


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/imagenette2-320", help="folder that contains train/ and val/")
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--results", default="results")
    ap.add_argument("--codecs", nargs="+", default=["jpeg", "webp", "avif", "jpeg444"],
                    help="jpeg444 is for chroma subsampling; blur/noise for degradation baselines")
    ap.add_argument("--qualities", nargs="+", type=int, default=[95, 75, 50, 30, 20, 10, 5])
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--arch", default=None, choices=["resnet18", "mobilenet_v2", "vit_b_16"],
                    help="only score models for this architecture (default: all checkpoints found)")
    ap.add_argument("--optimizer", default=None, choices=["sgd", "adamw"],
                    help="only score models trained with this optimizer (default: all checkpoints found)")
    ap.add_argument("--limit", type=int, default=None, help="use only this many test images (smoke tests)")
    ap.add_argument("--no-pretrained", action="store_true", help="only for smoke tests")
    ap.add_argument("--force", action="store_true", help="score again even if a condition is done")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codecs = available_codecs(args.codecs)
    if set(codecs) != set(args.codecs):
        print(f"WARNING: these formats cannot be written here and are skipped: "
              f"{sorted(set(args.codecs) - set(codecs))}")

    models, metas = load_models(args.ckpt_dir, pretrained=not args.no_pretrained, arch=args.arch, optimizer=args.optimizer)
    names = [m["name"] for m in metas]
    for model in models:
        model.to(device).eval()
    print(f"{len(models)} models on {device}")

    results = Path(args.results)
    (results / "scores").mkdir(parents=True, exist_ok=True)
    (results / "models.json").write_text(json.dumps(metas, indent=2))

    test_root = f"{args.data}/val"
    indices = None
    if args.limit is not None:
        n_all = len(CompressedSet(test_root).base)
        indices = np.sort(np.random.default_rng(0).permutation(n_all)[: args.limit])

    conditions = [("clean", 0)] + [(c, q) for c in codecs for q in args.qualities]
    for codec, q in conditions:
        path = results / "scores" / f"{codec}_{q}.npz"
        if path.exists() and not args.force:
            with np.load(path) as old:
                done_with = [str(n) for n in old["models"]]
                has_probs = "probs" in old
            if done_with == names and has_probs:
                continue  # done already with exact models and probabilities

        start = time.time()
        dataset = CompressedSet(test_root, codec, q, indices, return_metrics=True)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        preds = [[] for _ in models]
        probs = [[] for _ in models]
        bpps = []
        psnrs = []
        ssims = []

        for x, _, bpp, psnr, ssim in loader:
            x = x.to(device)
            for k, model in enumerate(models):
                logits = model(x)
                preds[k].append(logits.argmax(1).cpu().numpy().astype(np.int16))
                prob = F.softmax(logits, dim=1).cpu().numpy().astype(np.float16)
                probs[k].append(prob)
            bpps.append(bpp.numpy())
            psnrs.append(psnr.numpy())
            ssims.append(ssim.numpy())

        np.savez_compressed(
            path,
            models=np.array(names),
            labels=dataset.labels,
            bpp=np.concatenate(bpps),
            psnr=np.concatenate(psnrs),
            ssim=np.concatenate(ssims),
            preds=np.stack([np.concatenate(p) for p in preds]),  # shape (models, test images)
            probs=np.stack([np.concatenate(pr) for pr in probs]),  # shape (models, test images, 10)
        )
        print(f"{codec}_{q}: done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
