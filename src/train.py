"""Fine-tune ONE model: one (setup, learning rate, seed). Saves a checkpoint with its holdout score.

    python -m src.train --data data/imagenette2-320 --setup clean --lr 0.01 --seed 0
    python -m src.train --data data/imagenette2-320 --setup comp_aug --lr 0.01 --seed 0

"clean" is baseline B (the control). "comp_aug" is the method. They share every setting except
the training transform. The baseline A (no training) needs no run: score.py builds it.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import PIL
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from src.codec_utils import TRAIN_CODECS, available_codecs
from src.data import CompressedSet, check_classes, train_transform
from src.models import build
from src.splits import holdout_split


def set_seed(seed, deterministic=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@torch.no_grad()
def accuracy(model, dataset, device, workers, batch_size=128):
    model.eval()
    correct = 0
    for x, y, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers):
        correct += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
    return correct / len(dataset)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder that contains train/ and val/")
    ap.add_argument("--setup", required=True, choices=["clean", "comp_aug"])
    ap.add_argument("--arch", default="resnet18", choices=["resnet18", "mobilenet_v2", "vit_b_16"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--optimizer", default="sgd", choices=["sgd", "adamw"], help="optimizer to use")
    ap.add_argument("--weight-decay", type=float, default=None, help="weight decay (default 1e-4 for sgd, 1e-2 for adamw)")
    ap.add_argument("--warmup-epochs", type=int, default=0, help="linear warmup epochs before cosine decay")
    ap.add_argument("--deterministic", action="store_true", help="enable deterministic cuDNN algorithms")
    ap.add_argument("--color-jitter", action="store_true", help="apply ColorJitter data augmentation")
    ap.add_argument("--codecs", nargs="+", default=list(TRAIN_CODECS),
                    help="formats used by comp_aug (drop avif here if it is too slow)")
    ap.add_argument("--ckpt-dir", default="ckpt")
    ap.add_argument("--no-pretrained", action="store_true", help="only for smoke tests")
    ap.add_argument("--force", action="store_true", help="retrain even if the checkpoint exists")
    args = ap.parse_args(argv)

    opt_suffix = f"_{args.optimizer}" if args.optimizer != "sgd" else ""
    name = f"{args.arch}_{args.setup}{opt_suffix}_lr{args.lr:g}_s{args.seed}"
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{name}.pt"
    if ckpt_path.exists() and not args.force:
        print(f"{name}: already trained, skipping (use --force to redo)")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    codecs = available_codecs(args.codecs)
    if set(codecs) != set(args.codecs):
        print(f"WARNING: these formats cannot be written here and are left out: "
              f"{sorted(set(args.codecs) - set(codecs))}")
    print(f"{name} | device {device} | training formats {codecs if args.setup == 'comp_aug' else 'none'}")

    set_seed(args.seed, deterministic=args.deterministic)
    train_root = f"{args.data}/train"
    folder = ImageFolder(train_root, transform=train_transform(args.setup, codecs, color_jitter=args.color_jitter))
    check_classes(folder)
    fit_idx, hold_idx = holdout_split(len(folder))  # fixed split, same for every run
    loader = DataLoader(
        Subset(folder, fit_idx), batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.workers, pin_memory=(device == "cuda"),
        generator=torch.Generator().manual_seed(args.seed),
    )

    model = build(args.arch, args.setup, pretrained=not args.no_pretrained).to(device)

    # Optimizer configuration
    default_wd = 1e-2 if args.optimizer == "adamw" else 1e-4
    wd = args.weight_decay if args.weight_decay is not None else default_wd
    if args.optimizer == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=wd)

    # Scheduler with optional linear warmup
    total_steps = args.epochs * len(loader)
    warmup_steps = min(args.warmup_epochs * len(loader), total_steps // 2)
    if warmup_steps > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(opt, start_factor=0.01, total_iters=warmup_steps)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warmup_steps))
        sched = torch.optim.lr_scheduler.SequentialLR(opt, [warmup, cosine], milestones=[warmup_steps])
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

    start = time.time()
    epoch_losses = []
    for epoch in range(args.epochs):
        model.train()
        total_loss, seen = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total_loss += loss.item() * len(y)
            seen += len(y)
        epoch_loss = total_loss / seen
        epoch_losses.append(round(float(epoch_loss), 4))
        print(f"  epoch {epoch + 1}/{args.epochs}  mean training loss {epoch_loss:.4f}")
    train_seconds = time.time() - start

    # The holdout score picks the learning rate later (never the test set).
    # Rule, same for both setups: the average of clean accuracy and JPEG quality 20 accuracy.
    hold_clean = accuracy(model, CompressedSet(train_root, "clean", 0, hold_idx), device, args.workers)
    hold_jpeg20 = accuracy(model, CompressedSet(train_root, "jpeg", 20, hold_idx), device, args.workers)
    hold_score = (hold_clean + hold_jpeg20) / 2
    print(f"  holdout accuracy: clean {hold_clean:.4f}, jpeg q20 {hold_jpeg20:.4f}, score {hold_score:.4f}")

    meta = {
        "name": name, "arch": args.arch, "setup": args.setup, "lr": args.lr, "seed": args.seed,
        "epochs": args.epochs, "batch_size": args.batch_size, "optimizer": args.optimizer,
        "weight_decay": wd, "warmup_epochs": args.warmup_epochs, "deterministic": args.deterministic,
        "color_jitter": args.color_jitter, "epoch_losses": epoch_losses,
        "n_fit": int(len(fit_idx)), "n_hold": int(len(hold_idx)),
        "hold_clean": hold_clean, "hold_jpeg20": hold_jpeg20,
        "hold_score": hold_score, "train_seconds": round(train_seconds, 1),
        "train_formats": codecs if args.setup == "comp_aug" else [],
        # str(): torch.__version__ is a special string type that newer torch refuses to load back.
        "torch": str(torch.__version__), "pillow": str(PIL.__version__),
    }
    state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save({"arch": args.arch, "setup": args.setup, "meta": meta, "state_dict": state}, ckpt_path)
    (ckpt_dir / f"{name}.json").write_text(json.dumps(meta, indent=2))
    print(f"  saved {ckpt_path}  ({train_seconds / 60:.1f} min of training)")


if __name__ == "__main__":
    main()
