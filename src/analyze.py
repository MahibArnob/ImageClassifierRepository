"""Turn the saved predictions into tables (CSV) and figures (PNG). Needs numpy and matplotlib, not torch.

    python -m src.analyze

How the three setups are compared:
  * A  = "zeroshot": the pretrained model, no training.
  * B  = "clean": fine-tuned on clean images (the control).
  * Method = "comp_aug": fine-tuned with compression.
For B and the method, the learning rate is chosen on the HOLDOUT part of the training set, with one
rule for both (see train.py). Then the three seeds of the chosen learning rate are used.

Uncertainty:
  * Bootstrap: the test images are re-sampled n_boot times (same resamples for every model).
  * Seeds: the accuracy shown is the mean over seeds. The spread over seeds is in the CSV.
  * Paired difference (method - B): both models are scored on the same images.
  * Statistical tests: Cohen's d effect size, McNemar's test chi-squared and p-value.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402

from src.stats import accuracy_ci, boot_indices, cohens_d, mcnemar_test, paired_diff_ci, per_class_mean  # noqa: E402

CLASS_NAMES = ["tench", "English springer", "cassette player", "chain saw", "church",
               "French horn", "garbage truck", "gas pump", "golf ball", "parachute"]
SETUPS = ["zeroshot", "clean", "comp_aug"]
LABELS = {"zeroshot": "A: no training", "clean": "B: clean fine-tune", "comp_aug": "Method: compression fine-tune"}
CODEC_TITLES = {"jpeg": "JPEG", "webp": "WebP", "avif": "AVIF", "jpeg444": "JPEG 4:4:4", "blur": "Gaussian Blur", "noise": "Gaussian Noise"}

# Colors, line styles and markers differ, so the figures also work in grayscale.
INK, INK_SOFT, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
STYLE = {
    "zeroshot": dict(color="#2a78d6", linestyle=":", marker="s"),
    "clean": dict(color="#eb6834", linestyle="--", marker="o"),
    "comp_aug": dict(color="#1baf7a", linestyle="-", marker="^"),
}


# ----------------------------------------------------------------------------- loading
def load_scores(scores_dir):
    """Read every scores/<codec>_<q>.npz. Returns {(codec, q): dict}."""
    conds = {}
    for path in sorted(Path(scores_dir).glob("*.npz")):
        codec, q = path.stem.rsplit("_", 1)
        with np.load(path) as z:
            data = {
                "models": [str(m) for m in z["models"]],
                "labels": z["labels"],
                "bpp": z["bpp"],
                "preds": z["preds"],
            }
            if "psnr" in z:
                data["psnr"] = z["psnr"]
            if "ssim" in z:
                data["ssim"] = z["ssim"]
            if "probs" in z:
                data["probs"] = z["probs"]
            conds[(codec, int(q))] = data
    return conds


def choose_lrs(models, arch=None):
    """For B and the method: the learning rate with the best mean holdout score over seeds."""
    chosen, rows = {}, []
    for setup in ("clean", "comp_aug"):
        by_lr = defaultdict(list)
        for m in models:
            m_arch = m.get("arch") or ("mobilenet_v2" if "mobilenet_v2" in m.get("name", "") else "resnet18")
            if arch is not None and m_arch != arch:
                continue
            if m.get("setup") == setup and m.get("hold_score") is not None:
                by_lr[m["lr"]].append(m["hold_score"])
        if not by_lr:
            continue
        best = max(sorted(by_lr), key=lambda lr: np.mean(by_lr[lr]))  # ties: the smaller lr
        chosen[setup] = best
        for lr in sorted(by_lr):
            row = {
                "setup": setup, "lr": lr, "n_seeds": len(by_lr[lr]),
                "mean_hold_score": round(float(np.mean(by_lr[lr])), 4), "chosen": lr == best
            }
            if arch is not None:
                row = {"arch": arch, **row}
            rows.append(row)
    return chosen, rows


def make_groups(models, chosen, arch=None):
    """{setup: [(seed, model index), ...]} for A and for the chosen learning rate of B and the method."""
    groups = defaultdict(list)
    for i, m in enumerate(models):
        m_arch = m.get("arch") or ("mobilenet_v2" if "mobilenet_v2" in m.get("name", "") else "resnet18")
        if arch is not None and m_arch != arch:
            continue
        if m.get("setup") == "zeroshot":
            groups["zeroshot"].append((None, i))
        elif m.get("setup") in chosen and m.get("lr") == chosen[m["setup"]]:
            groups[m["setup"]].append((m["seed"], i))
    for members in groups.values():
        members.sort(key=lambda t: (t[0] is None, t[0]))
    return dict(groups)


def correct_matrix(cond, rows):
    """Boolean matrix (models in `rows`, test images): was the prediction right?"""
    return cond["preds"][rows] == cond["labels"][None, :]


def r4(x):
    return round(float(x), 4)


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ----------------------------------------------------------------------------- figures
def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SOFT)
    ax.tick_params(colors=INK_SOFT)
    ax.xaxis.label.set_color(INK_SOFT)
    ax.yaxis.label.set_color(INK_SOFT)
    ax.title.set_color(INK)


def plot_accuracy(summary, seed_summary, path):
    core_codecs = ["jpeg", "webp", "avif"]
    rows = [r for r in summary if r["codec"] in core_codecs and np.isfinite(r["bpp"])]
    codecs = [c for c in core_codecs if any(r["codec"] == c for r in rows)]
    is_deg = False
    if not codecs:
        deg_codecs = [c for c in ["blur", "noise"] if any(r["codec"] == c and np.isfinite(r["bpp"]) for r in summary)]
        rows = [r for r in summary if r["codec"] in deg_codecs and np.isfinite(r["bpp"])]
        codecs = deg_codecs
        is_deg = True
    if not codecs:
        return
    fig, axes = plt.subplots(1, len(codecs), figsize=(4.3 * len(codecs), 3.8), sharey=True,
                             squeeze=False, facecolor=SURFACE)
    for ax, codec in zip(axes[0], codecs):
        x_key = "quality" if is_deg else "bpp"
        for setup in SETUPS:
            pts = sorted([r for r in rows if r["setup"] == setup and r["codec"] == codec],
                         key=lambda r: r[x_key])
            if not pts:
                continue
            seeds = [r for r in seed_summary if r["setup"] == setup and r["codec"] == codec]
            if seeds:
                ax.scatter([r[x_key] for r in seeds], [r["acc"] for r in seeds],
                           color=STYLE[setup]["color"], marker=".", alpha=0.55,
                           label="individual seeds" if setup == "clean" else None, zorder=3)
            x = [r[x_key] for r in pts]
            ax.fill_between(x, [r["ci_lo"] for r in pts], [r["ci_hi"] for r in pts],
                            color=STYLE[setup]["color"], alpha=0.15, linewidth=0)
            ax.plot(x, [r["acc"] for r in pts], linewidth=2, markersize=6, label=LABELS[setup],
                    **STYLE[setup])
        if not is_deg:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            ax.set_xlabel("Bits per pixel (log scale)")
        else:
            ax.set_xlabel("Quality parameter (95 = light, 5 = severe)")
        ax.set_title(CODEC_TITLES.get(codec, codec.upper()))
        _style_axes(ax)
    axes[0][0].set_ylabel("Top-1 accuracy")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, labelcolor=INK_SOFT)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_difference(paired, path):
    core_codecs = ["jpeg", "webp", "avif"]
    rows = [r for r in paired if r["codec"] in core_codecs and np.isfinite(r["bpp"])]
    codecs = [c for c in core_codecs if any(r["codec"] == c for r in rows)]
    is_deg = False
    if not codecs:
        deg_codecs = [c for c in ["blur", "noise"] if any(r["codec"] == c and np.isfinite(r["bpp"]) for r in paired)]
        rows = [r for r in paired if r["codec"] in deg_codecs and np.isfinite(r["bpp"])]
        codecs = deg_codecs
        is_deg = True
    if not codecs:
        return
    fig, axes = plt.subplots(1, len(codecs), figsize=(4.3 * len(codecs), 3.8), sharey=True,
                             squeeze=False, facecolor=SURFACE)
    color = STYLE["comp_aug"]["color"]
    x_key = "quality" if is_deg else "bpp"
    for ax, codec in zip(axes[0], codecs):
        pooled = sorted([r for r in rows if r["codec"] == codec and r["seed"] == "mean"],
                        key=lambda r: r[x_key])
        singles = [r for r in rows if r["codec"] == codec and r["seed"] != "mean"]
        ax.axhline(0, color=INK_SOFT, linewidth=1)
        ax.scatter([r[x_key] for r in singles], [r["diff"] for r in singles], s=18, color=INK_SOFT,
                   alpha=0.6, label="single seed", zorder=3)
        if pooled:
            x = [r[x_key] for r in pooled]
            ax.fill_between(x, [r["ci_lo"] for r in pooled], [r["ci_hi"] for r in pooled],
                            color=color, alpha=0.15, linewidth=0)
            ax.plot(x, [r["diff"] for r in pooled], color=color, marker="^", linewidth=2,
                    markersize=6, label="mean over seeds (95% interval)")
        if not is_deg:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(ticker.NullFormatter())
            ax.set_xlabel("Bits per pixel (log scale)")
        else:
            ax.set_xlabel("Quality parameter (95 = light, 5 = severe)")
        ax.set_title(CODEC_TITLES.get(codec, codec.upper()))
        _style_axes(ax)
    axes[0][0].set_ylabel("Accuracy: method minus B")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, labelcolor=INK_SOFT)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_training_curves(models_meta, path):
    """Plot epoch training loss curves for all models that recorded them."""
    has_curves = [m for m in models_meta if m.get("epoch_losses")]
    if not has_curves:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=SURFACE)
    for m in has_curves:
        epochs = list(range(1, len(m["epoch_losses"]) + 1))
        setup = m.get("setup", "clean")
        color = STYLE.get(setup, {}).get("color", INK_SOFT)
        label = f"{m.get('name', 'model')} (hold: {m.get('hold_score', 0):.3f})"
        ax.plot(epochs, m["epoch_losses"], marker="o", linewidth=1.8, color=color, alpha=0.75, label=label)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Training Loss")
    ax.set_title("Training Loss Convergence")
    _style_axes(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_per_class_bars(per_class_rows, path):
    """Grouped bar chart showing per-class accuracy comparison under JPEG q5."""
    q5_rows = [r for r in per_class_rows if r["codec"] == "jpeg" and int(r["quality"]) == 5]
    if not q5_rows:
        return
    classes = CLASS_NAMES
    x = np.arange(len(classes))
    width = 0.26
    hatches = {"zeroshot": "//", "clean": "..", "comp_aug": ""}
    fig, ax = plt.subplots(figsize=(12, 5), facecolor=SURFACE)
    for i, setup in enumerate(SETUPS):
        matching = [r for r in q5_rows if r["setup"] == setup]
        if not matching:
            continue
        acc_by_class = {r["class"]: float(r["acc"]) for r in matching}
        accs = [acc_by_class.get(c, 0.0) for c in classes]
        ax.bar(x + (i - 1) * width, accs, width, label=LABELS[setup],
               color=STYLE[setup]["color"], alpha=0.9, edgecolor=INK_SOFT, linewidth=0.5,
               hatch=hatches.get(setup, ""))
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_ylabel("Top-1 Accuracy")
    ax.set_title("Per-Class Accuracy Under Extreme JPEG Compression (q=5)")
    ax.set_ylim(0, 1.05)
    _style_axes(ax)
    ax.legend(frameon=False, labelcolor=INK_SOFT)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_matrices(conds, groups, path):
    """Confusion matrix heatmaps for clean vs JPEG q5 across setups."""
    if ("clean", 0) not in conds or ("jpeg", 5) not in conds:
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), facecolor=SURFACE)
    eval_conds = [("Clean (uncompressed)", ("clean", 0)), ("JPEG q=5 (0.34 bpp)", ("jpeg", 5))]

    for row_idx, (cond_title, cond_key) in enumerate(eval_conds):
        cond = conds[cond_key]
        for col_idx, setup in enumerate(SETUPS):
            ax = axes[row_idx, col_idx]
            if setup not in groups:
                ax.axis("off")
                continue
            rows = [i for _, i in groups[setup]]
            # Predictions: take majority vote across available seeds
            model_preds = cond["preds"][rows]
            labels = cond["labels"]
            if len(rows) == 1:
                final_preds = model_preds[0]
            else:
                final_preds = np.array([np.bincount(model_preds[:, j], minlength=10).argmax()
                                        for j in range(len(labels))])
            # Pure numpy confusion matrix
            cm = np.bincount(labels * 10 + final_preds, minlength=100).reshape(10, 10)
            # Normalize by class totals
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

            im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1.0)
            ax.set_title(f"{LABELS[setup]}\n{cond_title}", fontsize=9, color=INK)
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            if row_idx == 1:
                ax.set_xticklabels(CLASS_NAMES, rotation=45, ha="right", fontsize=7)
                ax.set_xlabel("Predicted")
            else:
                ax.set_xticklabels([])
            if col_idx == 0:
                ax.set_yticklabels(CLASS_NAMES, fontsize=7)
                ax.set_ylabel("True Class")
            else:
                ax.set_yticklabels([])

    fig.tight_layout()
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6, label="Class-Normalized Proportion")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_compression_examples(data_root, path):
    """Grid of a sample test image under multiple compression codecs and qualities."""
    val_root = Path(data_root) / "val"
    if not val_root.exists():
        return
    from src.codec_utils import compress
    from torchvision.datasets import ImageFolder
    import torchvision.transforms as T

    try:
        folder = ImageFolder(val_root)
        # Select French horn (class index 5) or first available
        target_idx = next((i for i, (_, label) in enumerate(folder.imgs) if label == 5), 0)
        from PIL import Image
        raw_img = Image.open(folder.imgs[target_idx][0]).convert("RGB")
        img = T.Compose([T.Resize(256), T.CenterCrop(224)])(raw_img)

        codecs = ["jpeg", "webp", "avif"]
        qualities = [95, 50, 20, 5]
        fig, axes = plt.subplots(len(codecs), len(qualities) + 1, figsize=(14, 8), facecolor=SURFACE)

        for i, codec in enumerate(codecs):
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f"Original Clean\n(class: {CLASS_NAMES[folder.imgs[target_idx][1]]})", fontsize=8)
            axes[i, 0].axis("off")
            for j, q in enumerate(qualities):
                comp_img, bpp = compress(img, codec, q)
                axes[i, j + 1].imshow(comp_img)
                axes[i, j + 1].set_title(f"{codec.upper()} q{q}\n{bpp:.2f} bpp", fontsize=8)
                axes[i, j + 1].axis("off")

        fig.suptitle("Visual Comparison of Image Degradation Across Codecs & Qualities", fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)
    except Exception as e:
        print(f"Note: Could not generate compression example grid ({e})")


def plot_gradcam_comparison(ckpt_dir, data_root, path):
    """Generate Grad-CAM attention comparison between clean and comp_aug models."""
    import torch
    import torchvision.transforms as T
    from PIL import Image
    from src.codec_utils import compress
    from src.data import MEAN, STD
    from src.models import GradCAM, build
    from torchvision.datasets import ImageFolder

    val_root = Path(data_root) / "val"
    ckpt_path = Path(ckpt_dir)
    if not val_root.exists() or not ckpt_path.exists():
        return

    clean_ckpts = list(ckpt_path.glob("*clean*.pt"))
    comp_ckpts = list(ckpt_path.glob("*comp_aug*.pt"))
    if not clean_ckpts or not comp_ckpts:
        return

    try:
        folder = ImageFolder(val_root)
        target_idx = next((i for i, (_, label) in enumerate(folder.imgs) if label == 5), 0)
        raw_img = Image.open(folder.imgs[target_idx][0]).convert("RGB")
        img_clean = T.Compose([T.Resize(256), T.CenterCrop(224)])(raw_img)
        img_jpeg5, _ = compress(img_clean, "jpeg", 5)

        tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])
        t_clean = tf(img_clean).unsqueeze(0)
        t_jpeg5 = tf(img_jpeg5).unsqueeze(0)

        # Load models
        ck_clean = torch.load(clean_ckpts[0], map_location="cpu")
        m_clean = build(ck_clean["arch"], ck_clean["setup"], pretrained=False)
        m_clean.load_state_dict(ck_clean["state_dict"])
        m_clean.eval()

        ck_comp = torch.load(comp_ckpts[0], map_location="cpu")
        m_comp = build(ck_comp["arch"], ck_comp["setup"], pretrained=False)
        m_comp.load_state_dict(ck_comp["state_dict"])
        m_comp.eval()

        cam_clean = GradCAM(m_clean)
        cam_comp = GradCAM(m_comp)

        h_clean_on_clean = cam_clean.generate(t_clean)
        h_clean_on_jpeg5 = cam_clean.generate(t_jpeg5)
        h_comp_on_clean = cam_comp.generate(t_clean)
        h_comp_on_jpeg5 = cam_comp.generate(t_jpeg5)

        cam_clean.remove_hooks()
        cam_comp.remove_hooks()

        fig, axes = plt.subplots(2, 3, figsize=(11, 7), facecolor=SURFACE)
        items = [
            ("Clean Input", img_clean, "Clean Model on Clean", h_clean_on_clean, "CompAug Model on Clean", h_comp_on_clean),
            ("JPEG q5 Input", img_jpeg5, "Clean Model on JPEG q5", h_clean_on_jpeg5, "CompAug Model on JPEG q5", h_comp_on_jpeg5),
        ]

        for r, (img_title, img_obj, m1_title, h1, m2_title, h2) in enumerate(items):
            axes[r, 0].imshow(img_obj)
            axes[r, 0].set_title(img_title, fontsize=9)
            axes[r, 0].axis("off")

            axes[r, 1].imshow(img_obj)
            axes[r, 1].imshow(h1, cmap="jet", alpha=0.5)
            axes[r, 1].set_title(m1_title, fontsize=9)
            axes[r, 1].axis("off")

            axes[r, 2].imshow(img_obj)
            axes[r, 2].imshow(h2, cmap="jet", alpha=0.5)
            axes[r, 2].set_title(m2_title, fontsize=9)
            axes[r, 2].axis("off")

        fig.suptitle("Grad-CAM Feature Attention: Clean Fine-Tune vs Compression-Augmented", fontsize=11, color=INK)
        fig.tight_layout()
        fig.savefig(path, dpi=200, facecolor=SURFACE)
        plt.close(fig)
    except Exception as e:
        print(f"Note: Could not generate GradCAM figure ({e})")


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--data", default="data/imagenette2-320", help="path to dataset root for visualizations")
    ap.add_argument("--ckpt-dir", default="ckpt", help="path to checkpoints for Grad-CAM")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap resamples")
    ap.add_argument("--per-class", nargs="*", default=["jpeg:20", "jpeg:10", "jpeg:5"],
                    help="conditions (codec:quality) for the per-class table")
    ap.add_argument("--arch", default=None, choices=["resnet18", "mobilenet_v2", "vit_b_16"],
                    help="architecture to analyze (default: separate and evaluate all architectures found)")
    args = ap.parse_args(argv)

    res = Path(args.results)
    conds = load_scores(res / "scores")
    if ("clean", 0) not in conds:
        raise SystemExit("No scores found. Run `python -m src.score` first.")
    clean = conds[("clean", 0)]
    names = clean["models"]
    for key, c in conds.items():
        if c["models"] != names:
            raise SystemExit(f"{key} was scored with a different set of models. Re-run score with --force.")
        if not np.array_equal(c["labels"], clean["labels"]):
            raise SystemExit(f"{key} has different test labels than clean_0.")
    meta = {m["name"]: m for m in json.loads((res / "models.json").read_text())}
    models = [meta[n] for n in names]
    for m in models:
        if "arch" not in m:
            m["arch"] = "mobilenet_v2" if "mobilenet_v2" in m.get("name", "") else "resnet18"

    idx = boot_indices(len(clean["labels"]), args.n_boot, args.seed)

    # Determine which architectures to process
    if args.arch:
        archs_to_process = [args.arch]
    else:
        archs_to_process = sorted(list(set(m["arch"] for m in models)))

    has_psnr = any("psnr" in c for c in conds.values())
    has_ssim = any("ssim" in c for c in conds.values())

    all_lr_rows = []
    all_summary = []
    all_seed_summary = []
    all_paired = []
    all_class_rows = []
    all_tier_rows = []
    all_chroma = []

    fig_dir = res / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    for arch in archs_to_process:
        arch_models = [m for m in models if m["arch"] == arch]
        chosen, lr_rows = choose_lrs(arch_models, arch=arch)
        groups = make_groups(models, chosen, arch=arch)
        print(f"[{arch}] Chosen learning rates (best mean holdout score):", chosen)
        all_lr_rows.extend(lr_rows)
        write_csv(res / f"lr_selection_{arch}.csv", lr_rows)

        # --- accuracy, quality metrics, and drop from clean ---
        summary_arch = []
        seed_summary_arch = []
        for setup in SETUPS:
            if setup not in groups:
                continue
            rows = [i for _, i in groups[setup]]
            clean_avg = correct_matrix(clean, rows).mean(axis=0)  # average over seeds, per image
            for (codec, q), cond in sorted(conds.items()):
                c = correct_matrix(cond, rows)
                avg = c.mean(axis=0)
                acc, lo, hi = accuracy_ci(avg, idx)
                drop, dlo, dhi = paired_diff_ci(clean_avg, avg, idx)
                per_seed = c.mean(axis=1)
                bpp = float(np.nanmean(cond["bpp"])) if np.isfinite(cond["bpp"]).any() else float("nan")

                row_dict = {
                    "arch": arch,
                    "setup": setup, "codec": codec, "quality": q, "bpp": r4(bpp), "n_seeds": len(rows),
                    "acc": r4(acc), "ci_lo": r4(lo), "ci_hi": r4(hi),
                    "seed_min": r4(per_seed.min()), "seed_max": r4(per_seed.max()),
                    "drop": r4(drop), "drop_lo": r4(dlo), "drop_hi": r4(dhi),
                }
                if has_psnr:
                    p_val = float(np.nanmean(cond["psnr"])) if ("psnr" in cond and np.isfinite(cond["psnr"]).any()) else float("nan")
                    row_dict["psnr"] = r4(p_val) if np.isfinite(p_val) else float("nan")
                if has_ssim:
                    s_val = float(np.nanmean(cond["ssim"])) if ("ssim" in cond and np.isfinite(cond["ssim"]).any()) else float("nan")
                    row_dict["ssim"] = r4(s_val) if np.isfinite(s_val) else float("nan")

                summary_arch.append(row_dict)
                if setup != "zeroshot":
                    seed_summary_arch.extend(
                        {"arch": arch, "setup": setup, "codec": codec, "quality": q, "bpp": r4(bpp),
                         "seed": seed, "acc": r4(seed_acc)}
                        for (seed, _), seed_acc in zip(groups[setup], per_seed)
                    )

        all_summary.extend(summary_arch)
        all_seed_summary.extend(seed_summary_arch)
        write_csv(res / f"summary_{arch}.csv", summary_arch)
        write_csv(res / f"seed_summary_{arch}.csv", seed_summary_arch)

        # --- method minus B, with Cohen's d and McNemar tests ---
        paired_arch = []
        if "clean" in groups and "comp_aug" in groups:
            b_by_seed = {s: i for s, i in groups["clean"]}
            m_by_seed = {s: i for s, i in groups["comp_aug"]}
            seeds = sorted(set(b_by_seed) & set(m_by_seed))
            b_rows, m_rows = [b_by_seed[s] for s in seeds], [m_by_seed[s] for s in seeds]
            for (codec, q), cond in sorted(conds.items()):
                cb, cm = correct_matrix(cond, b_rows), correct_matrix(cond, m_rows)
                bpp = float(np.nanmean(cond["bpp"])) if np.isfinite(cond["bpp"]).any() else float("nan")

                # Mean across seeds
                cm_mean, cb_mean = cm.mean(axis=0), cb.mean(axis=0)
                diff, lo, hi = paired_diff_ci(cm_mean, cb_mean, idx)
                d_val = cohens_d(cm_mean, cb_mean)
                chi2, p_val, b01, b10 = mcnemar_test(cm_mean >= 0.5, cb_mean >= 0.5)

                paired_arch.append({
                    "arch": arch,
                    "codec": codec, "quality": q, "bpp": r4(bpp), "seed": "mean",
                    "diff": r4(diff), "ci_lo": r4(lo), "ci_hi": r4(hi),
                    "cohens_d": r4(d_val), "mcnemar_chi2": r4(chi2), "mcnemar_p": float(f"{p_val:.2e}"),
                    "method_better_count": b10, "clean_better_count": b01,
                })
                for j, s in enumerate(seeds):
                    diff, lo, hi = paired_diff_ci(cm[j], cb[j], idx)
                    d_single = cohens_d(cm[j], cb[j])
                    c2_s, p_s, b01_s, b10_s = mcnemar_test(cm[j], cb[j])
                    paired_arch.append({
                        "arch": arch,
                        "codec": codec, "quality": q, "bpp": r4(bpp), "seed": s,
                        "diff": r4(diff), "ci_lo": r4(lo), "ci_hi": r4(hi),
                        "cohens_d": r4(d_single), "mcnemar_chi2": r4(c2_s), "mcnemar_p": float(f"{p_s:.2e}"),
                        "method_better_count": b10_s, "clean_better_count": b01_s,
                    })
        all_paired.extend(paired_arch)
        write_csv(res / f"paired_method_vs_B_{arch}.csv", paired_arch)

        # --- error analysis: which classes lose the most ---
        class_rows_arch = []
        for setup in SETUPS:
            if setup not in groups:
                continue
            rows = [i for _, i in groups[setup]]
            base = per_class_mean(correct_matrix(clean, rows).mean(axis=0), clean["labels"], len(CLASS_NAMES))
            for spec in args.per_class:
                codec, q = spec.split(":")
                key = (codec, int(q))
                if key not in conds:
                    continue
                acc = per_class_mean(correct_matrix(conds[key], rows).mean(axis=0), clean["labels"], len(CLASS_NAMES))
                for c, cname in enumerate(CLASS_NAMES):
                    class_rows_arch.append({"arch": arch, "setup": setup, "codec": codec, "quality": int(q),
                                            "class": cname, "acc_clean": r4(base[c]), "acc": r4(acc[c]),
                                            "drop": r4(base[c] - acc[c])})
        all_class_rows.extend(class_rows_arch)
        write_csv(res / f"per_class_{arch}.csv", class_rows_arch)

        # --- severity tiers breakdown ---
        tier_definitions = {
            "heavy": [5, 10],
            "moderate": [20, 30],
            "light": [50, 75, 95],
        }
        tier_codecs = ("jpeg", "webp", "avif") if any(r["codec"] in ("jpeg", "webp", "avif") for r in summary_arch) else ("blur", "noise")
        tier_rows_arch = []
        for setup in SETUPS:
            for tier_name, q_list in tier_definitions.items():
                tier_accs = [r["acc"] for r in summary_arch
                             if r["setup"] == setup and r["codec"] in tier_codecs and int(r["quality"]) in q_list]
                if tier_accs:
                    tier_rows_arch.append({
                        "arch": arch, "setup": setup, "tier": tier_name, "qualities": "+".join(map(str, q_list)),
                        "mean_acc": r4(np.mean(tier_accs)), "min_acc": r4(min(tier_accs)), "max_acc": r4(max(tier_accs))
                    })
        all_tier_rows.extend(tier_rows_arch)
        write_csv(res / f"severity_tiers_{arch}.csv", tier_rows_arch)

        # --- extra test: JPEG with and without chroma subsampling ---
        chroma_arch = []
        qualities = sorted({q for c, q in conds if c == "jpeg"} & {q for c, q in conds if c == "jpeg444"})
        for setup in SETUPS:
            if setup not in groups:
                continue
            rows = [i for _, i in groups[setup]]
            for q in qualities:
                a, b = conds[("jpeg", q)], conds[("jpeg444", q)]
                ca = correct_matrix(a, rows).mean(axis=0)
                cb = correct_matrix(b, rows).mean(axis=0)
                diff, lo, hi = paired_diff_ci(cb, ca, idx)
                chroma_arch.append({"arch": arch, "setup": setup, "quality": q, "bpp_420": r4(np.nanmean(a["bpp"])),
                                    "bpp_444": r4(np.nanmean(b["bpp"])), "acc_420": r4(ca.mean()),
                                    "acc_444": r4(cb.mean()), "diff_444_minus_420": r4(diff),
                                    "ci_lo": r4(lo), "ci_hi": r4(hi)})
        all_chroma.extend(chroma_arch)
        write_csv(res / f"chroma_subsampling_{arch}.csv", chroma_arch)

        # --- per-architecture figures ---
        plot_accuracy(summary_arch, seed_summary_arch, fig_dir / f"accuracy_vs_bpp_{arch}.png")
        if paired_arch:
            plot_difference(paired_arch, fig_dir / f"method_minus_B_vs_bpp_{arch}.png")
        plot_per_class_bars(class_rows_arch, fig_dir / f"per_class_accuracy_{arch}.png")
        plot_confusion_matrices(conds, groups, fig_dir / f"confusion_matrices_{arch}.png")

        # Also write the default figure paths for the primary architecture (resnet18) or if single arch
        if arch == "resnet18" or len(archs_to_process) == 1:
            plot_accuracy(summary_arch, seed_summary_arch, fig_dir / "accuracy_vs_bpp.png")
            if paired_arch:
                plot_difference(paired_arch, fig_dir / "method_minus_B_vs_bpp.png")
            plot_per_class_bars(class_rows_arch, fig_dir / "per_class_accuracy.png")
            plot_confusion_matrices(conds, groups, fig_dir / "confusion_matrices.png")

    # --- Write unified tables ---
    write_csv(res / "lr_selection.csv", all_lr_rows)
    write_csv(res / "summary.csv", all_summary)
    write_csv(res / "seed_summary.csv", all_seed_summary)
    write_csv(res / "paired_method_vs_B.csv", all_paired)
    write_csv(res / "severity_tiers.csv", all_tier_rows)
    write_csv(res / "chroma_subsampling.csv", all_chroma)
    write_csv(res / "per_class.csv", all_class_rows)

    # General figures
    plot_training_curves(models, fig_dir / "training_curves.png")
    plot_compression_examples(args.data, fig_dir / "compression_examples.png")
    plot_gradcam_comparison(args.ckpt_dir, args.data, fig_dir / "gradcam_comparison.png")

    # --- short printout ---
    print("\nTop-1 accuracy [95% bootstrap interval], mean over seeds:")
    for arch in archs_to_process:
        print(f"\n--- Architecture: {arch} ---")
        for setup in SETUPS:
            for cond in (("clean", 0), ("jpeg", 20), ("jpeg", 10), ("jpeg", 5)):
                for r in all_summary:
                    if r.get("arch") == arch and r["setup"] == setup and (r["codec"], int(r["quality"])) == cond:
                        print(f"  {LABELS[setup]:<32} {cond[0]:>5} q{cond[1]:<3} "
                              f"{r['acc']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]")
    print(f"\nFiles written to {res}/ (CSV tables and figures/).")


if __name__ == "__main__":
    main()
