# How robust are image classifiers to image compression?

Course project (semester project, deep learning). One question:

> How much does image compression (JPEG, WebP, AVIF) hurt a pretrained ResNet-18, and does fine-tuning
> on compressed images fix it better than ordinary fine-tuning on clean images?

Data: [Imagenette](https://github.com/fastai/imagenette), 320 px version (10 ImageNet classes, 9,469 training
images, 3,925 validation images used as the test set).

## Three setups, one fair comparison

| Setup | Name in code | What it is |
| --- | --- | --- |
| A | `zeroshot` | The pretrained model as it is, keeping only the 10 matching outputs. No training. |
| B | `clean` | Fine-tuned on clean images. The control. |
| Method | `comp_aug` | Same as B, but half of the training images are compressed first (random format JPEG/WebP/AVIF, random quality 10-95). |

B and the method share everything else: 5 epochs, SGD (momentum 0.9, weight decay 1e-4, cosine schedule),
batch size 64, seeds 0/1/2, and the same three learning rates (0.003, 0.01, 0.03). The learning rate is
chosen on a fixed 10% holdout of the training images with one rule for both: the average of clean accuracy
and JPEG quality 20 accuracy. The test set is never used for tuning.

## Layout

```
src/
  codec_utils.py   compress an image with JPEG/WebP/AVIF, report bits per pixel; the training augmentation
  data.py          class list, training transform, the test set that is compressed once
  models.py        ResNet-18 (MobileNetV2 optional), baseline A wrapper
  splits.py        the fixed train / holdout split
  stats.py         bootstrap helpers
  train.py         fine-tune ONE model (setup, learning rate, seed) and save a checkpoint
  score.py         compress each test image once, score ALL models on it
  analyze.py       tables (CSV) and figures (PNG)
scripts/
  download_data.sh  download Imagenette (326 MB) and check the image counts
  run_all.sh        the whole experiment
notebooks/
  colab_run.ipynb   the same steps as Colab cells
tests/              unit tests, plus a smoke test of the whole pipeline on fake data
```

## Run it (Google Colab, free GPU)

Open `notebooks/colab_run.ipynb`, or run these commands in a Colab terminal or cells:

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t . -v      # 1. check the code works (about 1-2 minutes, uses fake data)
bash scripts/download_data.sh data                # 2. get the data (326 MB)
python -m src.train --data data/imagenette2-320 --setup clean --lr 0.01 --seed 0   # 3. one run: time it
bash scripts/run_all.sh                           # 4. everything (18 training runs, scoring, analysis)
```

Step 3 tells you how long one run takes. Multiply by 18 to check the compute estimate in the proposal.
Step 4 skips runs that are finished, so after a Colab disconnect just run it again. Copy `ckpt/` and `results/`
to Google Drive now and then.

## Run it on Windows with Docker and an NVIDIA GPU

Install Docker Desktop with the WSL 2 backend, install a current NVIDIA Windows driver, and make sure
Docker Desktop can access the GPU. You do not need to install Python or PyTorch on Windows. From the
project folder, double-click `run_project_windows.bat` or run it in Command Prompt:

```bat
run_project_windows.bat
```

The script builds a pinned CUDA/PyTorch image, checks GPU access, runs the test suite, downloads
Imagenette if it is not already present, and runs all 18 training jobs followed by scoring and analysis.
The first run needs internet access and downloads the base image, Python packages, ImageNet pretrained
weights, and the Imagenette archive. Training checkpoints, data, and results stay in the project folder;
the pretrained model cache is kept in `.cache\torch`. If a run stops, run the batch file again to resume
finished training jobs. Set `WORKERS` in Command Prompt before launching to change the default of 2.

The container uses PyTorch 2.7.1 with CUDA 12.8. If Docker reports that no GPU is visible, enable WSL 2
GPU support in Docker Desktop and verify that the NVIDIA driver is installed and current.

Run the pieces yourself:

```bash
python -m src.train --data data/imagenette2-320 --setup comp_aug --lr 0.01 --seed 0
python -m src.score --data data/imagenette2-320         # compress each test image once, score all models
python -m src.analyze                                   # tables and figures in results/
```

If AVIF is too slow: `python -m src.train ... --codecs jpeg webp` (leave it out of training) and
`python -m src.score ... --codecs jpeg webp jpeg444` (leave it out of testing). If you lose GPU time:
`SEEDS="0 1" bash scripts/run_all.sh`.

Reproduce the multi-architecture and ablation extensions (`mobilenet_v2`, `adamw`, `vit_b_16`, blur/noise):

```bash
# Multi-architecture SGD sweep (ResNet-18 + MobileNetV2, 36 runs total)
ARCHS="resnet18 mobilenet_v2" bash scripts/run_all.sh
python -m src.analyze --data data/imagenette2-320

# ResNet-18 AdamW (lr=0.001, seed=0)
python -m src.train --data data/imagenette2-320 --arch resnet18 --setup clean --lr 0.001 --optimizer adamw --seed 0
python -m src.train --data data/imagenette2-320 --arch resnet18 --setup comp_aug --lr 0.001 --optimizer adamw --seed 0
python -m src.score --data data/imagenette2-320 --arch resnet18 --optimizer adamw --results results_adamw
python -m src.analyze --results results_adamw --data data/imagenette2-320

# ViT-B/16 AdamW (lr=0.0001, seed=0)
python -m src.train --data data/imagenette2-320 --arch vit_b_16 --setup clean --lr 0.0001 --optimizer adamw --batch-size 32 --seed 0
python -m src.train --data data/imagenette2-320 --arch vit_b_16 --setup comp_aug --lr 0.0001 --optimizer adamw --batch-size 32 --seed 0
python -m src.score --data data/imagenette2-320 --arch vit_b_16 --batch-size 32 --results results_vit
python -m src.analyze --results results_vit --data data/imagenette2-320

# Out-of-distribution Gaussian Blur and Gaussian Noise baselines
python -m src.score --data data/imagenette2-320 --codecs blur noise --qualities 95 75 50 30 20 10 5 --results results_degradations
python -m src.analyze --results results_degradations --data data/imagenette2-320 --per-class blur:5 blur:10 noise:5 noise:10
```

## What you get

`results/` after `src.analyze`:

| File | Content |
| --- | --- |
| `lr_selection.csv` | Holdout score of every learning rate, and which one was chosen |
| `summary.csv` | Accuracy with 95% bootstrap interval, seed min/max, and drop from clean, for every setup and condition |
| `seed_summary.csv` | Accuracy for each selected learning-rate run and seed |
| `paired_method_vs_B.csv` | Method minus B (mean over seeds and each single seed), with paired bootstrap intervals |
| `per_class.csv` | Accuracy drop per class (error analysis) |
| `chroma_subsampling.csv` | JPEG 4:2:0 versus 4:4:4 at the same quality |
| `figures/accuracy_vs_bpp.png` | Accuracy against bits per pixel, one panel per format, with individual seed dots and mean curves |
| `figures/method_minus_B_vs_bpp.png` | The difference between method and B, with single seeds |

## Known limits (write these in the report)

* Imagenette comes from ImageNet, and its split was redone in 2019. Some test images may have been seen by the
  pretrained weights, so clean accuracy is not a clean held-out number. The drops and the comparison between
  method and B should be much less affected.
* The test images are already JPEGs, so every "clean" image has been compressed once before.
* Compression is applied after resizing and cropping to 224 px, on exactly what the network sees.
* Results are reproducible up to GPU non-determinism: seeds are fixed for Python, NumPy, PyTorch and the data
  loader, but cuDNN is not forced to be deterministic.
* Imagenette's images are only licensed for non-commercial research and education (they come from ImageNet).
  This repository contains a download script, not the images.

## Reproducibility notes

Seeds 0, 1, 2 for training. The train / holdout split uses seed 0 and never changes. The bootstrap uses
seed 0, 2,000 resamples, and the same resamples for every model. The Docker image pins PyTorch 2.7.1,
torchvision 0.22.1, and CUDA 12.8; Python package versions are pinned in `requirements.txt`.

## AI use

The first draft of this code was written with an AI assistant (Claude), and extensions, debugging, test expansion,
and LaTeX drafting used Antigravity / Gemini under the author's direction. See the AI Usage section of the report
([report/main.tex](report/main.tex)) for concrete bugs caught and fixed and work owned entirely by the author.
