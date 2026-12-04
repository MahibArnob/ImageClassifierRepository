# Presentation Speaker Notes & Timing Guide (8–10 Minutes)

**Presentation Structure:** Question $\rightarrow$ Setup $\rightarrow$ Comparison $\rightarrow$ What You Learned  
**Target Pace:** ~50 seconds per slide across 10 slides (~8.5 minutes total).

---

### Slide 1: Title (~20 seconds)
- Introduce yourself (`Md Mahib Hosen Ornob`, CS 5715) and the core question: *"How robust are image classifiers to image compression, and does training on compressed images actually help?"*

### Slide 2: The Problem & Question (~55 seconds)
- Start relatable: every time you send a photo over WhatsApp, Instagram, or upload it to the web, it gets compressed to save bandwidth.
- Point to the visual example on the right: JPEG at quality 5 looks super blocky (`8x8` squares), whereas AVIF at quality 5 looks blurry instead of blocky—and uses half as many bits (`0.16 bpp` vs `0.36 bpp`).
- State the 3 plain questions: (1) How much accuracy is lost? (2) Does compression-augmented fine-tuning fix it better than ordinary clean fine-tuning? (3) How do modern codecs, architectures, and baselines compare?

### Slide 3: Experimental Design — One Fair Comparison (~60 seconds)
- Explain the dataset simply: **Imagenette** (10 everyday ImageNet classes, `9,469` training images, `3,925` test images).
- Emphasize experimental hygiene: we locked away a fixed `10%` holdout (`947` images) to choose the learning rate so we never peeked at the `3,925` test images.
- Explain why we compare at **bits per pixel (bpp)** instead of "quality 75"—quality numbers aren't comparable across JPEG, WebP, and AVIF, whereas file size is.
- Walk through the 3 setups:
  - **A (Zero-shot):** Pretrained model as-is.
  - **B (Clean control):** Fine-tuned for 5 epochs on clean photos.
  - **Method (CompAug):** Same 5-epoch budget, same SGD optimizer, same LR grid (`0.003` won for both!), except 50% of training images get randomly compressed in memory.

### Slide 4: How Far Can We Trust the Numbers? (~45 seconds)
- Briefly explain our S27 uncertainty toolkit for a general audience:
  - **Dots = 3 random seeds** (shows if training randomness changes the result).
  - **Shaded bands = 95% bootstrap intervals** from resampling the test set `2,000` times.
  - **Paired tests:** Every model sees the exact same compressed pixels, so we can run McNemar's test directly on the same images.
- Mention the full scale: `40` checkpoints (`2.15` GPU-hours), `3` architectures (`ResNet-18`, `MobileNetV2`, `ViT-B/16`), `29` compression settings + `14` blur/noise tests.

### Slide 5: Main Result — ResNet-18 Curves (~60 seconds)
- Walk left-to-right across the three panels (`JPEG`, `WebP`, `AVIF`):
  - On normal/high bitrates (right side of every panel), all three curves sit together near `98–99%`.
  - On extreme `JPEG` (`0.34 bpp`, far left), the orange dashed control (`Clean B`) drops all the way down to `66.56%`, while the green solid line (`CompAug`) stays up at `82.88%`.
  - Notice how tiny the shaded bands and seed dots are—this gap isn't noise!
  - Also highlight that `WebP` (`93.86%`) and `AVIF` (`88.48%`) stay much higher than JPEG even for the Clean model.

### Slide 6: Direct Paired Gain (`Method - B`) (~50 seconds)
- Point to the plot: zero is the black horizontal line; anything above zero means CompAug beats the Clean control.
- Read the key row: at `JPEG q=5`, CompAug gains **`+16.31 percentage points`** (`95% CI [+15.29, +17.36]`, `p = 3e-132`), while on **Clean images** it changes accuracy by only `+0.06 pp` (essentially identical).
- Note a cool generalization point: during training, we only compressed down to quality `10`, yet it still gave `+16.3 pp` gain at unseen quality `5`!

### Slide 7: Error Analysis & Grad-CAM (~55 seconds)
- Left chart: compression does not hurt every class equally!
  - Fine textures like fish scales (`tench`) collapse by **`91 pp`** (from `99.7%` down to `8.8%`) under Clean JPEG `q=5`; CompAug brings it back up to `54.5%`.
  - Big boxy objects like `garbage truck` stay above `93%` no matter what!
- Right Grad-CAM figure: on the compressed French horn, the Clean model's attention shrinks around the bell, whereas CompAug keeps warm attention spread over the full bell and body.

### Slide 8: Architectures & Optimizers (~55 seconds)
- Show the cross-architecture table:
  - **CNN vs. Vision Transformer:** Even *without* compression training, Clean `ViT-B/16` keeps **`90.83%`** at `JPEG q=5`, compared to `74.44%` for MobileNetV2 and `66.56%` for ResNet-18. Why? ViT splits the image into `16x16` patches with global attention instead of `3x3` local filters that break on `8x8` JPEG blocks.
  - **SGD vs. AdamW:** With `AdamW`, Clean ResNet-18 drops to `57.27%` at `q=5`, and CompAug lifts it back to `83.29%` (`+26.01 pp`).
  - Point to the ViT plot on the right: notice the blue dotted **Zero-shot A** baseline stays above both fine-tuned curves almost everywhere (partly due to ImageNet overlap!).

### Slide 9: Honest Negative & Null Results (~55 seconds)
- Emphasize what the rubric values: knowing when the method is unnecessary or loses!
  1. **Normal quality (`>= 0.7 bpp`):** Simple Zero-shot (`99.0%–99.9%`) and Clean baselines match or slightly beat CompAug.
  2. **Chroma subsampling (`4:4:4` vs `4:2:0`):** Disabling chroma subsampling makes JPEGs `18%` larger at `q >= 30` with zero statistically significant gain (`<0.2 pp`).
  3. **OOD Noise Failure on MobileNetV2:** On the right plot, CompAug helps **Gaussian Blur** (`+7.04 pp` on MobileNetV2), because compression also blurs high frequencies—**but it loses by `-9.20 pp` to the Clean baseline under Gaussian pixel noise** (`46.22%` vs `55.41%`)! Zero-shot A beats both!

### Slide 10: What We Learned (~40 seconds)
- Summarize 4 crisp takeaways for any audience:
  1. **Fix the codec first** (WebP/AVIF beats JPEG before training tricks even start).
  2. **Compression augmentation is cheap & effective** when heavy JPEG is unavoidable (`+16.3 pp` on ResNet-18, `+26.0 pp` on AdamW, zero clean penalty).
  3. **Vision Transformers are naturally robust** to block artifacts (`90.8%` baseline at `q=5`).
  4. **Augmentation is not magic** — smoothing bias transfers to blur, hurts lightweight CNNs on pixel noise, and adds nothing at normal web quality.
- Close cleanly and invite questions.
