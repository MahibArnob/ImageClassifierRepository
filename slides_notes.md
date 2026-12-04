# Spoken Presentation Script (8–9 Minutes)

> **How to use this script:** Read the quoted text aloud at a relaxed, conversational pace (~135 words/minute). Bracketed `[cues]` tell you when to advance a slide or point at a visual.

---

### Slide 1: Title (~25 seconds)
`[Show Slide 1]`

"Hi everyone! I'm Md Mahib Hosen Ornob, and today I want to answer a question that affects pretty much every photo on the internet: **How robust are deep learning image classifiers to image compression — and if compression breaks them, can training on compressed images actually fix it?**"

---

### Slide 2: The Problem & Question (~55 seconds)
`[Next slide — Slide 2: The Problem]`

"Think about the last time you took a crisp photo on your phone and sent it over WhatsApp, Messenger, or uploaded it to a website. Without asking you, that app quietly crushed your photo to save bandwidth.

To human eyes, it usually looks fine... until it gets compressed *hard*. Look at the French horn on the right. `[Point to the top-right JPEG q=5 image]` That top-right image is JPEG at quality 5. To us it looks like chunky 8-by-8 Lego blocks — and to a neural network, those sharp grid lines look like completely different objects. Now look below it at WebP and AVIF at quality 5: no blocky grids, just softer edges, and AVIF uses less than half the file size!

So my project asks three simple questions:
1. How much accuracy do image classifiers actually lose as images get smaller?
2. If we train a model on compressed images, does it recover better than ordinary clean fine-tuning?
3. And do modern formats, different architectures, or even simple baselines change the answer?"

---

### Slide 3: Experimental Design — One Fair Comparison (~65 seconds)
`[Next slide — Slide 3: Experimental Design]`

"Let's talk about how I set up a genuinely fair test — because it is super easy to rig a comparison by accident.

I used **Imagenette**, which is a clean 10-class slice of ImageNet: 9,469 training images and 3,925 validation images. Right at the start, I locked away a fixed 10% holdout of the training data — using seed 0 — just to pick learning rates. The 3,925 test images were never touched for tuning.

Now, here's a sneaky trap people fall into: 'Quality 50' in JPEG is *not* the same file size as 'Quality 50' in WebP or AVIF! They're totally different scales. So instead of comparing quality sliders, I measured everything in **bits per pixel (bpp)** — real file size per pixel.

Then, starting from the exact same pretrained ImageNet weights, I built three competitors:
- First, **A — Zero-shot**: untouched ImageNet weights, keeping just the 10 matching classes.
- Second, **B — Clean Fine-Tune**, our control: fine-tuned for 5 epochs on normal clean images.
- Third, **Method — Compression Aug**: same exact 5 epochs, same SGD optimizer, same 3 random seeds, same learning-rate grid — where 0.003 won fairly for *both*! The *only* difference? Half the time during training, we randomly compress the image on the fly using JPEG, WebP, or AVIF at a random quality from 10 to 95."

---

### Slide 4: How Far Can We Trust the Numbers? (~45 seconds)
`[Next slide — Slide 4: S27 Uncertainty Toolkit]`

"Before looking at any scores, how do we know a difference is real and not just a lucky run? We brought in the full S27 uncertainty toolkit:
- Every model was trained across **3 random seeds** — plotted as individual dots so you can see the training spread.
- Every test score includes **95% bootstrap confidence bands** from resampling the 3,925 test images 2,000 times.
- And because every model is tested on the *exact same compressed pixels*, we get paired differences and **McNemar's test** p-values.

Across the whole project, I trained 40 checkpoints — about 2.15 GPU-hours — spanning three architectures (ResNet-18, MobileNetV2, and ViT-B/16), two optimizers, 29 compression conditions, plus 14 blur and noise stress tests."

---

### Slide 5: Main Result — ResNet-18 Accuracy vs. File Size (~60 seconds)
`[Next slide — Slide 5: ResNet-18 Curves]`

"Here is the headline result on **ResNet-18**, read left-to-right across JPEG, WebP, and AVIF. `[Point across the three panels]`

Look at the right side of every panel — normal web file sizes, around 0.7 bits per pixel and up. All three lines sit stacked right together around 98 to 99 percent. Nobody breaks a sweat here.

Now slide your eyes to the far left of the JPEG panel — extreme compression at quality 5, around 0.34 bits per pixel. `[Point to the drop on the JPEG panel]` The orange dashed control — ordinary clean fine-tuning — falls off a cliff, dropping more than 31 percentage points down to **66.6%**! Meanwhile, the green solid line — compression augmentation — stays way up at **82.9%**!

Notice how tight those shaded confidence bands and seed dots are — this isn't luck. And look at WebP and AVIF next to JPEG: even the Clean control stays near 88 to 94 percent on them. Modern codecs already protect your model before you even change how you train."

---

### Slide 6: Direct Paired Gain (`Method - B`) (~50 seconds)
`[Next slide — Slide 6: Direct Paired Difference]`

"This chart zooms straight in on the difference: Compression Aug minus Clean Control. The black line at zero means 'tie.' Anything above zero means our method wins.

At extreme JPEG quality 5, compression augmentation gives a massive **+16.31 percentage point boost** — fixing 691 images that the clean model got wrong while only breaking 32. That's a McNemar p-value of $3 \times 10^{-132}$. And on clean, uncompressed images? Basically a dead heat: 98.43% versus 98.37% — zero penalty!

Here's my favorite detail in that number: during training, we only ever compressed down to quality **10**, never quality **5**. Yet the model generalized cleanly to unseen quality 5 compression at test time."

---

### Slide 7: Error Analysis — Textures Break First (~55 seconds)
`[Next slide — Slide 7: Per-Class Error Analysis & Grad-CAM]`

"So *what* kind of pictures actually break? `[Point to the left bar chart]` Turns out compression doesn't hurt every class equally — it plays favorites!

Look at **tench** — the fish on the far left — and **French horn** in the middle. Under Clean JPEG quality 5, tench collapses by **91 percentage points**, down to **8.8%** accuracy — basically random guessing! Why? Because identifying a fish underwater depends on tiny, high-frequency scale textures and glints, and JPEG's 8-by-8 blocks wipe those out completely. CompAug rescues tench back up to 54.5%.

Now look at **garbage truck**: it barely flinches, staying above **93%** on every setup because a big boxy truck silhouette survives heavy compression just fine.

And over on the right `[Point to Grad-CAM]`, Grad-CAM shows why: on the crushed French horn, the Clean model's focus shrinks away from the body, while CompAug keeps warm attention wrapped right across the curved bell."

---

### Slide 8: Architectures & Optimizers (~55 seconds)
`[Next slide — Slide 8: Architectures & Optimizers]`

"Next, I asked: does this happen to every neural network, or is ResNet-18 just sensitive? Look at the table on the left. `[Point to table rows]`

- Clean **MobileNetV2** holds up noticeably better than ResNet-18 at JPEG quality 5 (74.4% vs 66.6%), and CompAug still lifts it by +7.8 points to 82.3%.
- Clean **ViT-B/16** — a Vision Transformer — barely gets rattled! Even without compression training, it holds **90.8%** at JPEG quality 5! Why? CNNs look through tiny 3-by-3 sliding windows that get tripped up by 8-by-8 JPEG block edges, while ViT chops the image into 16-by-16 patches and uses global self-attention across the whole scene.
- I also tested switching ResNet-18 from SGD to **AdamW**. With AdamW, the clean control struggled more — dropping to **57.3%** at JPEG quality 5 — and CompAug catapulted it back up by **+26 points** to 83.3%!"

---

### Slide 9: Honest Negative & Null Results (~55 seconds)
`[Next slide — Slide 9: When Simple Baselines Win]`

"Now, good science isn't just bragging about where your method wins — it's being honest about where **simple baselines win** or where your method fails. I found three clear cases:

1. **Normal web quality ($\ge 0.7$\,bpp):** Simple Zero-shot (`A`, blue dotted line) and Clean fine-tuning (`B`) match or slightly beat CompAug. Because Imagenette comes from ImageNet, untouched Zero-shot already sits at 99.0 to 99.9%!
2. **JPEG Chroma Subsampling (4:4:4 vs 4:2:0):** People often assume keeping full color detail helps classifiers. At quality 30 and above, turning off chroma subsampling bloats files by **18%**, for **zero** statistically significant accuracy gain.
3. **Out-of-distribution blur vs. pixel noise `[Point to the right MobileNetV2 plot]`:** Because compression smooths images out, CompAug transfers nicely to **Gaussian Blur** (+7.0 points on MobileNetV2). **BUT** look at the far-right panel — **Gaussian pixel noise**: CompAug actually **loses by -9.20 percentage points** to the Clean baseline, and untouched Zero-shot crushes both of them! Training on smooth compressed images taught MobileNetV2 to choke on high-frequency random noise."

---

### Slide 10: What We Learned (~40 seconds)
`[Next slide — Slide 10: Key Takeaways]`

"So, to wrap up — four simple rules you can take away from this project:
1. **Fix the codec before you touch the model:** Switching from JPEG to WebP or AVIF cuts file sizes in half while keeping clean accuracy high.
2. **If you're stuck with heavy JPEG, CompAug works:** It buys back **+16 points** on ResNet-18 SGD and **+26 points** on AdamW, with zero clean-image penalty.
3. **Architecture gives free armor:** Vision Transformers naturally shrug off block artifacts (90.8% baseline at quality 5).
4. **There's no free robustness lunch:** Compression training helps blur, does nothing at normal bitrates, and can actively hurt lightweight CNNs on random pixel noise.

Thank you — and I'd love to take your questions!"
