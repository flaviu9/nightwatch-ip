# NightWatch – Image Processing

**Low-light enhancement of night-time CCTV frames, and its effect on person detection.**

This is the image processing part of *NightWatch*, a multi-course project on urban safety at night. The goal is a pipeline that makes dark surveillance frames easier to interpret, both for humans and for an automatic person detector.

![Before/after on LOL test images](results/lol_test_panel.png)

## What is in the notebook

All experiments are in [`notebooks/01_lol_baseline.ipynb`](notebooks/01_lol_baseline.ipynb), from simple to complex:

| # | Section | Methods |
|---|---|---|
| 1 | Loading data | LOL low/normal-light pairs |
| 2–3 | Point operations | Gamma correction, log transform (classic and parametric) |
| 4–5 | Histogram methods | Histogram equalization (own implementation vs. OpenCV), AHE, CLAHE on the L channel (Lab) |
| 6 | Retinex | SSR, MSR, MSRCR |
| 7 | Denoising | Bilateral filter, Non-Local Means |
| 8 | Pipelines | Hand-designed combinations of the above |
| 9 | Metrics | PSNR (own implementation, checked against scikit-image), SSIM |
| 10 | Pipeline search | Coarse-to-fine grid search on **training** images |
| 11 | Test results | All methods on the 15 LOL **test** images |
| 12 | Real CCTV frames | Best pipeline on 52 night frames from LLVIP |
| 13 | Person detection | Pre-trained YOLOv8n before/after enhancement, plus a search for the best pipeline *for detection* |

## Data

| Dataset | Used for | Source |
|---|---|---|
| **LOL** | Paired dark/normal images → PSNR and SSIM | [Kaggle](https://www.kaggle.com/datasets/soumikrakshit/lol-dataset) |
| **LLVIP** | Real night-time street CCTV with person annotations → visual results and YOLO | [GitHub](https://github.com/bupt-ai-cz/LLVIP) |

The datasets are not included in the repository. Expected layout:

```
data/
  lol_dataset/eval15/{low,high}/   # 15 test pairs
  lol_dataset/our485/{low,high}/   # 485 training pairs
  llvip/images/                    # 58 frames from visible/test (every 60th frame)
  llvip/annotations/               # matching VOC .xml files
```

## Results

### Image quality on the LOL test set (15 images)

| Method | PSNR (dB) | SSIM |
|---|---|---|
| Low (input) | 7.77 | 0.191 |
| Gamma (γ = 0.257) | 16.88 | 0.637 |
| Log (α = 200) | **18.06** | 0.630 |
| HE (L channel) | 14.48 | 0.433 |
| CLAHE (clip = 2) | 9.13 | 0.357 |
| MSR | 12.38 | 0.484 |
| MSRCR | 13.43 | 0.479 |
| NLM(6) → MSRCR → NLM(6) | 13.68 | 0.674 |
| **NLM(6) → Log → CLAHE → NLM(6)** | 17.95 | **0.725** |

The best pipeline was chosen with a **coarse-to-fine grid search on training images** (`our485`) and then evaluated on the test set:

- **Denoising before enhancement** is the most important step. The search found an optimum at NLM h = 6; larger values remove real detail.
- **Sharpening never helped.**
- **PSNR and SSIM can disagree:** Retinex keeps the structure (high SSIM) but changes global brightness and colours (low PSNR).

### Real CCTV frames (LLVIP)

![LLVIP before/after](results/llvip_before_after.png)

The pipeline raises the mean brightness of the 52 night frames from **0.146 to 0.473**. The frames look brighter but also flatter: the parameters were tuned on indoor LOL images, which do not transfer perfectly to street CCTV (domain shift).

### Does enhancement help a person detector?

A pre-trained **YOLOv8n** (COCO, no fine-tuning) was run before and after enhancement. A person counts as found if a detection overlaps the annotation with IoU ≥ 0.5.

![YOLO detections: original vs. best LOL pipeline vs. CLAHE](results/yolo_detections.png)
*Green: annotated persons. Red: YOLO detections.*

| Variant (52 test frames, 149 persons) | Recall | Precision | F1 |
|---|---|---|---|
| Original | 0.604 | 0.891 | 0.720 |
| Best pipeline for image quality (LOL) | 0.463 | 0.972 | – |
| **Best pipeline for detection: NLM(3) → gamma 0.6** | **0.624** | **0.912** | **0.741** |

- **The pipeline with the best PSNR/SSIM hurts detection** (recall 0.60 → 0.46). The main cause is strong global brightening, which flattens the contrast between people and background.
- A second search, **scored on detection F1** and run on LLVIP training frames, found that **gentle** processing (mild denoising + mild gamma) slightly improves detection on the test frames: 3 more people found, with fewer false detections.

**Main takeaway:** the best enhancement depends on the goal. An image that looks better to humans (or scores better on PSNR/SSIM) is not necessarily better for a detector, so the pipeline should be tuned on the metric of the task it serves.

## Limitations

- Classical methods cannot restore colour information that is almost absent in very dark images: results are bright but often washed out.
- The LLVIP evaluation uses 52 frames and 149 persons, so small differences (1–3 people) are not statistically reliable.
- LLVIP was annotated on infrared images, so some annotated people are barely visible in the colour frames.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then open the notebook and run all cells. The pipeline searches in sections 10 and 13 take a few minutes; section 13.2 additionally needs the full LLVIP training split (path set at the top of that cell).

## Tools

Python, OpenCV, NumPy, scikit-image, Matplotlib, Ultralytics (YOLOv8).
