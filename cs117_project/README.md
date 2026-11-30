# CS117 Final Project – Team 11

## Few-shot bike type classification

This project measures how well frozen image models distinguish 7 visually similar bike types: road, mountain, cruiser, BMX, tricycle, tandem and hybrid.

For each model, we train a logistic regression classifier on its image embeddings using a small number of labeled examples per class (0, 1, 2, 4, 8, 16 or 32) and measure how accuracy changes as more examples are added. We also test whether the ranking of the models is consistent across different train/test splits.

**Models:** CLIP ViT-B/16, SigLIP B/16 and DINOv2-B, all frozen (no fine-tuning).

**Metric:** top-1 accuracy under 4-fold cross-validation. Each image is tested exactly once, and results are reported as mean ± std over 4 folds × 5 random draws of the training examples. Balanced accuracy (the mean of the per-class accuracies) is reported as well.

All project code is in `cs117_project/`. No files from the original transformers library were modified.

- Fork: https://github.com/05mip/transformers
- Original repository: https://github.com/huggingface/transformers

---

## Setup

All commands are run from the repository root (the `transformers/` folder). Python 3.12 is recommended.

```bash
pip install -e .
pip install torch numpy pillow scikit-learn matplotlib requests icrawler
```

The first command installs this fork of transformers (results were produced with version 5.21.0.dev0).

To verify the installation:

```bash
python cs117_project/smoke_test.py
```

This loads all three models and embeds a single test image.

A GPU is optional. Without one, the embedding step runs on the CPU and takes longer.

---

## Code map

```
cs117_project/
├── README.md            this file: setup, code map, how to reproduce, results
├── CONTRIBUTIONS.md      what each file does
├── common.py            shared settings: classes, zero-shot prompt, model IDs, paths
├── smoke_test.py        checks that CLIP, SigLIP and DINOv2 load and run
│
├── collect_images.py    [1] download candidate images from Wikimedia Commons and Openverse
├── collect_web.py       [1] download candidate images from Bing
├── make_splits.py       [2] remove near-duplicates, cap images per photographer, assign 4 folds
├── embed.py             [3] compute frozen image and text features (the models come from transformers)
├── baselines.py         [4] random-guess and zero-shot baselines
├── fewshot.py           [4] k-shot logistic regression sweep (1 to 32 shots)
├── evaluation.py        [5] accuracy, bootstrap confidence intervals, confusion matrices
├── plot_results.py      [5] accuracy-vs-shots plot
│
├── data/
│   ├── raw/<class>/            the dataset: hand-reviewed images, one folder per bike type
│   ├── review_view/<class>/    candidates not in the dataset (reject/, unreviewed/)
│   ├── labeling_criteria.md    rule for each bike type, used during hand review
│   ├── manifest_raw.csv        source URL, license and author of every downloaded image
│   ├── manual_sources.csv      source URL and photographer of every hand-added image
│   ├── folds.csv               4-fold cross-validation assignment (used for all reported results)
│   └── splits.csv              earlier single test split
│
└── results/                    saved outputs behind every reported number (*_cv.json, *_test.json, plots)
```

Numbers in brackets are the pipeline steps on slide 3 of our presentation:
[1] image collection and manual verification → [2] near-duplicate removal and group-aware split → [3] frozen features → [4] zero-shot and k-shot classifiers → [5] evaluation over 4 folds × 5 draws.

Every file in `cs117_project/` was written by our team, and no file outside it was modified. From the original repository we use only the Hugging Face `transformers` model classes (`AutoModel`, `AutoProcessor`) and pretrained weights, loaded in `embed.py`.

---

## Reproducing the results

The dataset (`data/raw/`) and fold assignments (`data/folds.csv`) are included in the repository. Step 1 recreates the committed `data/folds.csv` exactly, so it can be skipped. The "Rebuilding the dataset" section is only needed to collect the images again from scratch.

**1. Create the folds (optional)**

```bash
python cs117_project/make_splits.py --folds 4 --max-per-source 15
```

Writes `data/folds.csv`: 487 images in 4 folds, identical to the committed file.

**2. Compute embeddings**

```bash
python cs117_project/embed.py
```

Saves features to `features/` (not committed).

**3. Run the baselines (random guess and zero-shot)**

```bash
python cs117_project/baselines.py --cv
```

Writes `results/baseline_cv.json`.

**4. Run the few-shot experiments**

```bash
python cs117_project/fewshot.py --cv --shots 1 2 4 8 16 32
```

Writes `results/fewshot_cv.json`.

**5. Make the plot**

```bash
python cs117_project/plot_results.py --cv
```

Writes `results/fewshot_cv_curve.png`.

**Note:** steps 3-5 overwrite the committed results files, and step 1 overwrites `data/folds.csv`. To restore the committed versions after a test run:

```bash
git checkout -- cs117_project/data/folds.csv cs117_project/results
```

### Rebuilding the dataset (optional)

```bash
python cs117_project/collect_images.py   # Wikimedia Commons + Openverse
python cs117_project/collect_web.py      # Bing image search
```

New images are saved to `data/review_view/<class>/unreviewed/`. Each image is reviewed by hand against `data/labeling_criteria.md`, and accepted images are moved into `data/raw/<class>/`.

### Older single-split results

Before moving to cross-validation, the project used a single fixed test split (20 images per class). Those results are saved in `results/*_test.json` and `results/fewshot_curve.png`, and can be reproduced by running the same scripts without `--cv`:

```bash
python cs117_project/make_splits.py --n-test 20
python cs117_project/baselines.py
python cs117_project/fewshot.py --shots 1 2 4 8 16
python cs117_project/plot_results.py
```

---

## Results

### Baseline

The baseline is zero-shot CLIP, which uses no labeled examples, only the text prompt "a photo of a {bike type}." It was evaluated on all 487 images.

| Method           | Top-1 (%) | 95% CI    | Balanced acc. (%) |
| ---------------- | --------- | --------- | ----------------- |
| Random guess     | 14.3      | –         | 14.3              |
| Zero-shot CLIP   | 68.8      | 64.9–72.7 | 69.0              |
| Zero-shot SigLIP | 95.5      | 93.6–97.3 | 95.6              |

Source: `results/baseline_cv.json`

### Accuracy vs. number of labeled examples

Top-1 accuracy (%), mean ± std. The 0-shot column uses the zero-shot prompt; DINOv2 has no text encoder and therefore no 0-shot result.

| Shots per class | 0          | 1          | 2          | 4          | 8          | 16         | 32         |
| --------------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
| CLIP            | 68.9 ± 3.6 | 47.8 ± 7.7 | 51.5 ± 7.7 | 63.4 ± 7.2 | 74.5 ± 5.3 | 78.5 ± 2.4 | 80.6 ± 2.8 |
| SigLIP          | 95.4 ± 2.3 | 72.7 ± 6.3 | 77.8 ± 6.9 | 87.4 ± 5.8 | 92.4 ± 4.0 | 95.2 ± 2.7 | 95.2 ± 3.0 |
| DINOv2          | –          | 43.1 ± 6.7 | 42.8 ± 6.9 | 59.1 ± 7.8 | 69.0 ± 6.5 | 77.8 ± 2.7 | 82.7 ± 2.6 |

Source: `results/fewshot_cv.json`; plot: `results/fewshot_cv_curve.png`. The JSON files also include per-class accuracy, confusion matrices and per-fold model rankings.

---

## Data

- 539 hand-reviewed images across 7 classes, stored in `data/raw/<class>/`
- 487 images are used after removing near-duplicates and limiting each photographer to 15 images per class (including 25 road images added on Nov 18)
- Folds are grouped by photographer, so images from the same photographer never appear in both training and test
- Sources are recorded for every image: URL, license and author in `data/manifest_raw.csv` (downloaded images), and URL and photographer in `data/manual_sources.csv` (manually added images)

---

## External resources

**Models (from Hugging Face):**

- CLIP: [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16)
- SigLIP: [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)
- DINOv2: [facebook/dinov2-base](https://huggingface.co/facebook/dinov2-base)

**Image sources:** Wikimedia Commons, Openverse, Bing image search (via `icrawler`) and manually selected web images

**Libraries:** PyTorch, transformers, scikit-learn (logistic regression), matplotlib

---

## Files

See `CONTRIBUTIONS.md` for a description of each file.
