# CS117 Final Project, Team 11: Few-shot bike type classification

Fork of [huggingface/transformers](https://github.com/huggingface/transformers). Our code is in `cs117_project/`; the original README is `README_transformers.md`.

## Summary

We test how well frozen CLIP, SigLIP and DINOv2 embeddings classify 7 similar bike types, using 487 hand-reviewed images. We compare zero-shot prompts with logistic regression trained on 1 to 32 examples per class, under group-aware 4-fold cross-validation. Zero-shot SigLIP reaches 95.4% top-1 accuracy, which no model beats even with 32 examples per class.

## Code map

All files below are ours. No transformers source files were changed.

| Path | What it does |
| --- | --- |
| `cs117_project/common.py` | Shared settings: classes, zero-shot prompt, model IDs, paths |
| `cs117_project/smoke_test.py` | Checks that the three models load and run |
| `cs117_project/collect_images.py` | Downloads candidate images from Wikimedia Commons and Openverse |
| `cs117_project/collect_web.py` | Downloads candidate images from Bing |
| `cs117_project/make_splits.py` | Removes near-duplicates and writes the 4-fold split (`data/folds.csv`) or the check-in split (`data/splits.csv`) |
| `cs117_project/embed.py` | Computes and caches frozen image and text embeddings |
| `cs117_project/evaluation.py` | Accuracy, bootstrap CI, per-class accuracy, confusion matrix |
| `cs117_project/baselines.py` | Random and zero-shot baselines |
| `cs117_project/fewshot.py` | k-shot logistic regression sweep and per-fold model ranking |
| `cs117_project/plot_results.py` | Accuracy-vs-shots plot |
| `cs117_project/data/raw/` | The dataset, one folder per class |
| `cs117_project/data/review_view/` | Rejected and unreviewed candidates |
| `cs117_project/data/labeling_criteria.md` | Labeling rule for each class |
| `cs117_project/data/manifest_raw.csv`, `manual_sources.csv` | Source URL, license and author of every image |
| `cs117_project/data/folds.csv` | 4-fold assignment, grouped by photographer |
| `cs117_project/data/splits.csv` | Check-in single split |
| `cs117_project/NOTES.md`, `KFOLD_PLAN.md` | Project log and cross-validation plan |
| `results/` | Saved outputs for every reported result |

## Borrowed code, models, and data

- [huggingface/transformers](https://github.com/huggingface/transformers), forked at commit [`95bafdcc`](https://github.com/huggingface/transformers/commit/95bafdcccfffe17ec383999fc39273867b11385e): loads the pretrained models (`AutoModel`, `AutoProcessor`). Unmodified.
- Models from the Hugging Face Hub, used frozen: [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16), [SigLIP B/16](https://huggingface.co/google/siglip-base-patch16-224), [DINOv2-B](https://huggingface.co/facebook/dinov2-base).
- Libraries: [PyTorch](https://pytorch.org/) (models), [scikit-learn](https://scikit-learn.org/) (logistic regression, fold assignment), [NumPy](https://numpy.org/), [Pillow](https://python-pillow.org/), [matplotlib](https://matplotlib.org/), [requests](https://requests.readthedocs.io/) and [icrawler](https://github.com/hellock/icrawler) (image download).
- Images from [Wikimedia Commons](https://commons.wikimedia.org/), [Openverse](https://openverse.org/), [Bing image search](https://www.bing.com/images) and other web pages; sources listed per image in `manifest_raw.csv` and `manual_sources.csv`.
- **AI tools:** Claude Code was used under team direction to help write `smoke_test.py` and `CONTRIBUTIONS.md` (see `NOTES.md` for details).

## Setup and experiments

Run from the repository root with Python 3.12. A GPU is optional.

```bash
git clone https://github.com/05mip/transformers.git
cd transformers
pip install -r requirements.txt
python cs117_project/smoke_test.py
```

The dataset is committed. Models download from the Hugging Face Hub on first run.

**Final results (4-fold CV).** Run in order; all steps together take about 5 minutes on a CPU.

```bash
python cs117_project/embed.py
python cs117_project/baselines.py --cv
python cs117_project/fewshot.py --cv --shots 1 2 4 8 16 32
python cs117_project/plot_results.py --cv
```

**Check-in results (single split).** After `embed.py`:

```bash
python cs117_project/baselines.py
python cs117_project/fewshot.py --shots 1 2 4 8 16
python cs117_project/plot_results.py
```

**Optional:** `make_splits.py --folds 4 --max-per-source 15` recreates `folds.csv`; `collect_images.py` and `collect_web.py` re-download candidate images.

These commands overwrite `results/`; restore with `git checkout -- results`.

## Results

Reruns on other hardware may differ by up to about 0.6 points.

| Result | Produced by | Saved output |
| --- | --- | --- |
| Check-in baseline: zero-shot CLIP 69.3%, SigLIP 95.7% | `baselines.py` | `results/baseline_test.json` |
| Check-in k-shot curve | `fewshot.py --shots 1 2 4 8 16`, `plot_results.py` | `results/fewshot_test.json`, `results/fewshot_curve.png` |
| Baseline table (below) | `baselines.py --cv` | `results/baseline_cv.json` |
| k-shot table (below) and per-fold ranking | `fewshot.py --cv --shots 1 2 4 8 16 32` | `results/fewshot_cv.json` |
| Accuracy-vs-shots plot | `plot_results.py --cv` | `results/fewshot_cv_curve.png` |

All scripts are in `cs117_project/` and need `embed.py` run first.

**Baseline**, pooled over all 487 images:

| Method | Top-1 (%) | 95% CI | Balanced acc. (%) |
| --- | --- | --- | --- |
| Random guess | 14.3 | - | 14.3 |
| Zero-shot CLIP | 68.8 | 64.9-72.7 | 69.0 |
| Zero-shot SigLIP | 95.5 | 93.6-97.3 | 95.6 |

**Top-1 accuracy (%) vs. examples per class**, mean ± std over 4 folds x 5 draws. Shot 0 is zero-shot, averaged per fold, so it differs slightly from the pooled baseline.

| Shots | 0 | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CLIP | 68.9 ± 3.6 | 47.8 ± 7.7 | 51.5 ± 7.7 | 63.4 ± 7.2 | 74.5 ± 5.3 | 78.5 ± 2.4 | 80.6 ± 2.8 |
| SigLIP | 95.4 ± 2.3 | 72.7 ± 6.3 | 77.8 ± 6.9 | 87.4 ± 5.8 | 92.4 ± 4.0 | 95.2 ± 2.7 | 95.2 ± 3.0 |
| DINOv2 | - | 43.1 ± 6.7 | 42.8 ± 6.9 | 59.1 ± 7.8 | 69.0 ± 6.5 | 77.8 ± 2.7 | 82.7 ± 2.6 |
