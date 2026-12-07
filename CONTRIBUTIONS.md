# CONTRIBUTIONS

Team 11, CS 117. Our code is in `cs117_project/`. No upstream `transformers` source files are modified.
Original repository: https://github.com/huggingface/transformers

| File | Why |
|---|---|
| `cs117_project/smoke_test.py` | Loads CLIP, SigLIP, DINOv2 from the Hub and embeds one image, to verify the fork installs and runs. |
| `cs117_project/collect_images.py` | Downloads CC-licensed bike images per type from Wikimedia Commons (+ Openverse top-up) into `data/review_view/<class>/unreviewed/`, recording source, license and author in `data/manifest_raw.csv`. |
| `cs117_project/collect_web.py` | Same, from Bing image search (Google's crawler is broken); records each image's URL and domain. |
| `cs117_project/make_splits.py` | Takes the hand-reviewed images in `data/raw/<class>/`, caps images per photographer/domain, removes near-duplicates (dHash), and fixes the test / few-shot-pool split in `data/splits.csv`; with `--folds 4`, assigns group-aware cross-validation folds in `data/folds.csv`. |
| `cs117_project/common.py` | Shared constants: classes, fixed zero-shot prompt, model IDs, paths, run provenance. |
| `cs117_project/embed.py` | Embeds every split image with each frozen model and caches the features. |
| `cs117_project/evaluation.py` | Loads cached features per split; top-1 accuracy with bootstrap CI, per-class accuracy, confusion matrix. |
| `cs117_project/baselines.py` | Random-guess and zero-shot CLIP/SigLIP baselines -> `results/baseline_test.json` or `baseline_cv.json` (`--cv`). |
| `cs117_project/fewshot.py` | k-shot logistic-regression sweep over models, shots and seeds -> `results/fewshot_test.json` or `fewshot_cv.json` (`--cv`). |
| `cs117_project/plot_results.py` | Accuracy-vs-shots curve -> `results/fewshot_curve.png` or `fewshot_cv_curve.png` (`--cv`). |
| `cs117_project/data/manifest_raw.csv` | Every downloaded image with its source URL and license, so the dataset can be rebuilt. |
| `cs117_project/data/raw/` | The dataset: hand-reviewed images, one folder per bike type. |
| `cs117_project/data/review_view/` | Candidates not in the dataset (`reject/`, `unreviewed/`), kept so decisions can be revisited. |
| `cs117_project/data/splits.csv` | The frozen split (test / pool / phone). |
| `cs117_project/data/folds.csv` | 4-fold cross-validation assignment (stratified by class, grouped by photographer). |
| `cs117_project/data/manual_sources.csv` | URL and photographer (`author`) for every hand-added image. |
| `cs117_project/data/labeling_criteria.md` | One-line rule per bike type and the reject reasons. |
| `results/*` | Saved outputs behind every reported number: `*_test.json` / `fewshot_curve.png` (single check-in split), `*_cv.json` / `fewshot_cv_curve.png` (4-fold CV). |
| `README.md` | Project overview, setup, results. |
| `requirements.txt` | Pinned dependencies. |
| `cs117_project/NOTES.md` | Dated project log: what we did, what broke and how we fixed it, open to-dos, and the AI-tool use disclosure / mistake log. |
| `cs117_project/KFOLD_PLAN.md` | Plan for the group-aware 4-fold cross-validation. |
| `CONTRIBUTIONS.md` | This file. |


# TEAM MEMBERS AND GITHUB ACCOUNTS

| Member | GitHub username(s) | Git author name in commits |
|---|---|---|
| Justin Le | `Jainormus`, `TCPJMan` | `Justin` |
| Brian Both | `BrianBoth` | `Brian Both` |
| Michael Ip | `05mip` | `Michael Ip` |
| Anish Katta | `AnishKatta` | `Anish Katta` |

Justin Le committed from two accounts (`Jainormus` and `TCPJMan`), both under the author name `Justin`.
The cross-validation commits `647e295`, `254fdc2` and `9b32004` are Justin Le's.

# CONTRIBUTIONS BY MEMBER (with commits)

**Michael Ip (`05mip`)**
- `a989353`: set up the fork and `cs117_project/` (smoke test, contributions file, project log `NOTES.md`).
- `35ece89`: dataset tooling, hand-review workflow, splits, and the embedding / baseline / few-shot pipeline.
- `142cc29`: added the hand-reviewed bike image dataset; pipeline reads images from `data/raw`.
- `f37f9e6`: final check-in run using all hand-reviewed images; refreshed splits and results.

**Justin Le (`Jainormus` / `TCPJMan`)**
- `0c38b5a`: added 30 BMX and 30 hybrid images.
- `647e295`: added the photographer (`author`) column to `manual_sources.csv` so manual images are grouped by author.
- `254fdc2`: added group-aware 4-fold cross-validation (`make_splits.py --folds 4`, `KFOLD_PLAN.md`).
- `9b32004`: ran 4-fold CV (zero-shot and 1-32 shot), results in `results/*_cv.json`, logged in `NOTES.md`.
- `b2033c0`: added the presentation reading assignments.
- Restored `NOTES.md` and `KFOLD_PLAN.md` to the repository and added GitHub usernames to this file.
- Prepared the submission: restructured `README.md`, added `requirements.txt`, moved `README.md`, `CONTRIBUTIONS.md` and `results/` to the top level, and tested every command from a fresh copy.

**Brian Both (`BrianBoth`)**
- `6e42de6`: wrote the project `README.md`.
- `e931db5`: added 25 road bike images (with sources in `manual_sources.csv`) and updated the README.
- `cd33ee2`: renamed `CONTRIBUTION.md` to `CONTRIBUTIONS.md` and added the code map to the README.
- `87b3d6f`: updated the README results with the rerun numbers.

**Anish Katta (`AnishKatta`)**
- `d95d384`: moved 4 tandem and mountain bike images from the reject folders into the dataset.
- `86fb353`: moved two recumbent tandems into the tandem class.
- `7863bef`: regenerated `data/folds.csv` with the 25 new road images.
- `318e36c`: reran cross-validation on the updated folds (`baseline_cv.json`, `fewshot_cv.json`, `fewshot_cv_curve.png`).

# PRESENTATION READINGS
Michael Ip - 2, 5
Brian Both - 6, 7
Justin Le - 4
Anish Katta - 1, 3