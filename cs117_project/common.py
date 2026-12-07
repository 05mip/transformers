"""Shared constants and helpers for the CS117 bike few-shot project."""
import csv
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
# THE DATASET: data/raw/<class>/ holds every image we use (hand-reviewed). Candidates not (yet) in the
# dataset live in data/review_view/<class>/{reject,unreviewed}/; move good ones into data/raw/<class>/.
RAW_DIR = DATA / "raw"
REVIEW_DIR = DATA / "review_view"
PHONE_DIR = DATA / "phone"          # our own phone photos: data/phone/<class>/*.jpg (test-only)
SPLITS = DATA / "splits.csv"        # committed: file,label,split (split = test | pool | phone)
FOLDS = DATA / "folds.csv"          # committed: file,label,source,fold (group-aware K-fold CV)
MANIFEST = DATA / "manifest_raw.csv"  # committed: source URL / license / author for every downloaded image
MANUAL_SOURCES = DATA / "manual_sources.csv"  # optional: filename,url for images added by hand
FEATURES = ROOT / "features"        # git-ignored embedding cache
REPO = ROOT.parent                  # repository root
RESULTS = REPO / "results"          # committed outputs (top-level results/)

# "folding" dropped 2026-11-16 (team decision to cut scope; often only recognizable by a fold hinge).
CLASSES = ["road", "mountain", "cruiser", "bmx", "tricycle", "tandem", "hybrid"]

# Zero-shot prompt, fixed BEFORE any test scoring (no prompt tuning on test data).
PROMPT_TEMPLATE = "a photo of a {}."
PROMPT_NAMES = {
    "road": "road bike", "mountain": "mountain bike", "cruiser": "cruiser bike", "bmx": "BMX bike",
    "tricycle": "tricycle", "folding": "folding bike", "hybrid": "hybrid bike", "tandem": "tandem bike",
}

MODELS = {  # short name -> Hub id. All ViT-B scale.
    "clip": "openai/clip-vit-base-patch16",
    "siglip": "google/siglip-base-patch16-224",
    "dinov2": "facebook/dinov2-base",
}
TEXT_MODELS = ("clip", "siglip")  # DINOv2 has no text encoder -> no zero-shot


def image_path(file):
    """splits.csv paths: "<class>/<name>" -> data/raw/<class>/<name>; "phone/..." -> data/phone/..."""
    return DATA / file if file.startswith("phone/") else RAW_DIR / file


def new_image_dir(label):
    """Where downloaders put new images (to be reviewed)."""
    d = REVIEW_DIR / label / "unreviewed"
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_splits(split=None):
    rows = list(csv.DictReader(SPLITS.open(newline="", encoding="utf-8")))
    return [r for r in rows if split is None or r["split"] == split]


def read_folds():
    rows = list(csv.DictReader(FOLDS.open(newline="", encoding="utf-8")))
    for r in rows:
        r["fold"] = int(r["fold"])
    return rows


def _rel(path):
    """Path relative to the repository root, so recorded commands work from any clone location."""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO).as_posix()
    except ValueError:
        return Path(path).as_posix()


def run_info():
    """Provenance stamped into every results file."""
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        commit = "unknown"
    import torch
    import transformers
    return {
        "command": "python " + " ".join([_rel(sys.argv[0])] + sys.argv[1:]),
        "git_commit": commit,
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT.parent).as_posix()}")
