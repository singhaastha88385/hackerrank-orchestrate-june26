"""
data.py

CSV loading and lookups: claims, user history, evidence requirements, and
image loading/resizing.
"""

import csv
import os
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image


def load_csv(path: str) -> List[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_user_history(path: str) -> Dict[str, dict]:
    """Returns a dict keyed by user_id for O(1) lookup per claim."""
    rows = load_csv(path)
    return {r["user_id"]: r for r in rows}


def load_evidence_requirements(path: str) -> List[dict]:
    return load_csv(path)


def find_evidence_requirement(requirements: List[dict], claim_object: str) -> List[dict]:
    """
    Returns every evidence-requirement row relevant to this claim_object: the
    general "all" rows plus any rows specific to this object type.

    We deliberately don't try to guess the single best-matching issue family
    (e.g. "dent or scratch" vs "crack, broken, or missing part") here -- the
    model has the actual images and conversation to reason over and is in a
    better position to pick the relevant requirement than a keyword match on
    the conversation text would be. We just hand it all the relevant rules.
    """
    return [r for r in requirements if r["claim_object"] in ("all", claim_object)]


def get_image_ids(image_paths_field: str) -> Tuple[List[str], List[str]]:
    """'a/b/img_1.jpg;a/b/img_2.jpg' -> (['a/b/img_1.jpg', 'a/b/img_2.jpg'], ['img_1', 'img_2'])"""
    paths = [p.strip() for p in image_paths_field.split(";") if p.strip()]
    ids = [Path(p).stem for p in paths]
    return paths, ids


def load_and_resize_image(repo_root: str, rel_path: str, max_dim: int = 1024) -> Image.Image:
    """
    Loads an image and downsizes it if needed.

    image_paths in the CSVs (e.g. "images/test/case_001/img_1.jpg") are
    relative to the dataset/ folder, not the repo root -- the actual files
    live at <repo_root>/dataset/images/...

    Downsizing keeps per-image token cost predictable and request payloads
    well under the API's inline-data size limit, without losing the
    resolution needed to see dents, scratches, cracks, torn packaging, etc.
    """
    full_path = os.path.join(repo_root, "dataset", rel_path)
    img = Image.open(full_path)
    img = img.convert("RGB")
    if max(img.size) > max_dim:
        ratio = max_dim / max(img.size)
        new_size = (max(1, int(img.size[0] * ratio)), max(1, int(img.size[1] * ratio)))
        img = img.resize(new_size)
    return img
