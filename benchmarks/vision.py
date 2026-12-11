"""Pinned Meta-Dataset class splits and deterministic 5-way 5-shot episodes."""

import hashlib
import io
import json
from pathlib import Path
import random
import zipfile

import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
WAY, SHOT, QUERY = 5, 5, 15
RESOLUTION = 14


def _verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Archive digest mismatch for {path}")


def _pixels(image):
    gray = ImageOps.invert(image.convert("L"))
    small = gray.resize((RESOLUTION, RESOLUTION), Image.Resampling.BOX)
    return torch.tensor(list(small.tobytes()), dtype=torch.float32).div_(255)


def load_omniglot(root, split, *, allow_test=False):
    """Read only the requested split and keep its alphabet hierarchy."""
    if split == "test" and not allow_test:
        raise PermissionError("Test data require a frozen evaluation")
    if split not in {"train", "valid", "test"}:
        raise ValueError(f"Unknown class split {split}")
    spec = json.loads((ROOT / "protocol.json").read_text())["omniglot"]
    archive = "images_evaluation" if split == "test" else "images_background"
    path = Path(root) / f"{archive}.zip"
    _verify(path, spec["sha256"][archive])
    validation = set(spec["validation_alphabets"])
    groups = {}
    with zipfile.ZipFile(path) as images:
        for name in sorted(images.namelist()):
            parts = name.split("/")
            if len(parts) != 4 or parts[0] != archive or not name.endswith(".png"):
                continue
            _, alphabet, character, _ = parts
            if split != "test" and ((alphabet in validation) != (split == "valid")):
                continue
            with Image.open(io.BytesIO(images.read(name))) as image:
                groups.setdefault(alphabet, {}).setdefault(character, []).append(_pixels(image))
    alphabets, classes = spec["split_counts"][split]
    if len(groups) != alphabets or sum(map(len, groups.values())) != classes:
        raise ValueError("Omniglot split does not match the pinned Meta-Dataset split")
    if any(len(images) != SHOT + QUERY for g in groups.values() for images in g.values()):
        raise ValueError("Expected 20 drawings per Omniglot character")
    return {a: {c: torch.stack(x) for c, x in chars.items()} for a, chars in groups.items()}


def make_episode(groups, seed, episode_id, *, shot=SHOT, query=QUERY):
    """Sample one alphabet, then classes and disjoint images without replacement."""
    rng = random.Random(f"{seed}:{episode_id}")
    eligible = sorted(a for a, chars in groups.items()
                      if sum(len(x) >= shot + query for x in chars.values()) >= WAY)
    alphabet = rng.choice(eligible)
    chars = groups[alphabet]
    chosen = rng.sample(sorted(c for c, x in chars.items() if len(x) >= shot + query), WAY)
    support, queries, image_indices = [], [], []
    for character in chosen:
        images = chars[character]
        indices = rng.sample(range(len(images)), shot + query)
        support.append(images[indices[:shot]])
        queries.append(images[indices[shot:]])
        image_indices.append(indices)
    labels = torch.eye(WAY)
    return (torch.cat(support), labels.repeat_interleave(shot, dim=0),
            torch.cat(queries), labels.repeat_interleave(query, dim=0),
            {"alphabet": alphabet, "classes": chosen, "indices": image_indices})


def load_aircraft(root, split_file, split, *, allow_test=False):
    """Read aircraft crops grouped by the pinned Meta-Dataset variant split."""
    if split == "test" and not allow_test:
        raise PermissionError("Test data require a frozen evaluation")
    spec = json.loads((ROOT / "protocol.json").read_text())["aircraft"]
    _verify(Path(split_file), spec["split_sha256"])
    classes = json.loads(Path(split_file).read_text())[split]
    if len(classes) != spec["split_counts"][split]:
        raise ValueError("Unexpected number of Aircraft classes")
    data = Path(root) / "data"
    boxes = {}
    for row in (data / "images_box.txt").read_text().splitlines():
        image, *coordinates = row.split()
        boxes[image] = tuple(map(int, coordinates))
    groups = {variant: [] for variant in sorted(classes)}
    for partition in ("trainval", "test"):
        pairs = (data / f"images_variant_{partition}.txt").read_text().splitlines()
        for row in sorted(pairs):
            name, variant = row.split(maxsplit=1)
            if variant in groups:
                with Image.open(data / "images" / f"{name}.jpg") as image:
                    groups[variant].append(_pixels(image.crop(boxes[name])))
    if any(len(images) < SHOT + QUERY for images in groups.values()):
        raise ValueError("Insufficient Aircraft images for fixed support/query counts")
    return {"aircraft": {klass: torch.stack(images) for klass, images in groups.items()}}
