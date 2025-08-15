"""
Simple image data pipeline:
- Reads class folders from data/raw/<class>/*.jpg|png
- Splits into train/val (stratified if possible)
- Writes resized copies into data/processed/train|val/<class>/

Designed to be used by DVC stage `preprocess` in dvc.yaml
"""

from pathlib import Path
from typing import Optional, Sequence, Tuple, TypeVar
import random
import shutil

from PIL import Image

T = TypeVar("T")


# Try to import sklearn splitter, but keep our own wrapper to satisfy type checkers
_sk_split = None
try:
    from sklearn.model_selection import train_test_split as _sk_split  # type: ignore
except Exception:  # optional dependency at runtime
    _sk_split = None


def _split(
    idxs: Sequence[T],
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: Optional[Sequence] = None,
) -> Tuple[list[T], list[T]]:
    if _sk_split is not None:
        train, val = _sk_split(
            list(idxs), test_size=test_size, random_state=random_state, stratify=stratify, shuffle=True
        )
        return list(train), list(val)
    rng = random.Random(random_state)
    idxs = list(idxs)
    if stratify is None:
        rng.shuffle(idxs)
        n_val = int(round(len(idxs) * test_size))
        return (idxs[:-n_val] if n_val else idxs, idxs[-n_val:] if n_val else [])
    from collections import defaultdict

    by_label = defaultdict(list)
    for i, lbl in zip(idxs, stratify):
        by_label[lbl].append(i)
    train, val = [], []
    for arr in by_label.values():
        rng.shuffle(arr)
        n_val_c = max(1, int(round(len(arr) * test_size))) if len(arr) > 0 else 0
        val.extend(arr[:n_val_c])
        train.extend(arr[n_val_c:])
    return train, val


def is_image(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tiff"}


def validate_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
IMG_SIZE = (32, 32)


def process_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        img = img.convert("RGB")
        img = img.resize(IMG_SIZE)
        img.save(dst)


def run(raw_dir: Path = RAW_DIR, out_dir: Path = PROC_DIR, val_size: float = 0.2) -> None:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data folder not found: {raw_dir}")

    images = [p for p in raw_dir.rglob("*") if p.is_file() and is_image(p)]
    if not images:
        out_dir.mkdir(parents=True, exist_ok=True)
        print("No raw images found; created processed dir.")
        return

    labels = [p.parent.name for p in images]
    train_idx, val_idx = _split(range(len(images)), test_size=val_size, random_state=42, stratify=labels)

    # Clean processed dir
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)

    for i in train_idx:
        src = images[i]
        cls = src.parent.name
        dst = out_dir / "train" / cls / src.name
        process_image(src, dst)

    for i in val_idx:
        src = images[i]
        cls = src.parent.name
        dst = out_dir / "val" / cls / src.name
        process_image(src, dst)

    print(f"Data processed into {out_dir}")


if __name__ == "__main__":
    run()
