import os
import shutil
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

IMG_SIZE = (32, 32)

def process_image(src: Path, dst: Path):
	dst.parent.mkdir(parents=True, exist_ok=True)
	with Image.open(src) as img:
		img = img.convert("RGB")
		img = img.resize(IMG_SIZE)
		img.save(dst)

def main():
	if not RAW_DIR.exists():
		raise FileNotFoundError(f"Raw data folder not found: {RAW_DIR}")

	images = [p for p in RAW_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
	if not images:
		PROC_DIR.mkdir(parents=True, exist_ok=True)
		print("No raw images found; created processed dir.")
		return

	labels = [p.parent.name for p in images]
	train_idx, val_idx = train_test_split(range(len(images)), test_size=0.2, random_state=42, stratify=labels)

	# Clean processed dir
	if PROC_DIR.exists():
		shutil.rmtree(PROC_DIR)
	(PROC_DIR / "train").mkdir(parents=True, exist_ok=True)
	(PROC_DIR / "val").mkdir(parents=True, exist_ok=True)

	for i in train_idx:
		src = images[i]
		cls = src.parent.name
		dst = PROC_DIR / "train" / cls / src.name
		process_image(src, dst)

	for i in val_idx:
		src = images[i]
		cls = src.parent.name
		dst = PROC_DIR / "val" / cls / src.name
		process_image(src, dst)

	print("Data processed into", PROC_DIR)

if __name__ == "__main__":
	main()
