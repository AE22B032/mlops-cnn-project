from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

from .model import SimpleCNN


def load_model(path: Path, num_classes: int = 10) -> torch.nn.Module:
	model: Optional[torch.nn.Module]
	try:
		model = torch.load(path, map_location="cpu")
		if isinstance(model, torch.nn.Module):
			return model.eval()
	except Exception:
		pass
	# Fallback to state dict load
	model = SimpleCNN(num_classes=num_classes)
	state = torch.load(path, map_location="cpu")
	model.load_state_dict(state)
	model.eval()
	return model


def preprocess(image: Image.Image) -> torch.Tensor:
	image = image.convert("RGB").resize((32, 32))
	x = torch.tensor(list(image.getdata()), dtype=torch.float32).view(1, 32, 32, 3)
	x = x.permute(0, 3, 1, 2) / 255.0
	return x


def main():
	parser = argparse.ArgumentParser(description="Predict image class")
	parser.add_argument("image", type=Path)
	parser.add_argument("--model", type=Path, default=Path("models/latest_model.pt"))
	args = parser.parse_args()

	model = load_model(args.model)
	with Image.open(args.image) as img:
		x = preprocess(img)
	with torch.no_grad():
		logits = model(x)
		pred = int(torch.argmax(logits, dim=1).item())
	print(pred)


if __name__ == "__main__":
	main()
