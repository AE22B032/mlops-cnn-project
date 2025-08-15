import argparse
from pathlib import Path
from PIL import Image
import torch
from torchvision import transforms


def load_model(path: Path):
	model = torch.load(path, map_location="cpu")
	model.eval()
	return model


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument("image", type=Path)
	parser.add_argument("--model", type=Path, default=Path("models/latest_model.pt"))
	args = parser.parse_args()

	model = load_model(args.model)
	transform = transforms.Compose([
		transforms.Resize((32, 32)),
		transforms.ToTensor(),
	])

	img = Image.open(args.image).convert("RGB")
	tensor = transform(img).unsqueeze(0)
	with torch.no_grad():
		outputs = model(tensor)
		pred = outputs.argmax(dim=1).item()
	print(pred)


if __name__ == "__main__":
	main()
