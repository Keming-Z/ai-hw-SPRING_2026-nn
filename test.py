import argparse
import os

import torch

from data import get_loader
from models import get_model


def get_images_and_labels(batch, data_source):
    if data_source == "torchvision":
        images, labels = batch
        return images, labels

    if data_source == "huggingface":
        images = batch["image"]
        labels = batch["label"]
        return images, labels

    raise ValueError("Invalid data source")


def evaluate(model, test_loader, device, data_source):
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for batch in test_loader:
            images, labels = get_images_and_labels(batch, data_source)

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total * 100
    return accuracy


def main():
    parser = argparse.ArgumentParser(description="Test MNIST model")

    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=["mlp", "cnn", "transformer"]
    )

    parser.add_argument(
        "--data_source",
        type=str,
        default="torchvision",
        choices=["torchvision", "huggingface"]
    )

    parser.add_argument(
        "--augmentation",
        type=str,
        default="none",
        choices=["none", "rotation", "shift"]
    )

    parser.add_argument("--batch_size", type=int, default=64)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_loader = get_loader(
        data_source=args.data_source,
        split="test",
        batch_size=args.batch_size,
        augmentation=args.augmentation
    )

    model = get_model(args.model).to(device)

    checkpoint_path = f"checkpoints/{args.data_source}_{args.model}.pth"

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            f"Train the model first."
        )

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    accuracy = evaluate(
        model=model,
        test_loader=test_loader,
        device=device,
        data_source=args.data_source
    )

    print(f"Data source: {args.data_source}")
    print(f"Model: {args.model}")
    print(f"Test augmentation: {args.augmentation}")
    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()