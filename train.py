import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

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


def train_one_epoch(model, train_loader, criterion, optimizer, device, data_source):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for batch in tqdm(train_loader, desc="Training"):
        images, labels = get_images_and_labels(batch, data_source)

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    average_loss = total_loss / len(train_loader)
    accuracy = correct / total * 100

    return average_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="Train MNIST model")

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

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Using data source: {args.data_source}")
    print(f"Using model: {args.model}")

    train_loader = get_loader(
        data_source=args.data_source,
        split="train",
        batch_size=args.batch_size
    )

    model = get_model(args.model).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(args.epochs):
        loss, accuracy = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            data_source=args.data_source
        )

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Loss: {loss:.4f} "
            f"Train Accuracy: {accuracy:.2f}%"
        )

    checkpoint_path = f"checkpoints/{args.data_source}_{args.model}.pth"
    torch.save(model.state_dict(), checkpoint_path)

    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()