# data.py

import numpy as np
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class HuggingFaceMNISTDataset(Dataset):
    def __init__(self, split, augmentation="none"):
        self.dataset = load_dataset("ylecun/mnist", split=split)

        if augmentation == "none":
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])

        elif augmentation == "rotation":
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomRotation(15),
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])

        elif augmentation == "shift":
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.ToTensor(),
                transforms.Normalize((0.1307,), (0.3081,))
            ])

        else:
            raise ValueError("augmentation must be one of: none, rotation, shift")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]

        image = np.array(item["image"], dtype=np.uint8)

        if image.ndim == 1:
            image = image.reshape(28, 28)

        label = int(item["label"])

        image = self.transform(image)

        return {
            "image": image,
            "label": label
        }


def get_loader(data_source, split, batch_size, augmentation="none"):
    if data_source != "huggingface":
        raise ValueError("This data.py is HuggingFace-only. Use --data_source huggingface.")

    dataset = HuggingFaceMNISTDataset(
        split=split,
        augmentation=augmentation
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train")
    )