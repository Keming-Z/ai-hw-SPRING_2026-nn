import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


class TransformerEncoderMNIST(nn.Module):
    def __init__(self, patch_size=7, embed_dim=64, num_heads=4, num_layers=2):
        super().__init__()

        self.patch_size = patch_size
        self.num_patches = (28 // patch_size) ** 2
        self.patch_dim = patch_size * patch_size

        self.patch_embedding = nn.Linear(self.patch_dim, embed_dim)

        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim)
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            batch_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.classifier = nn.Linear(embed_dim, 10)

    def forward(self, x):
        batch_size = x.size(0)

        # x shape: [batch, 1, 28, 28]
        patches = x.unfold(2, self.patch_size, self.patch_size)
        patches = patches.unfold(3, self.patch_size, self.patch_size)

        # shape: [batch, 1, 4, 4, 7, 7]
        patches = patches.contiguous().view(
            batch_size,
            1,
            self.num_patches,
            self.patch_dim
        )

        patches = patches.squeeze(1)

        x = self.patch_embedding(patches)

        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self.position_embedding
        x = self.encoder(x)

        cls_output = x[:, 0]
        return self.classifier(cls_output)


def get_model(model_name):
    if model_name == "mlp":
        return MLP()

    if model_name == "cnn":
        return CNN()

    if model_name == "transformer":
        return TransformerEncoderMNIST()

    raise ValueError("model_name must be one of: mlp, cnn, transformer")