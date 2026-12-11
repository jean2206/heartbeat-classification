"""ResNet-18 adapté aux cartes temps-fréquence des battements ECG."""

import torch
from torch import nn

from .preprocessing import CLASS_CODES


class ResidualBlock(nn.Module):
    """Deux convolutions 3 × 3 avec un raccourci identitaire ou projeté."""

    def __init__(self, in_channels, channels, stride=1):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs):
        return self.activation(self.branch(inputs) + self.shortcut(inputs))


class ECGResNet18(nn.Module):
    """Huit blocs résiduels et deux bandes de fréquence en sortie."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, (3, 5), stride=(1, 2), padding=(1, 2), bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            nn.Sequential(ResidualBlock(64, 64), ResidualBlock(64, 64)),
            nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128)),
            nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256)),
            nn.Sequential(ResidualBlock(256, 512, stride=2), ResidualBlock(512, 512)),
        )
        self.embedding = nn.Sequential(nn.AdaptiveAvgPool2d((2, 1)), nn.Flatten(start_dim=1))
        self.classifier = nn.Sequential(nn.Dropout(0.20), nn.Linear(1024, len(CLASS_CODES)))
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def encode(self, maps):
        return self.embedding(self.stages(self.stem(maps)))

    def forward(self, maps):
        return self.classifier(self.encode(maps))
