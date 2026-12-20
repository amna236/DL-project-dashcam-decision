"""Week 3 proposed model: transfer learning with EfficientNet-B0."""
import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


class ProposedModel(nn.Module):
    """Week 3: EfficientNet-B0, pretrained on ImageNet and fine-tuned on our crops."""

    def __init__(self, n_classes=4, dropout=0.3, pretrained=True):
        super().__init__()
        self.net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        self.net.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(1280, n_classes))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x + 1) / 2                             # [-1, 1] -> [0, 1]
        return self.net((x - self.mean) / self.std)  # ImageNet normalisation
