"""Week 2 baseline model. It follows the architecture table in the Week 2 brief, Section 8."""
from torch import nn


class SimpleCNN(nn.Module):
    """Baseline 2: two conv blocks and one dense layer, 128x128 RGB input."""

    def __init__(self, n_classes=4, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 64x64x32
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 32x32x64
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 32 * 32, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_classes),   # softmax is applied inside the loss
        )

    def forward(self, x):
        return self.classifier(self.features(x))
