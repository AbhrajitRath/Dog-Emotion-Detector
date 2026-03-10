import torch
import torch.nn as nn
from torchvision import models


class DogEmotionModel(nn.Module):
    """
    EfficientNet-B0 backbone with a custom classification head
    for dog emotion recognition.
    """

    def __init__(self, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        # Load pretrained EfficientNet-B0
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        backbone = models.efficientnet_b0(weights=weights)

        # Freeze early layers (feature extractor)
        for name, param in backbone.named_parameters():
            if "features.0" in name or "features.1" in name:
                param.requires_grad = False

        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()  # Remove original head
        self.backbone = backbone

        # Custom classification head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.classifier(features)


def load_model(checkpoint_path: str, num_classes: int, device: torch.device) -> DogEmotionModel:
    """Load a saved model checkpoint."""
    model = DogEmotionModel(num_classes=num_classes)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model
