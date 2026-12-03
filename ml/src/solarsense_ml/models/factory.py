"""Backbone factory (timm). Any timm model name works, e.g. efficientnet_b0, convnext_tiny, resnet18."""
import timm
from timm.data import resolve_data_config
from torch import nn


def create_classifier(backbone: str, num_classes: int, pretrained: bool = True) -> nn.Module:
    return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)


def data_config(model: nn.Module) -> dict:
    """Input size and normalisation the backbone was pretrained with."""
    cfg = resolve_data_config({}, model=model)
    return {"img_size": int(cfg["input_size"][-1]), "mean": list(cfg["mean"]), "std": list(cfg["std"])}
