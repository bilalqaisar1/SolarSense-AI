"""Backbone factory (timm). Any timm model name works, e.g. efficientnet_b0, convnext_tiny, vit_small_patch14_dinov2."""
import timm
from timm.data import resolve_data_config
from torch import nn


def create_classifier(backbone: str, num_classes: int, pretrained: bool = True, **model_kwargs) -> nn.Module:
    """model_kwargs go to timm, e.g. img_size=224 for ViTs whose pretrained default differs."""
    return timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes, **model_kwargs)


def data_config(model: nn.Module) -> dict:
    """Input size and normalisation the backbone was pretrained with."""
    cfg = resolve_data_config({}, model=model)
    return {"img_size": int(cfg["input_size"][-1]), "mean": list(cfg["mean"]), "std": list(cfg["std"])}
