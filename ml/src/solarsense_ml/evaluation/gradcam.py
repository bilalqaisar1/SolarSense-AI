"""Grad-CAM for timm CNN backbones (EfficientNet, ConvNeXt, ResNet): where did the model look?"""
import numpy as np
import torch
from torch import nn


def grad_cam(model: nn.Module, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Heatmap over the last feature map for one image x [1,3,H,W]; values in [0, 1]."""
    model.eval()
    with torch.enable_grad():
        feats = model.forward_features(x)
        logits = model.forward_head(feats)
        # autograd.grad touches no parameter .grad: safe when API threads share one model
        (grad,) = torch.autograd.grad(logits[0, class_idx], feats)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feats).sum(dim=1))[0].detach()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam.cpu().numpy()
