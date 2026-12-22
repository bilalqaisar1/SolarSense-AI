"""Grad-CAM for timm backbones: where did the model look?

CNNs (EfficientNet, ConvNeXt, ResNet) use the last feature map. ViTs (DINOv2) use the patch tokens entering the
last block: at the very end only the class token feeds the head, so patch tokens there get no gradient."""
import threading

import numpy as np
import torch
from torch import nn


def _cnn_cam(model: nn.Module, x: torch.Tensor, class_idx: int) -> torch.Tensor:
    feats = model.forward_features(x)
    logits = model.forward_head(feats)
    # autograd.grad touches no parameter .grad: safe when API threads share one model
    (grad,) = torch.autograd.grad(logits[0, class_idx], feats)
    return torch.relu((grad.mean(dim=(2, 3), keepdim=True) * feats).sum(dim=1))[0]


def _vit_cam(model: nn.Module, x: torch.Tensor, class_idx: int) -> torch.Tensor:
    me, seen = threading.get_ident(), []
    # keep only this thread's tensor: API threads may run the shared model at the same time
    hook = model.blocks[-1].register_forward_pre_hook(
        lambda _m, args: seen.append(args[0]) if threading.get_ident() == me else None)
    try:
        logits = model(x)
    finally:
        hook.remove()
    (grad,) = torch.autograd.grad(logits[0, class_idx], seen[0])
    p = model.num_prefix_tokens  # class (+ register) tokens come first
    tokens, grad = seen[0][0, p:], grad[0, p:]
    return torch.relu(tokens @ grad.mean(dim=0)).reshape(model.patch_embed.grid_size)


def grad_cam(model: nn.Module, x: torch.Tensor, class_idx: int) -> np.ndarray:
    """Heatmap for one image x [1,3,H,W] on the model's spatial grid; values in [0, 1]."""
    model.eval()
    with torch.enable_grad():
        cam_fn = _vit_cam if hasattr(model, "blocks") and hasattr(model, "num_prefix_tokens") else _cnn_cam
        cam = cam_fn(model, x, class_idx).detach()
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()
    return cam.cpu().numpy()
