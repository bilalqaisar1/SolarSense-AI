"""Turn a Grad-CAM map into a transparent PNG the frontend can lay over the uploaded photo."""
import io

import numpy as np
from matplotlib import colormaps
from PIL import Image

MAX_SIDE = 1024  # the browser stretches the overlay over the photo, so full resolution buys nothing
_LUT = np.uint8(colormaps["jet"](np.linspace(0, 1, 256))[:, :3] * 255)  # uint8 lookup: ~4 bytes/pixel
_DIM = (15, 23, 42, 110)  # dark tint over the margin the model never saw


def heatmap_overlay_png(heatmap: np.ndarray, size: tuple[int, int],
                        box: tuple[int, int, int, int] | None = None) -> bytes:
    """RGBA PNG with the aspect ratio of `size` (W, H), longest side at most MAX_SIDE.

    Jet colours with alpha 0.55 * heat inside `box` (the crop the model saw, in `size` pixels; default: the whole
    image). Outside the box the overlay is a flat dim tint.
    """
    w, h = size
    k = min(1.0, MAX_SIDE / max(w, h))
    out_w, out_h = max(1, round(w * k)), max(1, round(h * k))
    left, top, right, bottom = (round(v * k) for v in (box or (0, 0, w, h)))
    right, bottom = max(right, left + 1), max(bottom, top + 1)

    canvas = np.zeros((out_h, out_w, 4), np.uint8)
    if box is not None:
        canvas[:] = _DIM
    heat = Image.fromarray(np.uint8(np.clip(heatmap, 0, 1) * 255)).resize((right - left, bottom - top),
                                                                          Image.BILINEAR)
    h8 = np.asarray(heat)
    region = canvas[top:bottom, left:right]  # view: clipped if the box rounds past the edge
    region[..., :3] = _LUT[h8[: region.shape[0], : region.shape[1]]]
    region[..., 3] = (h8[: region.shape[0], : region.shape[1]] * 0.55).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(canvas, "RGBA").save(buf, format="PNG")
    return buf.getvalue()
