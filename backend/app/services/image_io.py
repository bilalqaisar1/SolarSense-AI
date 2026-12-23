"""Validate and decode an uploaded image; every failure maps to one HTTP status."""
import io

from PIL import Image, ImageOps, UnidentifiedImageError

from solarsense_ml.data.transforms import ThermalGray

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "MPO"}  # MPO = multi-picture JPEG from phone cameras
PHOTO_HINT = "Upload a JPEG, PNG, WEBP or BMP photo."
THERMAL_FORMATS = ALLOWED_FORMATS | {"TIFF"}  # thermal crops and radiometric exports are often 8/16-bit TIFF
THERMAL_HINT = "Upload a JPEG, PNG, TIFF, WEBP or BMP image."
MAX_PIXELS = 50_000_000  # 50 MP: above any phone camera; stops small files that decode to huge images


class ImageTooLargeError(ValueError):
    pass


class UnsupportedImageError(ValueError):
    pass


class CorruptImageError(ValueError):
    pass


def read_image(data: bytes, max_bytes: int, formats: set[str] = ALLOWED_FORMATS, hint: str = PHOTO_HINT) -> Image.Image:
    if len(data) > max_bytes:
        raise ImageTooLargeError(f"Image is larger than {max_bytes // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as e:
        raise UnsupportedImageError("Image has too many pixels.") from e
    except UnidentifiedImageError as e:
        raise UnsupportedImageError(f"Not an image. {hint}") from e
    except (OSError, SyntaxError, ValueError) as e:  # recognised format, but the header is cut off or broken
        raise CorruptImageError("The image file is damaged or incomplete and could not be decoded.") from e
    if img.width * img.height > MAX_PIXELS:
        raise UnsupportedImageError(f"Image has too many pixels (over {MAX_PIXELS // 1_000_000} MP).")
    if img.format not in formats:
        raise UnsupportedImageError(f"{img.format} images are not supported. {hint}")
    try:
        img.load()
    except (OSError, SyntaxError, ValueError) as e:
        raise CorruptImageError("The image file is damaged or incomplete and could not be decoded.") from e
    # phone photos store rotation in EXIF; apply it so the heatmap lines up with what the browser shows
    return ImageOps.exif_transpose(img)


def model_view_png(img: Image.Image, max_side: int = 1024) -> bytes:
    """The grayscale image the thermal model sees, as PNG: browsers cannot show TIFF or 16-bit uploads."""
    view = ThermalGray()(img)
    view.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    view.convert("L").save(buf, format="PNG")
    return buf.getvalue()
