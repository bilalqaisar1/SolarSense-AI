"""Validate and decode an uploaded image; every failure maps to one HTTP status."""
import io

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "MPO"}  # MPO = multi-picture JPEG from phone cameras
MAX_PIXELS = 50_000_000  # 50 MP: above any phone camera; stops small files that decode to huge images


class ImageTooLargeError(ValueError):
    pass


class UnsupportedImageError(ValueError):
    pass


class CorruptImageError(ValueError):
    pass


def read_image(data: bytes, max_bytes: int) -> Image.Image:
    if len(data) > max_bytes:
        raise ImageTooLargeError(f"Image is larger than {max_bytes // (1024 * 1024)} MB.")
    try:
        img = Image.open(io.BytesIO(data))
    except Image.DecompressionBombError as e:
        raise UnsupportedImageError("Image has too many pixels.") from e
    except UnidentifiedImageError as e:
        raise UnsupportedImageError("Not an image. Upload a JPEG, PNG, WEBP or BMP photo.") from e
    except (OSError, SyntaxError, ValueError) as e:  # recognised format, but the header is cut off or broken
        raise CorruptImageError("The image file is damaged or incomplete and could not be decoded.") from e
    if img.width * img.height > MAX_PIXELS:
        raise UnsupportedImageError(f"Image has too many pixels (over {MAX_PIXELS // 1_000_000} MP).")
    if img.format not in ALLOWED_FORMATS:
        raise UnsupportedImageError(f"{img.format} images are not supported. Upload a JPEG, PNG, WEBP or BMP photo.")
    try:
        img.load()
    except (OSError, SyntaxError, ValueError) as e:
        raise CorruptImageError("The image file is damaged or incomplete and could not be decoded.") from e
    # phone photos store rotation in EXIF; apply it so the heatmap lines up with what the browser shows
    return ImageOps.exif_transpose(img)
