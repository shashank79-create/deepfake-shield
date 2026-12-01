"""
utils/images.py
Load photos the way a viewer shows them. Deliberately free of torch so the
provenance tools can use it without loading the ML stack.
"""

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps


def to_rgb(img: Image.Image) -> Image.Image:
    """Upright 8-bit RGB copy of `img`, as a photo viewer would show it.
    Applies the EXIF orientation tag (phone photos are often stored sideways) and
    scales 16/32-bit greyscale down instead of letting PIL clip it to white.
    The ICC profile is kept (except a CMYK one, which does not fit RGB); other metadata is dropped."""
    icc = None if img.mode == "CMYK" else img.info.get("icc_profile")
    img = ImageOps.exif_transpose(img)
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        top = 65535.0 if img.mode.startswith("I;16") or arr.max() > 255 else 255.0
        img = Image.fromarray(np.clip(arr / top * 255.0 + 0.5, 0, 255).astype(np.uint8), "L")
    out = img.convert("RGB")
    out.info = {"icc_profile": icc} if icc else {}   # convert() copies info; keep only a valid RGB profile
    return out


def load_rgb(path: Union[str, Path]) -> Image.Image:
    """Open an image file as upright 8-bit RGB (see to_rgb)."""
    with Image.open(path) as im:
        im.load()
        return to_rgb(im)
