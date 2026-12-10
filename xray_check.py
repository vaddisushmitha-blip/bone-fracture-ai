"""Simple check: does the uploaded image look like an X-ray?
X-rays are grayscale (no real colour) and have clear bright/dark contrast.
This is a rule-based filter, not a perfect detector: a black-and-white photo can still pass."""
import numpy as np
from PIL import Image


def looks_like_xray(img: Image.Image):
    rgb = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    # 1) colour: share of pixels where channels differ a lot
    colour_px = ((np.abs(r - g) > 25) | (np.abs(g - b) > 25) | (np.abs(r - b) > 25)).mean()
    if colour_px > 0.05:
        return False, "This looks like a colour photo, not an X-ray."
    gray = rgb.mean(axis=2)
    # 2) contrast: blank or flat images are rejected
    if gray.std() < 20:
        return False, "This image has almost no contrast, so it does not look like an X-ray."
    # 3) X-rays have a large dark (or, if inverted, bright) background area
    dark, bright = (gray < 60).mean(), (gray > 200).mean()
    if max(dark, bright) < 0.10:
        return False, "This image has no dark background like an X-ray."
    return True, "ok"
