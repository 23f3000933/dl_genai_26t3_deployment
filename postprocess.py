"""Turning probabilities into masks and painting them on the image (numpy/PIL only, no torch)."""
import numpy as np

DEFECTS = ["A", "B", "C", "D"]

# (pixel threshold, minimum area in pixels, image-level gate) for defects A, B, C, D.
# These are the settings tuned in the notebook (step 14) for the single ConvNeXt-Tiny v2 family,
# on out-of-fold predictions with 4-flip averaging (TTA) switched on.
SETTINGS = [(0.20, 50, 0.0), (0.20, 100, 0.0), (0.30, 200, 0.1), (0.25, 200, 0.0)]

COLORS = [(230, 57, 70), (255, 159, 28), (46, 134, 222), (131, 56, 236)]   # A red, B orange, C blue, D purple


def final_mask(prob, cls, setting):
    """Same rule as the notebook: threshold, then drop tiny masks and masks the image-level head does not believe."""
    thr, min_area, cls_thr = setting
    mask = prob >= thr
    if mask.sum() < min_area or cls < cls_thr:
        mask = np.zeros_like(mask)
    return mask


def make_masks(probs, cls):
    """probs: (4, H, W) floats, cls: (4,) floats  ->  (4, H, W) bool"""
    return np.stack([final_mask(probs[c], cls[c], SETTINGS[c]) for c in range(4)])


def make_overlay(gray, masks, alpha=0.55):
    """gray: (H, W) uint8, masks: (4, H, W) bool  ->  (H, W, 3) uint8 with the masks painted on the grayscale strip"""
    rgb = np.stack([gray] * 3, axis=-1).astype(np.float32)
    for c in range(4):
        m = masks[c]
        if m.any():
            rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(COLORS[c], np.float32)
    return rgb.clip(0, 255).astype(np.uint8)


def summarize(masks, cls):
    """One row per defect for the results table."""
    rows = []
    for c, name in enumerate(DEFECTS):
        area = int(masks[c].sum())
        rows.append([f"Defect {name}", "found" if area > 0 else "not found", area, round(float(cls[c]), 3)])
    return rows
