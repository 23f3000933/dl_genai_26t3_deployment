"""Check on your own computer that the app code and weights.pt work, before uploading anything.

Usage (inside the hf_space folder):
    python test_local.py                      # uses a random picture, only checks that everything runs
    python test_local.py my_strip.png         # uses a real strip: look at test_overlay.png afterwards
"""
import sys, time
import numpy as np
import torch
from PIL import Image
from model import load_model, preprocess, predict
from postprocess import make_masks, make_overlay, summarize

model = load_model("weights.pt")
print("weights.pt loads correctly")

if len(sys.argv) > 1:
    gray = preprocess(Image.open(sys.argv[1]))
else:
    gray = (np.random.RandomState(0).rand(128, 800) * 255).astype(np.uint8)
    print("no image given: using random noise (the result is meaningless, this only tests that the code runs)")

for tta in (False, True):
    t = time.time()
    probs, cls = predict(model, gray, torch.device("cpu"), tta=tta)
    print(f"tta={tta}: {time.time() - t:.1f} s | probs {probs.shape} max {probs.max():.3f} | image-level {np.round(cls, 3)}")

masks = make_masks(probs, cls)
for row in summarize(masks, cls):
    print(row)
Image.fromarray(make_overlay(gray, masks)).save("test_overlay.png")
print("saved test_overlay.png")
