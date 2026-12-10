"""The network, the weight loading, the preprocessing and the prediction.

This must match training exactly (see the notebook, steps 8, 9 and 11):
  * input  : 1 channel, 128 x 800, pixel/255 then (x - 0.449) / 0.226   (no resizing in training)
  * network: U-Net with a ConvNeXt-Tiny encoder (smp 0.6.0), 4 mask outputs + 4 image-level outputs
  * output : sigmoid of both heads
"""
import numpy as np
import torch
import segmentation_models_pytorch as smp
from PIL import Image

HEIGHT, WIDTH = 128, 800
MEAN, STD = 0.449, 0.226
AUX = dict(pooling="avg", dropout=0.2, classes=4)


def build_model():
    # encoder_weights=None: the real weights come from weights.pt, so nothing is downloaded
    return smp.Unet(encoder_name="tu-convnext_tiny", encoder_weights=None,
                    in_channels=1, classes=4, aux_params=AUX)


def load_model(path="weights.pt"):
    model = build_model()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)          # strict: any mismatch in architecture raises an error here
    return model.eval()


def preprocess(pil_image):
    """Any uploaded picture -> (128, 800) uint8 grayscale. The real data is already 128 x 800, so for
    those no resizing happens. Other sizes are resized (demo only, the model was never trained on that)."""
    img = pil_image.convert("L")
    if img.size != (WIDTH, HEIGHT):
        img = img.resize((WIDTH, HEIGHT), Image.BILINEAR)
    return np.array(img, dtype=np.uint8, copy=True)


@torch.no_grad()
def predict(model, gray, device, tta=True):
    """gray: (H, W) uint8 -> pixel probabilities (4, H, W) and image-level probabilities (4,).
    With tta=True the strip is also flipped horizontally, vertically and both; the 4 predictions
    are flipped back and averaged (the same as predict_probs in the notebook)."""
    x = torch.from_numpy(gray).float().div(255).unsqueeze(0).unsqueeze(0)
    x = ((x - MEAN) / STD).to(device)
    flips = [None, [3], [2], [2, 3]] if tta else [None]
    probs, cls = 0, 0
    with torch.autocast(device_type="cuda", enabled=(device.type == "cuda")):
        for dims in flips:
            mask_logits, image_logits = model(x if dims is None else torch.flip(x, dims))
            p = torch.sigmoid(mask_logits.float())
            probs = probs + (p if dims is None else torch.flip(p, dims))
            cls = cls + torch.sigmoid(image_logits.float())
    probs = (probs / len(flips))[0].cpu().numpy()
    cls = (cls / len(flips))[0].cpu().numpy()
    return probs, cls
