"""Turn your Kaggle checkpoint (e.g. third_fold0_last.pth) into a clean weights.pt.

Usage (run inside the hf_space folder, where model.py is):
    python make_weights.py third_fold0_last.pth            # full precision, about 130 MB
    python make_weights.py third_fold0_last.pth --half     # half the size (about 65 MB), same predictions to ~3 decimals
It loads the file into the exact architecture of model.py with strict checking, so if it prints OK the app will load it too.
"""
import sys
import torch
from model import build_model

src = sys.argv[1]
half = "--half" in sys.argv

obj = torch.load(src, map_location="cpu", weights_only=False)      # your own file, so this is fine
state = obj
for key in ("model_state_dict", "state_dict", "model"):          # in case it is a training checkpoint
    if isinstance(state, dict) and key in state and isinstance(state[key], dict):
        state = state[key]
if not isinstance(state, dict):
    sys.exit("This file is not a state dict. In your notebook run: torch.save(model.state_dict(), 'weights.pt')")
state = {k.replace("module.", "", 1): v for k, v in state.items()}   # DataParallel prefix, if any

model = build_model()
model.load_state_dict(state)                                      # strict check
if half:
    state = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
else:
    state = model.state_dict()
torch.save(state, "weights.pt")
n = sum(p.numel() for p in model.parameters()) / 1e6
print(f"OK: loaded {src} into the ConvNeXt-Tiny U-Net ({n:.1f} M parameters) and wrote weights.pt")
