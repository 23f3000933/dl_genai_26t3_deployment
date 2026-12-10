# Steel Surface Defect Segmentation — Deployment

Public deployment repository for the **Steel Surface Defect Segmentation** Gradio web app (IIT Madras BS — Deep Learning & GenAI, Term T3 2026).

- **Live Demo (Hugging Face Spaces, ZeroGPU):** https://huggingface.co/spaces/s-builds/23f3000933-dlgenai-steel-defect  
  *(Note: Free Spaces sleep after 48 hours of inactivity and may take ~1 minute to wake up if idle.)*

## Model Overview

- **Architecture:** U-Net with a ConvNeXt-Tiny encoder (`segmentation-models-pytorch==0.6.0`, `tu-convnext_tiny`, 31.9 M parameters, 4 segmentation heads + 4 auxiliary image-level classification heads).
- **Demo vs. Competition Submission:** This live demo runs **one** model (recipe v2, fold 0) for fast, stable inference. The final Kaggle submission averages **15 networks**, yielding a higher score.
- **Input & Preprocessing:** Single-channel grayscale (`L`), `128 × 800`, normalized with `(x / 255 - 0.449) / 0.226`.
- **Post-processing (`postprocess.py`):** Per-class pixel probability threshold, minimum pixel area filter, and image-level classification gate for defects **A, B, C, D** to suppress false alarms.

## Repository Files

| File | Purpose |
|---|---|
| `app.py` | Gradio interface (`@spaces.GPU` ZeroGPU support with CPU fallback, 4-view TTA option, overlay & before/after slider, per-class summary table) |
| `model.py` | Network definition (`build_model`), weight loading (`load_model`), preprocessing, and 4-view TTA inference (`predict`) |
| `postprocess.py` | Thresholding, minimum-area/image-level gating (`make_masks`), color overlay (`make_overlay`), and table summary |
| `bg.jpg` | Monochrome brushed-steel background texture used by the UI |
| `requirements.txt` | Runtime Python dependencies for Hugging Face Spaces |
| `make_weights.py` | Utility to convert a training checkpoint into a strict-checked `weights.pt` state dict |
| `test_local.py` | Local smoke-test script for `weights.pt`, CPU inference timing, and overlay output |

> **Note on `weights.pt`:** The exported model weights (`weights.pt`, ~127.8 MB) exceed GitHub's 100 MB file size limit, so they are hosted directly on the [Hugging Face Space](https://huggingface.co/spaces/s-builds/23f3000933-dlgenai-steel-defect) and excluded here via `.gitignore`. Competition datasets and strip images are not included.

## Running Locally

```bash
pip install -r requirements.txt gradio
python make_weights.py path/to/third_fold0_last.pth
python test_local.py
python app.py
```
