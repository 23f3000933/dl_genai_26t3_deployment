"""Gradio app for Hugging Face Spaces (ZeroGPU or CPU). Upload a steel strip, get predicted defects A-D."""
import base64
import inspect
import time
from pathlib import Path
import gradio as gr
import numpy as np
import torch

try:                                   # ZeroGPU: the decorator lends a GPU only while the function runs
    import spaces
    gpu = spaces.GPU
except ImportError:                    # running on a laptop or on a plain CPU Space
    def gpu(fn):
        return fn

from model import HEIGHT, WIDTH, load_model, preprocess, predict
from postprocess import DEFECTS, make_masks, make_overlay, summarize

# eval() is called once inside load_model, not in every request: the weights never change
model = load_model("weights.pt")


def _load_bg_css():
    bg_path = Path(__file__).with_name("bg.jpg")
    if not bg_path.exists():
        return "background-color: #0a0a0c !important;"
    encoded = base64.b64encode(bg_path.read_bytes()).decode("ascii")
    return (
        "background-color: #0a0a0c !important;"
        f'background-image: linear-gradient(rgba(6, 6, 8, 0.45), rgba(6, 6, 8, 0.62)), url("data:image/jpeg;base64,{encoded}") !important;'
        "background-size: cover !important;"
        "background-position: center !important;"
        "background-attachment: fixed !important;"
        "background-repeat: no-repeat !important;"
    )


THEME = gr.themes.Monochrome(
    radius_size="md",
    font=("ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "sans-serif"),
    font_mono=("ui-monospace", "SFMono-Regular", "Consolas", "monospace"),
)

CUSTOM_CSS = f"""
:root, .dark {{
    --body-background-fill: #0a0a0c !important;
    --background-fill-primary: rgba(14, 14, 16, 0.84) !important;
    --background-fill-secondary: rgba(22, 22, 26, 0.88) !important;
    --block-background-fill: rgba(14, 14, 16, 0.84) !important;
    --block-label-background-fill: rgba(24, 24, 28, 0.92) !important;
    --block-border-color: rgba(255, 255, 255, 0.14) !important;
    --border-color-primary: rgba(255, 255, 255, 0.14) !important;
    --body-text-color: #f4f4f5 !important;
    --body-text-color-subdued: #a1a1aa !important;
    --block-label-text-color: #e4e4e7 !important;
    --block-title-text-color: #ffffff !important;
    --color-accent: #27272a !important;
    --color-accent-soft: rgba(255, 255, 255, 0.12) !important;
    --checkbox-background-color: #18181b !important;
    --checkbox-background-color-selected: #3f3f46 !important;
    --checkbox-border-color: rgba(255, 255, 255, 0.35) !important;
    --checkbox-border-color-selected: #ffffff !important;
    --checkbox-check-color: #ffffff !important;
    --slider-color: #ffffff !important;
}}
html, body {{
    min-height: 100%;
    {_load_bg_css()}
    color: #f4f4f5 !important;
}}
gradio-app {{
    background: transparent !important;
    min-height: 100vh;
}}
.gradio-container {{
    max-width: 1100px !important;
    margin: 0 auto !important;
    background: transparent !important;
}}
.steel-header {{
    background: rgba(12, 12, 14, 0.86);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.15);
    border-radius: 12px;
    padding: 20px 24px;
}}
.steel-header-row {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}}
.steel-header h1 {{
    margin: 0;
    font-size: 1.5rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #ffffff;
}}
.steel-sub {{
    margin: 4px 0 0 0;
    font-size: 0.9rem;
    color: #a1a1aa;
}}
.steel-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}}
.legend-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 0.8rem;
    font-weight: 600;
    color: #f4f4f5;
    background: rgba(255, 255, 255, 0.06);
    border: 1px solid rgba(255, 255, 255, 0.16);
}}
.legend-dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}}
.steel-scope {{
    margin-top: 12px;
    font-size: 0.84rem;
    color: #d4d4d8;
    border-top: 1px solid rgba(255, 255, 255, 0.10);
    padding-top: 10px;
}}
.glass-panel {{
    background: rgba(14, 14, 16, 0.84) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 12px !important;
    padding: 14px !important;
}}
.status-line {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 11px 16px;
    border-radius: 10px;
    background: rgba(14, 14, 16, 0.86);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    font-size: 0.9rem;
    color: #e4e4e7;
}}
.status-pill {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    text-transform: uppercase;
}}
.pill-idle {{
    background: rgba(255, 255, 255, 0.10);
    color: #e4e4e7;
    border: 1px solid rgba(255, 255, 255, 0.20);
}}
.pill-clean {{
    background: #ffffff;
    color: #09090b;
    border: 1px solid #ffffff;
}}
.pill-found {{
    background: rgba(230, 57, 70, 0.20);
    color: #fca5a5;
    border: 1px solid rgba(230, 57, 70, 0.45);
}}
.status-meta {{
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.82rem;
    color: #a1a1aa;
}}
.strip-viewer .image-frame,
.strip-viewer .image-container,
.strip-viewer img {{
    width: 100% !important;
    max-width: none !important;
    height: auto !important;
    object-fit: contain !important;
}}
button.primary {{
    background: #ffffff !important;
    color: #09090b !important;
    border: 1px solid #ffffff !important;
    font-weight: 600 !important;
}}
button.primary:hover {{
    background: #e4e4e7 !important;
    border-color: #e4e4e7 !important;
}}
button.secondary {{
    background: rgba(255, 255, 255, 0.08) !important;
    color: #f4f4f5 !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
}}
button.secondary:hover {{
    background: rgba(255, 255, 255, 0.14) !important;
}}
[role="tab"].selected,
.tab-nav button.selected {{
    color: #ffffff !important;
    border-color: #ffffff !important;
}}
[role="tab"].selected::after,
.tab-nav button.selected::after {{
    background-color: #ffffff !important;
}}
[role="tab"]:not(.selected),
.tab-nav button:not(.selected) {{
    color: #a1a1aa !important;
}}
.app-footer {{
    text-align: center;
    font-size: 0.8rem;
    color: #a1a1aa;
    padding: 4px 0 8px 0;
}}
"""

HEADER_HTML = """
<div class="steel-header">
  <div class="steel-header-row">
    <div>
      <h1>Steel Surface Defect Segmentation</h1>
      <p class="steel-sub">ConvNeXt-Tiny U-Net (fold 0, recipe v2) &middot; 800 &times; 128 grayscale strip inspection</p>
    </div>
    <div class="steel-legend">
      <span class="legend-pill"><span class="legend-dot" style="background:#E63946;"></span>A</span>
      <span class="legend-pill"><span class="legend-dot" style="background:#FF9F1C;"></span>B</span>
      <span class="legend-pill"><span class="legend-dot" style="background:#2E86DE;"></span>C</span>
      <span class="legend-pill"><span class="legend-dot" style="background:#8338EC;"></span>D</span>
    </div>
  </div>
  <div class="steel-scope">
    This demo runs <strong>one</strong> network (fold 0). The Kaggle submission averages <strong>15 networks</strong>, so its score is higher.
    Competition strips are 800 &times; 128; other sizes are resized for demo preview only.
  </div>
</div>
"""


def _status_html(pill_cls="pill-idle", pill_text="Ready", detail="Upload a grayscale strip and click Inspect Strip."):
    return (
        '<div class="status-line">'
        f'<span><span class="status-pill {pill_cls}">{pill_text}</span></span>'
        f'<span class="status-meta">{detail}</span>'
        "</div>"
    )


@gpu
def run(image, use_tta):
    if image is None:
        raise gr.Error("Please upload a strip image first.")

    orig_w, orig_h = image.size
    gray = preprocess(image)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    model.to(device)
    try:
        probs, cls = predict(model, gray, device, tta=bool(use_tta))
    finally:
        model.to("cpu")
    elapsed = time.perf_counter() - t0

    masks = make_masks(probs, cls)
    overlay = make_overlay(gray, masks)
    gray_rgb = np.stack([gray] * 3, axis=-1)
    rows = summarize(masks, cls)

    found = [DEFECTS[c] for c in range(4) if masks[c].any()]
    total_px = int(masks.any(axis=0).sum()) if masks.any() else 0
    size_txt = f"{orig_w}×{orig_h}" if (orig_w, orig_h) == (WIDTH, HEIGHT) else f"{orig_w}×{orig_h} → {WIDTH}×{HEIGHT}"
    dev_txt = "CUDA" if device.type == "cuda" else "CPU"
    tta_txt = "4-view TTA" if use_tta else "1-view"

    if found:
        pill_cls = "pill-found"
        pill_text = f"Detected: {', '.join(found)}"
    else:
        pill_cls = "pill-clean"
        pill_text = "Clean Strip"

    detail = f"{total_px:,} defect px · {size_txt} · {elapsed:.2f}s · {dev_txt} · {tta_txt}"
    return overlay, (gray_rgb, overlay), rows, _status_html(pill_cls, pill_text, detail)


def clear_all():
    return None, None, None, [], _status_html()


def _supports_param(component_cls, param_name):
    return param_name in inspect.signature(component_cls.__init__).parameters


def _buttons_kwargs(component_cls, buttons):
    return {"buttons": buttons} if _supports_param(component_cls, "buttons") else {}


blocks_kwargs = {"title": "Steel Surface Defect Segmentation"}
launch_kwargs = {}
if _supports_param(gr.Blocks, "theme"):
    blocks_kwargs["theme"] = THEME
    blocks_kwargs["css"] = CUSTOM_CSS
else:
    launch_kwargs["theme"] = THEME
    launch_kwargs["css"] = CUSTOM_CSS

with gr.Blocks(**blocks_kwargs) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Row(equal_height=True):
        with gr.Column(scale=3, min_width=400):
            strip_input = gr.Image(
                type="pil",
                image_mode="L",
                sources=["upload", "clipboard"],
                label="Steel Strip Input (800 × 128 grayscale)",
                height=210,
            )
        with gr.Column(scale=1, min_width=240, elem_classes=["glass-panel"]):
            tta_checkbox = gr.Checkbox(
                value=True,
                label="Average 4 flipped views (TTA)",
                info="Slower, more stable predictions.",
            )
            inspect_btn = gr.Button("Inspect Strip", variant="primary")
            clear_btn = gr.Button("Clear", variant="secondary")

    status_out = gr.HTML(value=_status_html())

    with gr.Tabs():
        with gr.Tab("Predicted Defects"):
            overlay_out = gr.Image(
                label="Defect Overlay",
                type="numpy",
                format="png",
                elem_classes=["strip-viewer"],
                **_buttons_kwargs(gr.Image, ["download", "fullscreen"]),
            )
        with gr.Tab("Before / After Slider"):
            slider_out = gr.ImageSlider(
                label="Original Strip (left) vs Defect Overlay (right)",
                type="numpy",
                format="png",
                slider_position=50,
                elem_classes=["strip-viewer"],
                **_buttons_kwargs(gr.ImageSlider, ["download", "fullscreen"]),
            )

    summary_table = gr.Dataframe(
        headers=["Defect", "Result", "Predicted pixels", "Image-level probability"],
        datatype=["str", "str", "number", "number"],
        label="Summary",
        interactive=False,
    )

    gr.HTML(
        '<div class="app-footer">'
        "Preprocessing: 128 &times; 800 grayscale, (x/255 &minus; 0.449) / 0.226 &middot; "
        "Post-processing: per-class pixel threshold, minimum area &amp; image-level gate."
        "</div>"
    )

    inspect_btn.click(
        fn=run,
        inputs=[strip_input, tta_checkbox],
        outputs=[overlay_out, slider_out, summary_table, status_out],
    )
    clear_btn.click(
        fn=clear_all,
        inputs=None,
        outputs=[strip_input, overlay_out, slider_out, summary_table, status_out],
    )

if __name__ == "__main__":
    demo.launch(**launch_kwargs)
