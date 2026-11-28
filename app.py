"""
Handwriting Assistant - Math Solver.
Draw an arithmetic expression or a linear equation (digits, + - * /,
parentheses, x/y, =) and solve it.
Run: python app.py
"""
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image

from common.image_utils import load_binarized
from common.segmentation import split_lines, split_symbols
from math_solver.sequence_builder import build_line_tokens
from math_solver.solver import solve_single

DEBUG_DIR = Path(__file__).resolve().parent / "outputs"
DEBUG_DIR.mkdir(exist_ok=True)


def _tokens_to_display(tokens) -> str:
    parts = []
    for t in tokens:
        text = t["text"]
        parts.append(f"[{text}]" if t["confidence"] < 0.55 else text)
    return " ".join(parts)


def _display_to_token_list(display_text: str):
    cleaned = display_text.replace("[", "").replace("]", "")
    return cleaned.split()


def _flatten_editor_layers(image: dict):
    """
    gr.Sketchpad/ImageEditor's 'composite' field is just whatever blob the
    frontend happened to send -- it is not computed by Gradio's backend, and
    for a pure-drawing canvas (no uploaded background) it can come back None
    or stale, in which case falling back to 'background' silently drops the
    drawn ink entirely. Build the flattened image ourselves instead, from
    'background' + 'layers' (each an RGBA array when image_mode="RGBA"), by
    alpha-compositing in Python -- deterministic, independent of frontend
    behavior we don't control.
    """
    layers = image.get("layers") or []
    bg = image.get("background")
    size = None
    for candidate in ([bg] if bg is not None else []) + list(layers):
        if candidate is not None:
            size = (candidate.shape[1], candidate.shape[0])  # (w, h)
            break
    if size is None:
        return None

    canvas = Image.new("RGBA", size, (255, 255, 255, 255))
    if bg is not None:
        canvas.alpha_composite(Image.fromarray(bg).convert("RGBA"))
    for layer in layers:
        if layer is not None:
            canvas.alpha_composite(Image.fromarray(layer).convert("RGBA"))
    return np.array(canvas.convert("RGB"))


def _image_to_array(image: dict):
    """Normalize a gr.Sketchpad payload (dict) into a plain array."""
    if image is None:
        return None
    flattened = _flatten_editor_layers(image)
    if flattened is not None:
        return flattened
    return image.get("composite")  # last-resort fallback


def recognize_expression(sketch):
    arr = _image_to_array(sketch)
    binary = load_binarized(arr) if arr is not None else None

    if arr is None:
        return "", "Draw an expression first."
    if binary is None or (binary > 0).sum() == 0:
        return "", "Nothing drawn yet."

    # --- debug dump: what did we actually receive and segment? (temporary, for tuning) ---
    Image.fromarray(arr).convert("RGB").save(DEBUG_DIR / "debug_raw_input.png")
    Image.fromarray(255 - binary).save(DEBUG_DIR / "debug_binarized.png")

    lines = [l for l in split_lines(binary) if l.size and (l > 0).sum() > 0]
    if not lines:
        return "", "No handwriting detected."

    boxes = split_symbols(lines[0])
    print(f"[DEBUG] {len(boxes)} boxes:")
    for b in boxes:
        print(f"[DEBUG]   x=[{b.x0},{b.x1}] y=[{b.y0},{b.y1}] w={b.width} h={b.height} rule_token={b.rule_based_token}")

    tokens = build_line_tokens(lines[0])
    print(f"[DEBUG] tokens: {[(t['text'], round(t['confidence'], 2)) for t in tokens]}")

    note = "" if len(lines) == 1 else "(multiple lines detected -- only the first was used)"
    return _tokens_to_display(tokens), note


def solve_from_text(display_text):
    tokens = _display_to_token_list(display_text)
    if not tokens:
        return "Nothing to solve -- recognize an image first, or type tokens directly (e.g. 1 2 + 7)."
    ok, msg = solve_single(tokens)
    return msg


with gr.Blocks(title="Handwriting Math Solver", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# ✏️ Handwriting Math Solver\n"
        "Draw a math expression or equation below, then click **Recognize** and **Solve**."
    )

    with gr.Tab("Math Solver"):
        gr.Markdown(
            "Supports digits, `+ − × ÷`, parentheses, variables `x`/`y`, and `=`. "
            "For multiplication, draw a small dot at mid-height.\n\n"
            "*e.g. `2x + 3 = 7`*"
        )
        sketch = gr.Sketchpad(image_mode="RGBA", type="numpy", canvas_size=(700, 220),
                               label="Draw here")
        recognize_btn = gr.Button("Recognize", variant="secondary")
        tokens_box = gr.Textbox(label="Recognized symbols (uncertain ones shown in [brackets] -- edit if needed)")
        note = gr.Markdown()
        solve_btn = gr.Button("Solve", variant="primary")
        result_box = gr.Textbox(label="Result")

        recognize_btn.click(recognize_expression, inputs=sketch, outputs=[tokens_box, note])
        solve_btn.click(solve_from_text, inputs=tokens_box, outputs=result_box)


if __name__ == "__main__":
    demo.launch()
