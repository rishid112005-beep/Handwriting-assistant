"""
Integration test: composes REAL HASYv2 symbol crops (genuine handwritten
samples, not font-rendered text, which has unrealistically tight kerning)
onto a canvas with deliberate gaps, simulating a photographed handwritten
expression or equation. Exercises the full pipeline: segmentation ->
classification -> sequence building -> translation -> solving.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from common.image_utils import load_binarized
from common.segmentation import split_lines
from math_solver.sequence_builder import build_line_tokens
from math_solver.solver import solve_single

ROOT = Path(__file__).resolve().parent.parent
HASY_IMG_DIR = ROOT / "data" / "hasyv2"

SYMBOL_PATHS = {
    "0": "hasy-data/v2-00345.png", "1": "hasy-data/v2-00358.png", "2": "hasy-data/v2-00370.png",
    "3": "hasy-data/v2-00382.png", "5": "hasy-data/v2-00401.png", "6": "hasy-data/v2-00409.png",
    "7": "hasy-data/v2-00419.png", "+": "hasy-data/v2-05580.png", "-": "hasy-data/v2-05568.png",
    "x": "hasy-data/v2-01577.png",
}

GAP = 14  # px between symbols -- a generous, realistic inter-character gap


def _make_equals_glyph(size=32):
    """'=' isn't a HASYv2 class (it's rule-based, see segmentation.py) -- a
    synthetic two-bar glyph is enough to exercise that rule-based detector."""
    img = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(img)
    draw.line([(4, 12), (26, 12)], fill=0, width=3)
    draw.line([(4, 20), (26, 20)], fill=0, width=3)
    return img


def compose(symbols: list) -> np.ndarray:
    """symbols: list of chars, each rendered as its real HASYv2 crop (or a synthetic '=' glyph)."""
    imgs = [
        _make_equals_glyph() if s == "=" else Image.open(HASY_IMG_DIR / SYMBOL_PATHS[s]).convert("L")
        for s in symbols
    ]
    total_w = sum(im.width for im in imgs) + GAP * (len(imgs) - 1) + 20
    h = 32 + 20
    canvas = Image.new("L", (total_w, h), color=255)
    x = 10
    for im in imgs:
        canvas.paste(im, (x, 10))
        x += im.width + GAP
    return np.array(canvas.convert("RGB"))


def run_single(symbols, label):
    arr = compose(symbols)
    binary = load_binarized(arr)
    lines = [l for l in split_lines(binary) if l.size and (l > 0).sum() > 0]
    assert len(lines) == 1, f"{label}: expected 1 line, got {len(lines)}"
    tokens = build_line_tokens(lines[0])
    flat = [t["text"] for t in tokens]
    print(f"{label}: input={symbols} -> boxes={len(tokens)} tokens={flat}")
    ok, msg = solve_single(flat)
    print(f"  SOLVE: {ok} {msg}")
    return ok, flat


def main():
    run_single(list("12+7"), "arithmetic")
    run_single(list("3") + ["-"] + list("6"), "subtraction")
    run_single(list("3") + ["x"] + list("6"), "implied-multiplication-with-variable")
    run_single(list("2") + ["x"] + ["+"] + list("3") + ["="] + list("7"), "linear equation")


if __name__ == "__main__":
    main()
