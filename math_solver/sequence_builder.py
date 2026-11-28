"""
Turns segmented SymbolBoxes from one line into an ordered, human-correctable
token list, applying the superscript/exponent heuristic.

Each output token is a dict: {"text": str, "confidence": float, "box": SymbolBox}
"text" is already translator-ready (rule-based tokens, or the CNN's own
plain-text class label -- see math_solver/labels.py). Exponents are expanded inline as
["**", "(", ...exponent tokens..., ")"] so the translator only ever deals
with a flat left-to-right token stream.
"""
from typing import List

import numpy as np

from common.segmentation import SymbolBox, split_symbols, to_cnn_crop
from math_solver.symbol_classifier import predict_crop

LOW_CONFIDENCE_THRESHOLD = 0.55


def classify_boxes(boxes: List[SymbolBox]) -> List[dict]:
    widths = [b.width for b in boxes]
    median_w = float(np.median(widths)) if widths else 0.0

    tokens = []
    for box in boxes:
        # A box much wider than its neighbors usually means two symbols got
        # merged into one blob during segmentation (e.g. a tightly-written
        # operator+digit) -- whatever classified it, rule-based or CNN, is
        # probably describing a merged mess rather than a real single
        # symbol, so force it into manual review instead of silently
        # presenting a confident wrong answer.
        is_suspiciously_wide = median_w > 0 and box.width > median_w * 1.6

        if box.rule_based_token is not None:
            conf = 0.3 if is_suspiciously_wide else 1.0
            tokens.append({"text": box.rule_based_token, "confidence": conf, "box": box})
        else:
            crop32 = to_cnn_crop(box)
            text, conf = predict_crop(crop32)
            if is_suspiciously_wide:
                conf = min(conf, 0.3)
            tokens.append({"text": text, "confidence": conf, "box": box})
    return tokens


def group_exponents(tokens: List[dict]) -> List[dict]:
    """
    A token is treated as an exponent of the token immediately before it if:
      - its box sits above the line's baseline band (top is raised)
      - its box is materially smaller than the median box height
      - there is no large horizontal gap separating it from the prior token
    Consecutive exponent tokens are grouped together as one exponent run.
    """
    if len(tokens) < 2:
        return tokens

    heights = np.array([t["box"].height for t in tokens])
    median_h = float(np.median(heights))
    tops = np.array([t["box"].y0 for t in tokens])
    baseline_top = float(np.median(tops))
    widths = np.array([t["box"].width for t in tokens])
    median_gap_ref = float(np.median(widths)) or 10

    is_exp = []
    for i, t in enumerate(tokens):
        box = t["box"]
        raised = box.y0 < baseline_top - 0.18 * median_h
        smaller = box.height < 0.70 * median_h
        if i == 0:
            is_exp.append(False)
            continue
        prev_box = tokens[i - 1]["box"]
        gap = box.x0 - prev_box.x1
        close_enough = gap < median_gap_ref * 1.2
        is_exp.append(raised and smaller and close_enough)

    out = []
    i = 0
    while i < len(tokens):
        if not is_exp[i]:
            out.append(tokens[i])
            i += 1
            continue
        # consume the run of exponent tokens following a base
        base_already_emitted = out and out[-1] is tokens[i - 1]
        if not base_already_emitted and i > 0:
            # base token wasn't appended yet (shouldn't normally happen)
            out.append(tokens[i - 1])
        out.append({"text": "**", "confidence": 1.0, "box": None})
        out.append({"text": "(", "confidence": 1.0, "box": None})
        while i < len(tokens) and is_exp[i]:
            out.append(tokens[i])
            i += 1
        out.append({"text": ")", "confidence": 1.0, "box": None})
    return out


def build_line_tokens(line_img: np.ndarray) -> List[dict]:
    boxes = split_symbols(line_img)
    tokens = classify_boxes(boxes)
    tokens = group_exponents(tokens)
    return tokens


def flagged_for_review(tokens: List[dict]) -> List[int]:
    """Indices of tokens worth highlighting for manual correction."""
    return [i for i, t in enumerate(tokens) if t["confidence"] < LOW_CONFIDENCE_THRESHOLD]
