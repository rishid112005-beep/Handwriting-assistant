"""
Line and symbol segmentation for handwritten math expressions.

Pipeline: binary ink image -> horizontal-projection-profile line split ->
per-line connected-component grouping into symbols -> rule-based shape
detection for symbols HASYv2 doesn't cover ('(', ')', '=', '.') -> whatever's
left gets a 32x32 crop handed to the CNN classifier.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from common.image_utils import crop_to_square_32


@dataclass
class SymbolBox:
    x0: int
    x1: int
    y0: int
    y1: int
    crop: np.ndarray  # binary ink crop, tight bounding box
    rule_based_token: Optional[str] = None  # set if shape-matched, else None -> send to CNN

    @property
    def width(self):
        return self.x1 - self.x0

    @property
    def height(self):
        return self.y1 - self.y0

    @property
    def cx(self):
        return (self.x0 + self.x1) / 2

    @property
    def cy(self):
        return (self.y0 + self.y1) / 2


def split_lines(binary_img: np.ndarray, min_row_ink: int = 1, min_gap: int = 4) -> List[np.ndarray]:
    """Split a full binary image into horizontal line strips via row-ink projection."""
    row_ink = (binary_img > 0).sum(axis=1)
    rows_with_ink = row_ink >= min_row_ink

    lines = []
    start = None
    gap = 0
    for y, has_ink in enumerate(rows_with_ink):
        if has_ink:
            if start is None:
                start = y
            gap = 0
        else:
            if start is not None:
                gap += 1
                if gap >= min_gap:
                    lines.append((start, y - gap + 1))
                    start = None
                    gap = 0
    if start is not None:
        lines.append((start, len(rows_with_ink)))

    return [binary_img[max(0, y0 - 2):min(binary_img.shape[0], y1 + 2), :] for y0, y1 in lines]


def _merge_close_boxes(boxes, x_gap_ratio: float = 0.05):
    """
    Merges connected-component boxes that are horizontally close relative to
    their own width — needed for multi-stroke symbols like 'i' (dot + stem),
    '=' (two bars), 'x' crossing strokes that got split, etc.

    Tuned against real canvas-drawn samples: adjacent digits (e.g. '1' then
    '2') can sit as close as gap/median_width ~0.13, and an operator directly
    before a digit (e.g. '+' then '7') as close as ~0.07 -- both need to stay
    separate (classified individually, then re-joined as text where needed),
    not merged into one blob. 0.25 (tuned only against a synthetic test) and
    even 0.10 (tuned only against the digit-digit case) were still too high.
    Multi-stroke symbols like '=' or a disconnected '+' are unaffected: their
    sub-strokes share nearly the same x-range, so the gap is already ~0 or
    negative regardless of this ratio.
    """
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: b[0])
    median_w = np.median([b[2] - b[0] for b in boxes]) or 10
    merged = [list(boxes[0])]
    for b in boxes[1:]:
        last = merged[-1]
        gap = b[0] - last[2]
        if gap < median_w * x_gap_ratio:
            last[0] = min(last[0], b[0])
            last[1] = min(last[1], b[1])
            last[2] = max(last[2], b[2])
            last[3] = max(last[3], b[3])
        else:
            merged.append(list(b))
    return [tuple(m) for m in merged]


def split_words(line_img: np.ndarray, word_gap_ratio: float = 2.2) -> List[np.ndarray]:
    """
    Splits a line image into word-level crops. Uses a wider gap threshold
    than character merging (word gaps are visibly larger than intra-letter
    gaps in natural handwriting).
    """
    contours, _ = cv2.findContours(line_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes = [cv2.boundingRect(c) for c in contours]
    raw_boxes = [(x, y, x + w, y + h) for (x, y, w, h) in raw_boxes if w * h >= 4]
    if not raw_boxes:
        return []
    raw_boxes = sorted(raw_boxes, key=lambda b: b[0])
    median_char_w = np.median([b[2] - b[0] for b in raw_boxes]) or 10

    groups = [list(raw_boxes[0])]
    for b in raw_boxes[1:]:
        last = groups[-1]
        gap = b[0] - last[2]
        if gap < median_char_w * word_gap_ratio:
            last[0] = min(last[0], b[0])
            last[1] = min(last[1], b[1])
            last[2] = max(last[2], b[2])
            last[3] = max(last[3], b[3])
        else:
            groups.append(list(b))

    return [line_img[y0:y1, x0:x1] for (x0, y0, x1, y1) in groups]


def split_symbols(line_img: np.ndarray) -> List[SymbolBox]:
    contours, _ = cv2.findContours(line_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < 4:  # ignore speckle noise
            continue
        raw_boxes.append((x, y, x + w, y + h))

    merged = _merge_close_boxes(raw_boxes)

    result = []
    for (x0, y0, x1, y1) in sorted(merged, key=lambda b: b[0]):
        crop = line_img[y0:y1, x0:x1]
        box = SymbolBox(x0=x0, x1=x1, y0=y0, y1=y1, crop=crop)
        box.rule_based_token = classify_rule_based_shape(box, line_img.shape[0])
        result.append(box)
    return result


def classify_rule_based_shape(box: SymbolBox, line_height: int) -> Optional[str]:
    """
    Detects symbols HASYv2 has no class for: '(', ')', '=', '.'.
    Returns the matched token, or None if the CNN should classify it instead.
    """
    h, w = box.height, box.width
    if h == 0 or w == 0:
        return None

    # Decimal point / small stray dot: tiny, roughly square, sits in the lower
    # part of the line (on the baseline).
    if h < line_height * 0.22 and w < line_height * 0.22 and box.cy > line_height * 0.6:
        return "."

    aspect = h / w
    ink_rows = box.crop > 0

    # '=' : wide, short box with ink in two horizontal bands separated by a
    # real gap somewhere in between. Scanning the row-wise ink profile for
    # the longest empty run between the topmost and bottommost ink rows
    # (rather than assuming the gap sits in a fixed middle third, or
    # requiring cv2 to find exactly 2 separate sub-contours) adapts to
    # whatever bar-thickness/gap proportions this particular "=" was drawn
    # with -- real drawings showed the old contour-count check intermittently
    # fail on near-identical "=" geometry (h/w ratio ~0.56 in both a passing
    # and a failing case).
    if aspect < 0.8:
        row_ink = ink_rows.sum(axis=1)
        row_threshold = max(w * 0.3, 1)
        is_bar_row = row_ink > row_threshold
        ink_row_idxs = np.where(is_bar_row)[0]
        if len(ink_row_idxs) >= 2:
            first_ink, last_ink = ink_row_idxs[0], ink_row_idxs[-1]
            span = is_bar_row[first_ink:last_ink + 1]
            # longest contiguous run of non-ink rows strictly inside the span
            longest_gap, current_gap = 0, 0
            for is_ink in span:
                current_gap = 0 if is_ink else current_gap + 1
                longest_gap = max(longest_gap, current_gap)
            if longest_gap >= max(3, h * 0.12):
                return "="

    sub_contours, _ = cv2.findContours(box.crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # '(' / ')' : tall, narrow, single curved stroke. Compare the mean ink
    # x-position in the middle third of the crop against the outer thirds —
    # a '(' bulges left in the middle, ')' bulges right.
    if aspect >= 2.0 and len(sub_contours) == 1:
        third = max(h // 3, 1)
        cols = np.arange(w)

        def mean_x(row_slice):
            region = ink_rows[row_slice]
            if region.sum() == 0:
                return None
            weights = region.sum(axis=0)
            return float(np.average(cols, weights=weights)) if weights.sum() else None

        top_mean = mean_x(slice(0, third))
        mid_mean = mean_x(slice(third, 2 * third))
        bot_mean = mean_x(slice(2 * third, h))
        if top_mean is not None and mid_mean is not None and bot_mean is not None:
            outer_mean = (top_mean + bot_mean) / 2
            # Require a strong, roughly-symmetric curve (both ends near the
            # same x) to avoid false-triggering on digits like '1' that are
            # also tall/narrow but merely have a small asymmetric serif.
            ends_symmetric = abs(top_mean - bot_mean) < w * 0.25
            if ends_symmetric and mid_mean < outer_mean - w * 0.2:
                return "("
            elif ends_symmetric and mid_mean > outer_mean + w * 0.2:
                return ")"

    return None


def to_cnn_crop(box: SymbolBox) -> np.ndarray:
    """
    HASYv2 (and the CNN trained on it) uses standard photo polarity: light
    background, dark ink. Our internal segmentation convention is inverted
    (ink=255, background=0) for easier geometry/ink-ratio checks, so that
    must be flipped back before classification.
    """
    square = crop_to_square_32(box.crop)
    return 255 - square
