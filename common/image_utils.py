"""Shared image preprocessing: binarize, deskew, crop normalization."""
import cv2
import numpy as np


def to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def binarize(gray: np.ndarray) -> np.ndarray:
    """Returns a binary image: 255 = ink, 0 = background."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # Otsu's threshold handles varying photo lighting better than a fixed cutoff.
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return thresh


def deskew(binary_img: np.ndarray) -> np.ndarray:
    """Corrects small rotation using the minimum-area rect of all ink pixels."""
    coords = np.column_stack(np.where(binary_img > 0))
    if len(coords) < 10:
        return binary_img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5 or abs(angle) > 15:
        # Trust the correction only for small, plausible skews; large values
        # usually mean minAreaRect picked up noise, not real page rotation.
        return binary_img
    (h, w) = binary_img.shape
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(binary_img, matrix, (w, h), flags=cv2.INTER_CUBIC,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def load_binarized(image: np.ndarray) -> np.ndarray:
    """Full pipeline: raw image (RGB or gray) -> deskewed binary ink mask."""
    gray = to_grayscale(image)
    binary = binarize(gray)
    return deskew(binary)


def crop_to_square_32(binary_crop: np.ndarray, pad_ratio: float = 0.15) -> np.ndarray:
    """
    Center-pads a tight ink-bounding-box crop into a 32x32 array matching
    HASYv2's format (ink should be bright on a dark/zero background, 0..255).
    """
    h, w = binary_crop.shape
    side = max(h, w)
    pad = int(side * pad_ratio)
    side += 2 * pad
    canvas = np.zeros((side, side), dtype=np.uint8)
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    canvas[y_off:y_off + h, x_off:x_off + w] = binary_crop
    resized = cv2.resize(canvas, (32, 32), interpolation=cv2.INTER_AREA)
    return resized
