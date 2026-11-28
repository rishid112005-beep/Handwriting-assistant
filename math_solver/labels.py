"""
v3 label scheme for the math-symbol CNN: 10 digits + 4 operators + 2
variables (16 classes). 'z' was dropped -- it was confused with digit '2'
often enough in real use to not be worth keeping for now.

Digits: MNIST. Operators +/-/ : HASYv2. "*": synthetic dots (see dataset.py).
Variables x/y: EMNIST 'byclass' split, not HASYv2 -- HASYv2 only had ~55
samples each, and real-use testing showed frequent confusion with digits
(e.g. 'y' vs '7'/'2'). EMNIST shares MNIST's acquisition domain (same NIST
source, same scanning convention) and has ~2800/2400 samples respectively,
removing both the scarcity and the cross-domain mismatch at once.
"""

DIGIT_CLASSES = [str(d) for d in range(10)]  # class indices 0-9, same as MNIST's own label

# HASYv2 symbol_id -> the v1 operator token it represents.
# \div (526, the "÷" glyph: dash with two dots) is deliberately excluded --
# it looks nothing like the plain "/" slash we ask users to draw, and mixing
# the two into one class corrupted "/" with a bimodal, inconsistent signal.
# "*" is deliberately NOT sourced from HASYv2 at all: \times (513) is drawn
# as a plain cross, pixel-indistinguishable from how people draw lowercase
# 'x', and \cdot (184) turns out to be noisy, inconsistent blobs rather than
# a clean dot. "*" is trained on synthetic dot shapes instead (see
# dataset.py's SYNTHETIC_CLASSES) -- the UI asks users to draw multiplication
# as a dot for exactly this reason.
OPERATOR_SYMBOL_IDS = {
    196: "+",
    195: "-",
    922: "/",  # literal division slash
}
OPERATOR_CLASSES = ["+", "-", "*", "/"]

# EMNIST 'byclass' split label index -> variable letter (digits 0-9, then
# A-Z, then a-z, so lowercase 'x'/'y' are 36+23=59 and 36+24=60). EMNIST's
# raw tensors come out rotated/transposed -- dataset.py applies the fix.
EMNIST_VARIABLE_LABELS = {
    59: "x",
    60: "y",
}
VARIABLE_CLASSES = ["x", "y"]

ALL_CLASSES = DIGIT_CLASSES + OPERATOR_CLASSES + VARIABLE_CLASSES
NUM_CLASSES = len(ALL_CLASSES)

CLASS_INDEX_TO_TOKEN = {i: c for i, c in enumerate(ALL_CLASSES)}
TOKEN_TO_CLASS_INDEX = {c: i for i, c in enumerate(ALL_CLASSES)}
