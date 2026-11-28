# Handwriting Assistant - Math Solver

A local, CPU-only app: draw a handwritten arithmetic expression and get it solved.

**v1 scope:** digits `0-9`, the operators `+ - * /`, and parentheses. No decimals,
no equations (`=`), no variables, no calculus yet -- these were cut deliberately
to get the core pipeline (drawing -> segmentation -> symbol classification ->
solving) working reliably first, and can be added back later.

Built for a laptop with no dedicated GPU (Intel integrated graphics only) --
every model here runs on CPU.

## Setup

Requires Python 3.11.

```powershell
git clone <this-repo-url>
cd handwriting-assistant
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Downloading the dataset (one-time, first run only)

**HASYv2** (math symbol dataset, ~35MB): downloaded automatically the first
time you run `python -m math_solver.train_symbol_cnn`, from
`https://zenodo.org/records/259444/files/HASYv2.tar.bz2`. Extract it into
`data/hasyv2/`.

### Train the math symbol classifier (one-time)

```powershell
python -m math_solver.train_symbol_cnn
```

Trains a small CNN on a curated ~76-class subset of HASYv2 (digits, letters,
operators, and calculus symbols -- a superset of what v1 actually uses, kept
broad so later scope expansions don't require retraining; see
`math_solver/sequence_builder.py`'s `MATH_V1_ALLOWED_TOKENS` for what's
actually accepted right now). Takes a while on CPU (disk I/O for ~23k small
images dominates the runtime) -- this is a one-time setup step.

### Run the app

```powershell
python app.py
```

Opens a local web page with a drawing canvas. Draw an expression, click
Recognize, fix any `[bracketed]` low-confidence symbols by editing the text
box directly, then click Solve.

## Known limitations

- Verified by hand against a short checklist (single digits, two-digit
  numbers, `+ - * /`, parentheses) -- not yet exhaustively tested against
  a wide variety of real handwriting. Report anything that misreads.
- A secondary photo-upload input exists but is not hardened for real phone
  photos (lighting/shadows/skew) -- the drawing canvas is the primary,
  supported input for v1.
- `(` and `)` are detected with a geometric shape heuristic (HASYv2 has no
  class for them), not a trained classifier -- best-effort, fixable via the
  editable token box if misread (see `common/segmentation.py`).
- Handwritten `x` can be misclassified as `*` (multiplication) by the CNN --
  this is a genuine visual ambiguity (HASYv2's own "x" sample is a
  symmetric cross shape), not a bug; use the correction box if it matters.

## Licensing

This project's own code is MIT licensed (see `LICENSE`). The **HASYv2**
dataset is ODC-ODbL (Open Database License) -- downloaded at setup time,
not redistributed in this repo.

## Project layout

See `config.py` for shared paths/constants.
- `math_solver/` - symbol recognition, translation to sympy, solving.
- `common/` - shared image preprocessing (`image_utils.py`) and
  segmentation (`segmentation.py`).
- `scripts/e2e_test_math_solver.py` - integration test composing real
  HASYv2 symbol crops into expressions, exercising the full pipeline.
