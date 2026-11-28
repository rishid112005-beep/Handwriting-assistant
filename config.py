"""Central paths and constants shared across modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"

for d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR):
    d.mkdir(exist_ok=True)

DEVICE = "cpu"  # no CUDA GPU on this machine; every model here must run on CPU
