from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
MODELS = ROOT / "outputs" / "models"
REPORTS = ROOT / "outputs" / "reports"
SEED = 42
EOS = 256
WINDOW = 256
