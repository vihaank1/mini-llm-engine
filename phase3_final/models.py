from pathlib import Path
import importlib.util

# The original starter and the outer runtime use different model layouts.
root = Path(__file__).resolve().parents[1]
source = root / "model" / "tiny_gpt.py"
if not source.exists():
    source = root / "model.py"
spec = importlib.util.spec_from_file_location("phase3_tiny_gpt", source)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
TinyGPT = module.TinyGPT
