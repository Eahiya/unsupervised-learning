"""Run every algorithm's example: python run_all.py"""

import importlib
from pathlib import Path

for path in sorted(Path(__file__).parent.glob("*/example.py")):
    print(f"=== {path.parent.name} ===")
    importlib.import_module(f"{path.parent.name}.example").main()
    print()
