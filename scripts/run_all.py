"""Run all six CRISP-DM phases in order: python scripts/run_all.py"""
import subprocess
import sys
import time
from pathlib import Path

for script in sorted(Path(__file__).parent.glob("0*.py")):
    print(f"\n=== {script.name} ===", flush=True)
    start = time.time()
    subprocess.run([sys.executable, str(script)], check=True)
    print(f"finished in {time.time() - start:.0f} s")
