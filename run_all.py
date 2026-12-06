"""Single entry point. Usage: python run_all.py [--quick]"""
import subprocess
import sys
from pathlib import Path

src = Path(__file__).resolve().parent / "src"
extra = ["--quick"] if "--quick" in sys.argv else []
for script in ["01_explore.py", "02_train_evaluate.py"]:
    print(f"\n=== Running {script} ===")
    subprocess.run([sys.executable, str(src / script), *extra], check=True, cwd=src)
print("\nDone. See the results/ folder.")
